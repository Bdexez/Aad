"""Entraînement, calibration et scoring chronologiques d'un autoencodeur sur SQLite."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import nullcontext
import csv
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
import pathlib
import random
import sqlite3
import sys
from typing import TextIO

from .analysis_core import (
    _attach_episode_events, _episode_metrics, _is_finite_number, _numeric_metrics, _quantile, _roc_pr_auc,
    _sample_confusion, _score_coverage, _select_columns,
)
from .database import (
    SnapshotSource, _evaluation_labels, _excluded_labels, _label_exists_clause, _normalize_label, _scoped_where,
    exclusive_timestamp_end, has_label_boot_id, read_snapshot, resolve_boot_id, sample_filter_sql, starts_sample_segment,
    validate_epoch_ms, validate_time_range,
)
from .detector import detect_anomalies
from .export import _output, _read_json, _validate_output_paths
from .neural import ACTIVATIONS, DEFAULT_EPOCHS, Autoencoder, _numpy, fit_autoencoder
from .storage import quote_identifier


_MODEL_ARRAY_FIELDS = ("center", "scale", "encoder", "hidden_bias", "decoder", "output_bias")
_DECODER_ARRAY_FIELDS = ("decoder_bias", "output_weights")
_SAMPLE_EVALUATION_FIELDS = (
    "tp", "fp", "fn", "tn", "precision", "recall", "f1", "false_positive_rate", "unscored_positives", "scored_only",
)


@dataclass(frozen=True)
class NeuralDetector:
    columns: tuple[str, ...]
    network: Autoencoder
    threshold: float
    calibration_until: int


def _is_complete(values: Sequence[object]) -> bool:
    return all(_is_finite_number(value) for value in values)


def _count_missing(values: Sequence[object], counts: list[int]) -> None:
    for index, value in enumerate(values):
        if not _is_finite_number(value):
            counts[index] += 1


def _normal_sample(
    conn: sqlite3.Connection,
    projection: str,
    order_column: str,
    *,
    label: str,
    excluded_labels: Sequence[str],
    boot_id: str | None,
    since: int | None,
    until: int,
    limit: int,
    rng: random.Random,
) -> tuple[list[tuple], dict[str, int], list[int], str]:
    scoped_labels = has_label_boot_id(conn)
    where, params = _scoped_where(
        boot_id=boot_id, since=since, until=until, label=label, boot_scoped=scoped_labels,
        exclude_labels=excluded_labels,
    )
    key = f"s.{quote_identifier(order_column)}"
    cursor = conn.execute(
        f"SELECT s.ts, s.boot_id, {key}, {projection} FROM samples AS s{where} ORDER BY s.ts, {key}", params,
    )
    selected: list[tuple] = []
    complete = incomplete = 0
    missing = [0] * (len(cursor.description) - 3)
    for row in cursor:
        values = row[3:]
        if not _is_complete(values):
            incomplete += 1
            _count_missing(values, missing)
            continue
        complete += 1
        if len(selected) < limit:
            selected.append(row)
        else:
            # Échantillonnage réservoir uniforme et reproductible avec une mémoire bornée.
            position = rng.randrange(complete)
            if position < limit:
                selected[position] = row
    keys = json.dumps([row[:3] for row in selected], separators=(",", ":")).encode("ascii")
    return (
        [row[3:] for row in selected], {"complete": complete, "incomplete": incomplete, "used": len(selected)},
        missing, sha256(keys).hexdigest(),
    )


def _root_mean_square(residuals):
    np = _numpy()
    with np.errstate(over="raise", invalid="raise"):
        peaks = np.abs(residuals).max(axis=1, keepdims=True)
        normalized = np.divide(residuals, peaks, out=np.zeros_like(residuals), where=peaks != 0)
        mean_square = np.minimum(1.0, np.mean(np.square(normalized), axis=1))
        return peaks[:, 0] * np.sqrt(mean_square)


def _calibration_threshold(network: Autoencoder, values, quantile: float) -> tuple[float, int, float]:
    np = _numpy()
    scores = np.sort(_root_mean_square(network.residuals(values)))
    threshold = float(scores[math.ceil(quantile * len(scores)) - 1])
    alerts = int(np.count_nonzero(scores > threshold))
    median = _quantile(scores.tolist(), 0.5)
    return threshold, alerts, median


def _sample_sha256(values) -> str:
    return sha256(values.astype("<f8", copy=False).tobytes()).hexdigest()


def train_detector(
    db: str | pathlib.Path,
    *,
    columns: Sequence[str],
    normal_label: str,
    exclude_labels: Sequence[str] = (),
    train_until: int,
    calibration_until: int,
    train_since: int | None = None,
    boot_id: str | None = None,
    hidden_size: int | None = None,
    epochs: int = DEFAULT_EPOCHS,
    quantile: float = 0.99,
    sample_limit: int = 10_000,
    seed: int = 0,
    activation: str = "tanh",
    decoder_width: int | None = None,
) -> tuple[NeuralDetector, dict]:
    """Apprend sur des mesures normales et calibre le seuil sur une fenêtre ultérieure."""
    validate_time_range(train_since, train_until)
    validate_time_range(train_until, calibration_until)
    normal_label = normal_label.strip()
    excluded_labels = _excluded_labels(exclude_labels)
    if normal_label in excluded_labels:
        raise ValueError("le label normal ne peut pas faire partie de --exclude-label")
    if not normal_label or not 0 < quantile <= 1 or sample_limit < 2 or epochs < 1 or seed < 0:
        raise ValueError("label, quantile, limite de mesures, nombre d'époques ou graine invalide")
    if activation not in ACTIVATIONS:
        raise ValueError("activation de l'autoencodeur inconnue")
    if len(columns) < 2:
        raise ValueError("choisissez au moins deux métriques numériques pour l'autoencodeur")
    if hidden_size is None:
        hidden_size = max(1, len(columns) // 2)
    if not 1 <= hidden_size < len(columns):
        raise ValueError("--hidden-size doit être compris entre 1 et le nombre de métriques moins 1")

    np = _numpy()
    rng = random.Random(seed)
    with read_snapshot(db) as conn:
        metrics, order_column = _numeric_metrics(conn)
        selected = _select_columns([name for name, _ in metrics], columns, None)
        projection = ", ".join(f"s.{quote_identifier(column)}" for column in selected)
        training, training_stats, training_missing, training_keys = _normal_sample(
            conn, projection, order_column, label=normal_label, excluded_labels=excluded_labels, boot_id=boot_id,
            since=train_since, until=train_until, limit=sample_limit, rng=rng,
        )
        calibration, calibration_stats, calibration_missing, calibration_keys = _normal_sample(
            conn, projection, order_column, label=normal_label, excluded_labels=excluded_labels, boot_id=boot_id,
            since=train_until, until=calibration_until, limit=sample_limit, rng=rng,
        )
    if len(training) < 2 or not calibration:
        raise ValueError(
            "au moins deux mesures d'entraînement et une mesure de calibration complètes sont requises "
            f"({training_stats['complete']} à l'entraînement, {calibration_stats['complete']} à la calibration)"
        )

    train_values = np.asarray(training, dtype=float)
    calibration_values = np.asarray(calibration, dtype=float)
    network = fit_autoencoder(
        train_values, hidden_size=hidden_size, epochs=epochs, seed=seed, activation=activation,
        decoder_width=decoder_width, metric_names=selected,
    )
    training_scores = _root_mean_square(network.residuals(train_values))
    threshold, calibration_alerts, median_calibration = _calibration_threshold(network, calibration_values, quantile)
    return NeuralDetector(tuple(selected), network, threshold, calibration_until), {
        "label": normal_label,
        "excluded_labels": list(excluded_labels),
        "boot_id": boot_id,
        "train_since": train_since,
        "train_until": train_until,
        "calibration_since": train_until,
        "calibration_until": calibration_until,
        "calibration_alerts": calibration_alerts,
        "calibration_alert_rate": calibration_alerts / len(calibration_values),
        "training": training_stats,
        "calibration": calibration_stats,
        "missing_by_metric": {
            "training": dict(zip(selected, training_missing)),
            "calibration": dict(zip(selected, calibration_missing)),
        },
        "median_rmse": {
            "training": _quantile(sorted(training_scores.tolist()), 0.5),
            "calibration": median_calibration,
        },
        "sample_sha256": {
            "training": _sample_sha256(train_values),
            "calibration": _sample_sha256(calibration_values),
        },
        "sample_keys_sha256": {"training": training_keys, "calibration": calibration_keys},
        "sample_limit": sample_limit,
        "hidden_size": hidden_size,
        "activation": activation,
        "decoder_width": decoder_width,
        "quantile": quantile,
        "epochs": epochs if activation == "tanh" else None,
        "seed": seed,
    }


def save_model(path: str | pathlib.Path, detector: NeuralDetector, training: dict) -> None:
    fields = _MODEL_ARRAY_FIELDS
    version = 1 if detector.network.activation == "tanh" else 2
    if detector.network.output_weights is not None:
        fields += _DECODER_ARRAY_FIELDS
        version = 3
    payload = {
        "kind": "aad-autoencoder",
        "version": version,
        "columns": detector.columns,
        "threshold": detector.threshold,
        "calibration_until": detector.calibration_until,
        "activation": detector.network.activation,
        "training": training,
        "parameters": {name: getattr(detector.network, name).tolist() for name in fields},
    }
    with _output(path) as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def load_model(path: str | pathlib.Path) -> NeuralDetector:
    detector, _ = _load_model_with_metadata(path)
    return detector


def _load_model_with_metadata(path: str | pathlib.Path) -> tuple[NeuralDetector, dict]:
    data = _read_json(path)
    if (
        not isinstance(data, dict) or data.get("kind") != "aad-autoencoder"
        or type(data.get("version")) is not int or data["version"] not in (1, 2, 3)
    ):
        raise ValueError("modèle d'autoencodeur invalide ou version non supportée")
    columns = data.get("columns")
    threshold = data.get("threshold")
    calibration_until = data.get("calibration_until")
    version = data["version"]
    activation = data.get("activation", "tanh" if version == 1 else None)
    expected_activation = "linear" if version == 2 else "tanh"
    params = data.get("parameters")
    if (
        not isinstance(columns, list) or len(columns) < 2
        or not all(isinstance(c, str) and c for c in columns) or len(set(columns)) != len(columns)
        or type(threshold) not in (int, float) or not _is_finite_number(threshold) or threshold < 0
        or type(calibration_until) is not int or activation != expected_activation or not isinstance(params, dict)
    ):
        raise ValueError("métadonnées invalides dans le modèle d'autoencodeur")
    validate_epoch_ms(calibration_until, "calibration_until")

    np = _numpy()
    fields = _MODEL_ARRAY_FIELDS + _DECODER_ARRAY_FIELDS if version == 3 else _MODEL_ARRAY_FIELDS
    try:
        arrays = {name: np.asarray(params[name], dtype=float) for name in fields}
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("paramètres invalides dans le modèle d'autoencodeur") from exc
    width = len(columns)
    hidden = arrays["hidden_bias"].size
    decoder_width = arrays["decoder_bias"].size if version == 3 else width
    shapes = {
        "center": (width,), "scale": (width,), "encoder": (width, hidden), "hidden_bias": (hidden,),
        "decoder": (hidden, decoder_width), "output_bias": (width,),
        "decoder_bias": (decoder_width,), "output_weights": (decoder_width, width),
    }
    if (
        not 1 <= hidden < width
        or decoder_width < 1
        or any(array.shape != shapes[name] or not np.isfinite(array).all() for name, array in arrays.items())
        or (arrays["scale"] <= 0).any()
    ):
        raise ValueError("paramètres invalides dans le modèle d'autoencodeur")
    detector = NeuralDetector(tuple(columns), Autoencoder(**arrays, activation=activation), float(threshold), calibration_until)
    training = data.get("training")
    return detector, training if isinstance(training, dict) else {}


def recalibrate_detector(
    db: SnapshotSource,
    model: str | pathlib.Path,
    *,
    calibration_until: int,
    calibration_since: int | None = None,
    normal_label: str | None = None,
    exclude_labels: Sequence[str] | None = None,
    boot_id: str | None = None,
    quantile: float | None = None,
    sample_limit: int = 10_000,
    seed: int = 0,
) -> tuple[NeuralDetector, dict]:
    """Recalibre le seuil d'un modèle existant en conservant ses paramètres."""
    detector, original = _load_model_with_metadata(model)
    if calibration_since is None:
        calibration_since = detector.calibration_until
    validate_time_range(calibration_since, calibration_until)
    train_until = original.get("train_until")
    if type(train_until) is int and calibration_since < train_until:
        raise ValueError("--calibration-since doit être postérieur ou égal à la fin de l'entraînement")
    saved_scope = original.get("calibration_scope")
    if not isinstance(saved_scope, dict):
        saved_scope = original
    if normal_label is None:
        saved_label = saved_scope.get("label")
        normal_label = saved_label if isinstance(saved_label, str) and saved_label.strip() else "normal"
    if exclude_labels is None:
        saved_exclusions = saved_scope.get("excluded_labels")
        exclude_labels = (
            saved_exclusions if isinstance(saved_exclusions, list)
            and all(isinstance(name, str) and name.strip() for name in saved_exclusions) else ()
        )
    if quantile is None:
        saved_quantile = original.get("quantile")
        quantile = saved_quantile if type(saved_quantile) in (float, int) and 0 < saved_quantile <= 1 else 0.99
    normal_label = _normalize_label(normal_label, "--normal-label")
    excluded_labels = _excluded_labels(exclude_labels)
    if normal_label in excluded_labels:
        raise ValueError("le label normal ne peut pas faire partie de --exclude-label")
    if normal_label is None or not 0 < quantile <= 1 or sample_limit < 1 or seed < 0:
        raise ValueError("label, quantile, limite de mesures ou graine invalide")

    with read_snapshot(db) as conn:
        metrics, order_column = _numeric_metrics(conn)
        selected = _select_columns([name for name, _ in metrics], detector.columns, None)
        projection = ", ".join(f"s.{quote_identifier(column)}" for column in selected)
        calibration, stats, missing, calibration_keys = _normal_sample(
            conn, projection, order_column, label=normal_label, excluded_labels=excluded_labels, boot_id=boot_id,
            since=calibration_since, until=calibration_until, limit=sample_limit, rng=random.Random(seed),
        )
    if not calibration:
        raise ValueError("au moins une mesure de calibration complète est requise")
    values = _numpy().asarray(calibration, dtype=float)
    threshold, alerts, median = _calibration_threshold(detector.network, values, quantile)
    metadata = {
        **original,
        "calibration_since": calibration_since,
        "calibration_until": calibration_until,
        "calibration_scope": {
            "boot_id": boot_id, "label": normal_label, "excluded_labels": list(excluded_labels),
            "sample_limit": sample_limit, "seed": seed,
        },
        "calibration": stats,
        "calibration_alerts": alerts,
        "calibration_alert_rate": alerts / len(values),
        "quantile": quantile,
    }
    for field, value in (
        ("missing_by_metric", dict(zip(selected, missing))),
        ("median_rmse", median),
        ("sample_sha256", _sample_sha256(values)),
        ("sample_keys_sha256", calibration_keys),
    ):
        existing = original.get(field)
        metadata[field] = {**existing, "calibration": value} if isinstance(existing, dict) else {"calibration": value}
    return replace(detector, threshold=threshold, calibration_until=calibration_until), metadata


def score_detector(
    db: SnapshotSource,
    detector: NeuralDetector,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    eval_label: str | None = None,
    negative_label: str | None = None,
    csv_target: TextIO | None = None,
    include_residuals: bool = False,
    min_samples: int | None = None,
    max_gap_ms: int | None = None,
    event_margin_ms: int | None = None,
    by_boot: bool = False,
) -> dict:
    """Score les mesures complètes et compte séparément celles qui sont incomplètes."""
    if since is None:
        since = detector.calibration_until
    validate_time_range(since, until)
    eval_label, negative_label = _evaluation_labels(eval_label, negative_label)
    if include_residuals and csv_target is None:
        raise ValueError("--include-residuals nécessite --export-scores")
    if min_samples is not None and min_samples < 1:
        raise ValueError("--min-samples doit être positif")
    if max_gap_ms is not None and (min_samples is None or max_gap_ms < 1):
        raise ValueError("--max-gap-ms doit être positif et nécessite --min-samples")
    if event_margin_ms is not None and (min_samples is None or event_margin_ms < 0):
        raise ValueError("--event-margin-ms doit être positif ou nul et nécessite le regroupement en épisodes")
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")

    writer = csv.writer(csv_target, lineterminator="\n") if csv_target is not None else None
    if writer is not None:
        header = ["ts", "boot_id", "sample_id", "reconstruction_rmse", "top_sensor", "anomalous", "eval_positive"]
        if include_residuals:
            header.extend(f"residual_{column}" for column in detector.columns)
        writer.writerow(header)

    total = complete = anomalous = 0
    min_rmse, max_rmse, mean_rmse = math.inf, 0.0, 0.0
    unlabelled = conflicting = 0
    numerical_errors = 0
    missing = [0] * len(detector.columns)
    scoring_mask = sha256()
    boot_counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    confusion: Counter[tuple[int, int | None]] = Counter()
    boot_confusion: defaultdict[str, Counter[tuple[int, int | None]]] = defaultdict(Counter)
    episode_confusion: Counter[tuple[int, int | None]] = Counter()
    boot_episode_confusion: defaultdict[str, Counter[tuple[int, int | None]]] = defaultdict(Counter)
    eval_scores: list[tuple[float, bool]] = []
    episodes: list[dict] = []
    episode: dict | None = None
    episode_start_key = episode_end_key = 0
    episode_labels: Counter[int] = Counter()
    evaluated_episodes = 0
    positive_runs: list[tuple[str, int, int]] = []
    previous: tuple[str, int] | None = None

    def finish_episode() -> None:
        nonlocal episode, evaluated_episodes
        if episode is None:
            return
        accepted = episode["sample_count"] >= min_samples
        if accepted:
            episodes.append(episode)
            evaluated_episodes += int(bool(episode_labels))
            if episode_labels[1]:
                positive_runs.append((episode["boot_id"], episode_start_key, episode_end_key))
        for classification, count in episode_labels.items():
            episode_confusion[classification, int(accepted)] += count
            if by_boot:
                boot_episode_confusion[episode["boot_id"]][classification, int(accepted)] += count
        episode = None
        episode_labels.clear()

    np = _numpy()
    episode_eval = {}
    with read_snapshot(db) as conn:
        eval_sql, eval_params = ("0", [])
        negative_sql, negative_params = ("0", [])
        if eval_label is not None:
            scoped = has_label_boot_id(conn)
            eval_sql, eval_params = _label_exists_clause(eval_label, boot_scoped=scoped)
            if negative_label is not None:
                negative_sql, negative_params = _label_exists_clause(negative_label, boot_scoped=scoped)
        metrics, order_column = _numeric_metrics(conn)
        _select_columns([name for name, _ in metrics], detector.columns, None)
        projection = ", ".join(f"s.{quote_identifier(column)}" for column in detector.columns)
        sample_id_sql = "s.sample_id" if order_column == "sample_id" else "NULL"
        order_sql = "s.ts, score_sample_id"
        if min_samples is not None:
            order_sql = f"s.boot_id, s.{quote_identifier(order_column)}"
        cursor = conn.execute(
            f"SELECT s.ts, s.boot_id, {sample_id_sql} AS score_sample_id, ({eval_sql}), ({negative_sql}), {projection}"
            f" FROM samples AS s{where} ORDER BY {order_sql}",
            [*eval_params, *negative_params, *params],
        )
        while rows := cursor.fetchmany(512):
            complete_rows = [_is_complete(row[5:]) for row in rows]
            batch_mask = bytearray()
            values = [row[5:] for row, valid in zip(rows, complete_rows) if valid]
            usable = iter(())
            scores = iter(())
            if values:
                residuals = detector.network.residuals(values, strict=False)
                finite = np.isfinite(residuals).all(axis=1)
                usable = iter(finite)
                residuals = residuals[finite]
                scores = iter(zip(_root_mean_square(residuals), abs(residuals).argmax(axis=1), residuals))
            for row, valid in zip(rows, complete_rows):
                ts, boot, sample_id, positive, negative = row[:5]
                classification = positive if eval_label is not None else None
                if negative_label is not None and positive == negative:
                    classification = None
                    conflicting += positive
                    unlabelled += 1 - positive
                total += 1
                score = sensor = prediction = None
                sensor_residuals = None
                if valid and next(usable):
                    raw_score, sensor_index, sensor_residuals = next(scores)
                    score = float(raw_score)
                    sensor = detector.columns[sensor_index]
                    prediction = int(score > detector.threshold)
                    complete += 1
                    anomalous += prediction
                    min_rmse = min(min_rmse, score)
                    max_rmse = max(max_rmse, score)
                    mean_rmse += (score - mean_rmse) / complete
                    if classification is not None:
                        eval_scores.append((score, bool(classification)))
                else:
                    if valid:
                        numerical_errors += 1
                    else:
                        _count_missing(row[5:], missing)
                if classification is not None:
                    confusion[classification, prediction] += 1
                    if by_boot:
                        boot_confusion[boot][classification, prediction] += 1
                batch_mask.append(prediction is not None)
                if by_boot:
                    counts = boot_counts[boot]
                    counts["samples"] += 1
                    counts["scored"] += int(prediction is not None)
                    counts["anomalous"] += prediction or 0
                if min_samples is not None:
                    if not prediction or starts_sample_segment(previous, boot, ts, max_gap_ms):
                        finish_episode()
                    if prediction:
                        episode_end_key = ts if sample_id is None else sample_id
                        if episode is None:
                            episode_start_key = episode_end_key
                            episode = {
                                "boot_id": boot, "ts_start": ts, "ts_end": ts, "sample_count": 0,
                                "peak_rmse": score, "top_sensor": sensor,
                            }
                        episode["ts_end"] = ts
                        episode["sample_count"] += 1
                        if score > episode["peak_rmse"]:
                            episode.update(peak_rmse=score, top_sensor=sensor)
                        if classification is not None:
                            episode_labels[classification] += 1
                    elif classification is not None:
                        episode_confusion[classification, prediction] += 1
                        if by_boot:
                            boot_episode_confusion[boot][classification, prediction] += 1
                    previous = boot, ts
                if writer is not None:
                    record = [ts, boot, sample_id, score, sensor, prediction, classification]
                    if include_residuals:
                        if sensor_residuals is None:
                            record.extend([None] * len(detector.columns))
                        else:
                            record.extend(float(value) for value in sensor_residuals)
                    writer.writerow(record)
            scoring_mask.update(batch_mask)
        if min_samples is not None:
            finish_episode()
            if event_margin_ms is not None:
                _attach_episode_events(conn, episodes, event_margin_ms)
            if eval_label is not None:
                episode_eval = _episode_metrics(
                    conn, eval_label=eval_label, negative_label=negative_label,
                    target_where=where, target_params=params, order_column=order_column,
                    positive_runs=positive_runs, detected_episodes=len(episodes), evaluated_episodes=evaluated_episodes,
                )

    result = {
        "columns": list(detector.columns),
        "activation": detector.network.activation,
        "decoder_width": detector.network.decoder_width,
        "threshold": detector.threshold,
        "target": {"boot_id": boot_id, "since": since, "until": until},
        **_score_coverage(total, complete, anomalous),
        "scored_mask_sha256": scoring_mask.hexdigest(),
        "numerical_errors": numerical_errors,
        "missing_by_metric": dict(zip(detector.columns, missing)),
        "score_rmse": {
            "min": min_rmse if complete else None,
            "mean": mean_rmse if complete else None,
            "max": max_rmse if complete else None,
        },
    }
    if by_boot:
        result["boots"] = []
        for boot, counts in sorted(boot_counts.items(), key=lambda item: str(item[0])):
            details = {"boot_id": boot, **_score_coverage(counts["samples"], counts["scored"], counts["anomalous"])}
            if eval_label is not None:
                details["evaluation"] = _sample_confusion(boot_confusion[boot])
                if min_samples is not None:
                    details["evaluation"]["episode_gated_samples"] = _sample_confusion(boot_episode_confusion[boot])
            result["boots"].append(details)
    if min_samples is not None:
        result.update(
            min_samples=min_samples,
            max_gap_ms=max_gap_ms,
            episode_samples=sum(episode["sample_count"] for episode in episodes),
            episodes=episodes,
        )
    if event_margin_ms is not None:
        result["event_margin_ms"] = event_margin_ms
    if eval_label is not None:
        roc_auc, pr_auc = _roc_pr_auc(eval_scores)
        result["evaluation"] = {
            "label": eval_label,
            "negative_label": negative_label,
            "unlabelled_samples": unlabelled,
            "conflicting_samples": conflicting,
            **_sample_confusion(confusion),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            **episode_eval,
        }
        if min_samples is not None:
            result["evaluation"]["episode_gated_samples"] = _sample_confusion(episode_confusion)
    return result


def _export_episode_labels(path: pathlib.Path, episodes: Sequence[dict], label: str) -> None:
    candidates = [
        {
            "boot_id": episode["boot_id"],
            "ts_start": episode["ts_start"],
            "ts_end": exclusive_timestamp_end(episode["ts_end"]),
            "label": label,
            "notes": (
                f"RMSE max={episode['peak_rmse']:.4g}, n={episode['sample_count']}, "
                f"capteur={episode['top_sensor']}"
            ),
        }
        for episode in episodes
    ]
    with _output(path) as stream:
        json.dump(candidates, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def compare_models(
    db: SnapshotSource,
    models: Sequence[str | pathlib.Path],
    *,
    eval_label: str,
    negative_label: str | None = None,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    min_samples: int | None = None,
    max_gap_ms: int | None = None,
    by_boot: bool = False,
    statistical_model: str | pathlib.Path | None = None,
    statistical_threshold: float | None = None,
    statistical_score_mode: str | None = None,
    statistical_direction: str | None = None,
    statistical_smooth: int | None = None,
) -> dict:
    """Évalue plusieurs modèles sur la même fenêtre et le même snapshot."""
    if not models or len(models) + int(statistical_model is not None) < 2:
        raise ValueError("fournissez au moins deux modèles à comparer")
    statistical_options = statistical_threshold, statistical_score_mode, statistical_direction, statistical_smooth
    if statistical_model is None and any(option is not None for option in statistical_options):
        raise ValueError("les options statistiques nécessitent --statistical-model")
    if statistical_model is not None and min_samples is None:
        min_samples = 1
    eval_label, negative_label = _evaluation_labels(eval_label, negative_label)
    if eval_label is None:
        raise ValueError("renseignez --eval-label pour comparer les modèles")
    loaded = [(str(path), *_load_model_with_metadata(path)) for path in models]
    default_since = since is None
    if default_since:
        since = max(detector.calibration_until for _, detector, _ in loaded)
    validate_time_range(since, until)

    runs = []
    fingerprint_fields = ("sample_sha256", "sample_keys_sha256")
    splits = ("training", "calibration")
    scoring_options = {
        "boot_id": boot_id, "since": since, "until": until, "eval_label": eval_label, "negative_label": negative_label,
        "min_samples": min_samples, "max_gap_ms": max_gap_ms, "by_boot": by_boot,
    }
    baseline = None
    with read_snapshot(db) as conn:
        if statistical_model is not None:
            baseline = detect_anomalies(
                conn, load_model=statistical_model, **scoring_options, respect_baseline_end=default_since,
                threshold=4.0 if statistical_threshold is None else statistical_threshold,
                score_mode="max" if statistical_score_mode is None else statistical_score_mode,
                direction="both" if statistical_direction is None else statistical_direction,
                smooth=1 if statistical_smooth is None else statistical_smooth,
            )
            since = baseline["target"]["window"]["since"]
            scoring_options["since"] = since
        for path, detector, training in loaded:
            fingerprints = {}
            for field in fingerprint_fields:
                digests = training.get(field)
                digests = digests if isinstance(digests, dict) else {}
                fingerprints[field] = {
                    split: digests[split] if isinstance(digests.get(split), str) else None for split in splits
                }
            run = score_detector(conn, detector, **scoring_options)
            runs.append({
                "model": path, "kind": "autoencoder", "calibration_until": detector.calibration_until,
                **fingerprints,
                **run,
            })
    if baseline is not None:
        target = baseline.pop("target")
        for entry in [baseline, *baseline.get("boots", [])]:
            evaluation = entry["evaluation"]
            evaluation["episode_gated_samples"] = {field: evaluation[field] for field in _SAMPLE_EVALUATION_FIELDS}
        runs.append({
            "model": str(statistical_model), "kind": "statistical", "calibration_until": None,
            **{field: dict.fromkeys(splits) for field in fingerprint_fields},
            **_score_coverage(target["samples"], target["scored_samples"], target["anomalous_samples"]),
            "episode_samples": target["anomalous_samples"],
            **baseline,
        })
    matches = {}
    for field in fingerprint_fields:
        matches[field] = {}
        for split in splits:
            digests = {run[field][split] for run in runs}
            matches[field][split] = None if None in digests else len(digests) == 1
    return {
        "target": {"boot_id": boot_id, "since": since, "until": until},
        "eval_label": eval_label,
        "negative_label": negative_label,
        "same_columns": all(run["columns"] == runs[0]["columns"] for run in runs),
        "same_scored_rows": len({run["scored_mask_sha256"] for run in runs}) == 1,
        "matching_samples": matches["sample_sha256"],
        "matching_sample_keys": matches["sample_keys_sha256"],
        "runs": runs,
    }


def main(argv: Sequence[str] | None = None, *, prog: str | None = None) -> None:
    parser = argparse.ArgumentParser(prog=prog, description="Modèle neuronal de reconstruction des mesures AAD")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="entraîner et calibrer sur des fenêtres normales distinctes")
    calibrate = commands.add_parser("calibrate", help="recalibrer le seuil d'un modèle enregistré")
    score = commands.add_parser("score", help="établir les scores et évaluer un modèle enregistré")
    inspect = commands.add_parser("inspect", help="inspecter un modèle et ses métadonnées d'entraînement")
    compare = commands.add_parser("compare", help="évaluer plusieurs modèles sur le même snapshot")
    for sub in (train, calibrate, score, compare):
        sub.add_argument("--db", default="data/metrics.db", help="base SQLite en lecture seule")
        boot = sub.add_mutually_exclusive_group()
        boot.add_argument("--boot", dest="boot_id", help="limiter à un boot_id")
        boot.add_argument("--latest-boot", action="store_true", help="limiter au boot le plus récent")

    train.add_argument("--columns", nargs="+", required=True, help="métriques numériques à apprendre")
    train.add_argument("--train-since", type=int, help="début inclusif de l'entraînement en epoch ms")
    train.add_argument("--train-until", type=int, required=True, help="début inclusif de la calibration en epoch ms")
    train.add_argument("--hidden-size", type=int, help="largeur du goulot (défaut : moitié du nombre de métriques)")
    train.add_argument("--activation", choices=ACTIVATIONS, default="tanh",
                       help="goulot neuronal tanh ou référence linéaire par ACP (défaut : tanh)")
    train.add_argument("--decoder-width", type=int, help="ajouter une couche tanh de cette largeur au décodeur")
    train.add_argument("--epochs", type=int, help=f"nombre d'époques tanh (défaut : {DEFAULT_EPOCHS})")
    calibrate.add_argument("--calibration-since", type=int, help="début inclusif (défaut : ancienne fin de calibration)")
    train.add_argument("--exclude-label", action="append", default=[], help="retirer un label, option répétable")
    exclusions = calibrate.add_mutually_exclusive_group()
    exclusions.add_argument("--exclude-label", action="append", help="remplacer les labels exclus, option répétable")
    exclusions.add_argument("--clear-excluded-labels", dest="exclude_label", action="store_const", const=(),
                            help="effacer les exclusions du modèle au recalibrage")
    for sub in (train, calibrate):
        default = "celui du modèle" if sub is calibrate else "normal"
        sub.add_argument("--normal-label", help=f"label des mesures normales (défaut : {default})")
        sub.add_argument("--calibration-until", type=int, required=True, help="fin exclusive de la calibration en epoch ms")
        default = "celui du modèle" if sub is calibrate else "0.99"
        sub.add_argument("--quantile", type=float, help=f"quantile de calibration dans ]0, 1] (défaut : {default})")
        sub.add_argument("--sample-limit", type=int, default=10_000, help="mesures conservées par fenêtre (défaut : 10000)")
        sub.add_argument("--seed", type=int, default=0, help="graine pour l'échantillonnage")
        sub.add_argument("--output", required=True, help="nouveau fichier modèle JSON, ou - pour stdout")
    train.set_defaults(normal_label="normal", quantile=0.99)

    for sub in (calibrate, score, inspect):
        sub.add_argument("--model", type=pathlib.Path, required=True, help="fichier modèle JSON")
    for sub in (score, compare):
        sub.add_argument("--since", type=int, help="début inclusif en epoch ms (défaut : dernière fin de calibration)")
        sub.add_argument("--until", type=int, help="fin exclusive en epoch ms")
        sub.add_argument("--eval-label", required=sub is compare, help="label positif comparé aux scores")
        sub.add_argument("--negative-label", help="limiter l'évaluation aux mesures portant un des deux labels")
        sub.add_argument("--min-samples", type=int, help="nombre de mesures anormales consécutives par épisode")
        sub.add_argument("--max-gap-ms", type=int, help="écart maximal en ms entre deux mesures d'un épisode")
        sub.add_argument("--by-boot", action="store_true", help="détailler la couverture et le taux d'alertes par boot")
    score.add_argument("--export-scores", help="nouveau fichier CSV, ou - pour stdout")
    score.add_argument("--include-residuals", action="store_true", help="ajouter les erreurs signées par capteur au CSV")
    score.add_argument("--export-labels", type=pathlib.Path,
                       help="exporter les épisodes en JSON compatible `label import` (défaut : 3 mesures par épisode)")
    score.add_argument("--label-name", help="nom de label pour --export-labels (défaut : candidate_anomaly)")
    score.add_argument("--event-margin-ms", type=int, help="joindre les événements autour des épisodes dans cette marge")
    compare.add_argument("--models", nargs="+", type=pathlib.Path, required=True, help="fichiers modèles JSON à comparer")
    compare.add_argument("--statistical-model", type=pathlib.Path, help="ajouter un modèle statistique sauvegardé")
    compare.add_argument("--statistical-threshold", type=float, help="seuil du modèle statistique (défaut : 4)")
    compare.add_argument("--statistical-score-mode", choices=("max", "rms"), help="agrégation du score statistique")
    compare.add_argument("--statistical-direction", choices=("both", "high", "low"), help="direction du score statistique")
    compare.add_argument("--statistical-smooth", type=int, help="largeur du lissage pour le score statistique")

    args = parser.parse_args(argv)
    try:
        boot_id = (
            None if args.command == "inspect"
            else resolve_boot_id(args.db, boot_id=args.boot_id, latest_boot=args.latest_boot)
        )
        if args.command == "inspect":
            detector, training = _load_model_with_metadata(args.model)
            result = {
                "model": str(args.model), "columns": list(detector.columns),
                "hidden_size": int(detector.network.hidden_bias.size), "threshold": detector.threshold,
                "activation": detector.network.activation,
                "decoder_width": detector.network.decoder_width,
                "calibration_until": detector.calibration_until, "training": training,
            }
            stream = sys.stdout
        elif args.command == "train":
            if args.epochs is not None and args.activation == "linear":
                train.error("--epochs s'applique à --activation tanh")
            if args.decoder_width is not None and (args.activation != "tanh" or args.decoder_width < 1):
                train.error("--decoder-width nécessite une largeur positive et l'activation tanh")
            detector, training = train_detector(
                args.db, columns=args.columns, normal_label=args.normal_label, exclude_labels=args.exclude_label,
                boot_id=boot_id,
                train_since=args.train_since, train_until=args.train_until, calibration_until=args.calibration_until,
                hidden_size=args.hidden_size, epochs=DEFAULT_EPOCHS if args.epochs is None else args.epochs,
                quantile=args.quantile,
                sample_limit=args.sample_limit, seed=args.seed, activation=args.activation,
                decoder_width=args.decoder_width,
            )
            save_model(args.output, detector, training)
            result = {"model": args.output, "threshold": detector.threshold, **training}
            stream = sys.stderr if args.output == "-" else sys.stdout
        elif args.command == "calibrate":
            _validate_output_paths(None if args.output == "-" else args.output)
            detector, training = recalibrate_detector(
                args.db, args.model, calibration_since=args.calibration_since, calibration_until=args.calibration_until,
                normal_label=args.normal_label, exclude_labels=args.exclude_label, boot_id=boot_id,
                quantile=args.quantile, sample_limit=args.sample_limit, seed=args.seed,
            )
            save_model(args.output, detector, training)
            result = {**training, "model": args.output, "threshold": detector.threshold}
            stream = sys.stderr if args.output == "-" else sys.stdout
        elif args.command == "compare":
            result = compare_models(
                args.db, args.models, eval_label=args.eval_label, boot_id=boot_id, since=args.since, until=args.until,
                negative_label=args.negative_label, min_samples=args.min_samples, max_gap_ms=args.max_gap_ms,
                by_boot=args.by_boot,
                statistical_model=args.statistical_model, statistical_threshold=args.statistical_threshold,
                statistical_score_mode=args.statistical_score_mode, statistical_direction=args.statistical_direction,
                statistical_smooth=args.statistical_smooth,
            )
            stream = sys.stdout
        else:
            min_samples = args.min_samples
            if args.label_name is not None and args.export_labels is None:
                score.error("--label-name nécessite --export-labels")
            label_name = _normalize_label(args.label_name, "--label-name") or "candidate_anomaly"
            if args.export_labels is not None and min_samples is None:
                min_samples = 3
            _validate_output_paths(None if args.export_scores == "-" else args.export_scores, args.export_labels)
            detector = load_model(args.model)
            with _output(args.export_scores) if args.export_scores is not None else nullcontext() as target:
                result = score_detector(
                    args.db, detector, boot_id=boot_id, since=args.since, until=args.until,
                    eval_label=args.eval_label, negative_label=args.negative_label, csv_target=target,
                    include_residuals=args.include_residuals,
                    min_samples=min_samples, max_gap_ms=args.max_gap_ms, event_margin_ms=args.event_margin_ms,
                    by_boot=args.by_boot,
                )
                if args.export_labels is not None:
                    _export_episode_labels(args.export_labels, result["episodes"], label_name)
            stream = sys.stderr if args.export_scores == "-" else sys.stdout
    except (ValueError, OSError, sqlite3.Error, ArithmeticError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), file=stream)


if __name__ == "__main__":
    main()
