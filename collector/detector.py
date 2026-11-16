"""Détecteur statistique d'anomalies de référence (zéro dépendance, explicable).

Apprend une distribution de référence (médiane/MAD, repli sur moyenne/écart-type)
sur une fenêtre ou un label de base (ex. `normal`), puis évalue une période cible
en streaming depuis un snapshot SQLite lecture seule. Regroupe les dépassements
consécutifs en épisodes et identifie les capteurs contributeurs principaux.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import deque
from collections.abc import Sequence
from contextlib import nullcontext
import csv
from dataclasses import dataclass
import json
import math
import pathlib
import sqlite3

from .analysis_core import _MAD_SCALE, _finite_condition, _is_finite_number, _numeric_metrics, _quantile
from .database import (
    SnapshotSource, has_label_boot_id, label_applies_sql, read_snapshot, resolve_boot_id, resolve_last_minutes, sample_filter_sql,
    starts_sample_segment, validate_time_range,
)
from .export import _output
from .storage import quote_identifier


@dataclass(frozen=True)
class FeatureBaseline:
    column: str
    center: float
    scale: float
    method: str  # "mad" | "std"
    present: int
    intercept: float | None = None
    slope: float = 0.0


def _serialize_feature(f: FeatureBaseline) -> dict:
    return {
        "column": f.column,
        "center": f.center,
        "scale": f.scale,
        "method": f.method,
        "present": f.present,
        "intercept": f.intercept,
        "slope": f.slope,
    }


def _deserialize_feature(item: object) -> FeatureBaseline:
    if not isinstance(item, dict):
        raise ValueError("entrée de métrique invalide dans le modèle")
    col = item.get("column")
    center = item.get("center")
    scale = item.get("scale")
    method = item.get("method")
    present = item.get("present", 0)
    intercept = item.get("intercept")
    slope = item.get("slope", 0.0)
    if (
        not isinstance(col, str)
        or not _is_finite_number(center)
        or not _is_finite_number(scale) or scale <= 0
        or method not in ("mad", "std")
        or not isinstance(present, int) or present < 0
        or (intercept is not None and not _is_finite_number(intercept))
        or not _is_finite_number(slope)
    ):
        raise ValueError(f"paramètres invalides pour la métrique {col!r}")
    return FeatureBaseline(
        col, float(center), float(scale), method, present,
        None if intercept is None else float(intercept), float(slope),
    )


def save_baseline_model(
    path: str | pathlib.Path,
    baseline_meta: dict,
    features: Sequence[FeatureBaseline],
    grouped_features: dict[str, list[FeatureBaseline]] | None = None,
) -> pathlib.Path:
    """Enregistre un modèle de référence en JSON (refuse d'écraser un fichier existant)."""
    target = pathlib.Path(path)
    payload: dict = {
        "version": 1,
        "baseline": baseline_meta,
        "features": [_serialize_feature(f) for f in features],
    }
    if grouped_features:
        payload["grouped_features"] = {
            k: [_serialize_feature(f) for f in v] for k, v in grouped_features.items()
        }
    with _output(target) as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    return target


def _read_model_json(path: str | pathlib.Path) -> object:
    def reject_constant(token: str) -> None:
        raise ValueError(f"constante JSON invalide dans le modèle: {token}")

    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"), parse_constant=reject_constant)


def load_baseline_model(
    path: str | pathlib.Path,
) -> tuple[dict, list[FeatureBaseline], dict[str, list[FeatureBaseline]]]:
    """Charge et valide un modèle de référence JSON."""
    raw = _read_model_json(path)
    if not isinstance(raw, dict) or type(raw.get("version")) is not int or raw["version"] != 1:
        raise ValueError("modèle de référence invalide ou version non supportée")
    items = raw.get("features")
    if not isinstance(items, list) or not items:
        raise ValueError("le modèle ne contient aucune métrique")
    features = [_deserialize_feature(item) for item in items]
    if len({feature.column for feature in features}) != len(features):
        raise ValueError("métriques dupliquées dans le modèle de référence")
    grouped: dict[str, list[FeatureBaseline]] = {}
    raw_grouped = raw.get("grouped_features")
    if raw_grouped is not None and not isinstance(raw_grouped, dict):
        raise ValueError("grouped_features invalide dans le modèle")
    for key, items in (raw_grouped or {}).items():
        if not isinstance(items, list):
            raise ValueError("grouped_features invalide dans le modèle")
        group_features = [_deserialize_feature(item) for item in items]
        if len({feature.column for feature in group_features}) != len(group_features):
            raise ValueError(f"métriques dupliquées dans le régime {key!r}")
        grouped[key] = group_features
    meta = raw.get("baseline") if isinstance(raw.get("baseline"), dict) else {}
    for key in ("control_for", "group_by"):
        value = meta.get(key)
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(f"champ {key} invalide dans le modèle de référence")
    return meta, features, grouped


def _label_exists_clause(label: str, *, boot_scoped: bool = False) -> tuple[str, list[str]]:
    return (
        f"EXISTS (SELECT 1 FROM labels AS l WHERE l.label = ? AND {label_applies_sql(boot_scoped=boot_scoped)})",
        [label],
    )


def _normalize_label(label: str | None, option: str) -> str | None:
    if label is None:
        return None
    stripped = label.strip()
    if not stripped:
        raise ValueError(f"{option} ne peut pas être vide")
    return stripped


def _evaluation_labels(positive: str | None, negative: str | None) -> tuple[str | None, str | None]:
    positive = _normalize_label(positive, "--eval-label")
    negative = _normalize_label(negative, "--negative-label")
    if negative is not None and (positive is None or positive == negative):
        raise ValueError("--negative-label nécessite un --eval-label différent")
    return positive, negative


def _excluded_labels(labels: Sequence[str]) -> tuple[str, ...]:
    normalized = tuple(dict.fromkeys(label.strip() for label in labels))
    if "" in normalized:
        raise ValueError("--exclude-label ne peut pas être vide")
    return normalized


def _validate_output_paths(*paths: str | pathlib.Path | None) -> None:
    seen: set[pathlib.Path] = set()
    for path in paths:
        if path is None:
            continue
        destination = pathlib.Path(path)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"la destination existe déjà: {destination}")
        resolved = destination.resolve()
        if resolved in seen:
            raise ValueError(f"plusieurs sorties désignent le même fichier: {destination}")
        seen.add(resolved)


def _scoped_where(
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    label: str | None = None,
    boot_scoped: bool = False,
    exclude_labels: Sequence[str] = (),
) -> tuple[str, list[str | int]]:
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    if label is not None:
        clause, l_params = _label_exists_clause(label, boot_scoped=boot_scoped)
        where = (where + " AND " + clause) if where else (" WHERE " + clause)
        params.extend(l_params)
    if exclude_labels:
        placeholders = ", ".join("?" for _ in exclude_labels)
        match = label_applies_sql(boot_scoped=boot_scoped)
        clause = f"NOT EXISTS (SELECT 1 FROM labels AS l WHERE l.label IN ({placeholders}) AND {match})"
        where += (" AND " if where else " WHERE ") + clause
        params.extend(exclude_labels)
    return where, params


def _robust_center_scale(values: list[float]) -> tuple[float, float, str] | None:
    n = len(values)
    if n < 2:
        return None
    ordered = sorted(values)
    median = _quantile(ordered, 0.50)
    abs_devs = sorted(abs(v - median) for v in ordered)
    mad = _quantile(abs_devs, 0.50)
    if mad is not None and mad > 0.0:
        return median, mad / _MAD_SCALE, "mad"
    mean = sum(ordered) / n
    var = sum((v - mean) ** 2 for v in ordered) / (n - 1)
    std = math.sqrt(max(0.0, var))
    if std > 0.0:
        return mean, std, "std"
    return None


def _fit_baseline(
    conn: sqlite3.Connection,
    columns: Sequence[str],
    where: str,
    params: Sequence[str | int],
    control_for: str | None = None,
) -> tuple[int, list[FeatureBaseline], list[str]]:
    total = conn.execute("SELECT COUNT(*) FROM samples AS s" + where, params).fetchone()[0]
    if total < 2:
        raise ValueError("la référence doit contenir au moins 2 mesures")
    prefix = (where + " AND ") if where else " WHERE "
    fitted: list[FeatureBaseline] = []
    skipped: list[str] = []
    qx = quote_identifier(control_for) if control_for is not None else None
    for col in columns:
        if col == control_for:
            continue
        qc = quote_identifier(col)
        if qx is None:
            values = [
                row[0]
                for row in conn.execute(
                    f"SELECT {qc} FROM samples AS s{prefix}{qc} IS NOT NULL",
                    params,
                )
                if _is_finite_number(row[0])
            ]
            stats = _robust_center_scale(values)
            if stats is None:
                skipped.append(col)
            else:
                center, scale, method = stats
                fitted.append(FeatureBaseline(col, center, scale, method, len(values)))
        else:
            pairs = [
                (x, y) for x, y in conn.execute(
                    f"SELECT {qx}, {qc} FROM samples AS s{prefix}{qx} IS NOT NULL AND {qc} IS NOT NULL",
                    params,
                )
                if _is_finite_number(x) and _is_finite_number(y)
            ]
            n = len(pairs)
            if n < 3:
                skipped.append(col)
                continue
            mx = sum(x for x, _ in pairs) / n
            my = sum(y for _, y in pairs) / n
            sxx = sum((x - mx) ** 2 for x, _ in pairs)
            if sxx <= 0.0:
                skipped.append(col)
                continue
            slope = sum((x - mx) * (y - my) for x, y in pairs) / sxx
            intercept = my - slope * mx
            residuals = [y - (intercept + slope * x) for x, y in pairs]
            stats = _robust_center_scale(residuals)
            if stats is None:
                skipped.append(col)
            else:
                center, scale, method = stats
                fitted.append(FeatureBaseline(col, center, scale, method, n, intercept, slope))
    if not fitted:
        raise ValueError("aucune métrique numérique non constante dans la référence")
    return total, fitted, skipped


def _fit_grouped_baseline(
    conn: sqlite3.Connection,
    selected: Sequence[str],
    where: str,
    params: Sequence[str | int],
    control_for: str | None,
    group_by: str | None,
) -> tuple[int, list[FeatureBaseline], list[str], dict[str, list[FeatureBaseline]]]:
    fit_cols = [col for col in selected if col != group_by]
    count, fitted, skipped = _fit_baseline(conn, fit_cols, where, params, control_for=control_for)
    grouped: dict[str, list[FeatureBaseline]] = {}
    if group_by is not None:
        column = quote_identifier(group_by)
        prefix = (where + " AND ") if where else " WHERE "
        values = conn.execute(
            f"SELECT DISTINCT s.{column} FROM samples AS s{prefix}s.{column} IS NOT NULL", params,
        ).fetchall()
        for (value,) in values:
            try:
                _, features, _ = _fit_baseline(
                    conn, fit_cols, f"{prefix}s.{column} = ?", [*params, value], control_for=control_for,
                )
            except ValueError:
                continue
            grouped[str(value)] = features
    return count, fitted, skipped, grouped


def _directional_mag(z: float, direction: str) -> float:
    if direction == "high":
        return z if z > 0.0 else 0.0
    if direction == "low":
        return -z if z < 0.0 else 0.0
    return abs(z)


def _score_sample(
    fitted: Sequence[FeatureBaseline],
    values: tuple,
    *,
    active_group: dict[str, FeatureBaseline] | None,
    control_value: float | None,
    direction: str,
    contributions: list[tuple[str, float, float, float, float]] | None = None,
    signed_residuals: list[float | None] | None = None,
) -> tuple[float, float, str] | None:
    max_abs = scaled_squares = 0.0
    top_sensor = ""
    n_obs = 0
    for index, (base_fb, value) in enumerate(zip(fitted, values)):
        if not _is_finite_number(value):
            continue
        fb = active_group.get(base_fb.column, base_fb) if active_group is not None else base_fb
        expected = fb.center
        if fb.intercept is not None:
            if not _is_finite_number(control_value):
                continue
            expected += fb.intercept + fb.slope * control_value
        z = (value - expected) / fb.scale
        if not math.isfinite(z):
            continue
        if signed_residuals is not None:
            signed_residuals[index] = z
        magnitude = _directional_mag(z, direction)
        if magnitude > max_abs:
            # Accumule les carrés à l'échelle du plus grand z pour éviter le débordement.
            ratio = max_abs / magnitude
            scaled_squares = 1.0 + scaled_squares * ratio * ratio
            max_abs = magnitude
            top_sensor = fb.column
        elif max_abs:
            ratio = magnitude / max_abs
            scaled_squares += ratio * ratio
        n_obs += 1
        if contributions is not None and magnitude > 0.0:
            contributions.append((fb.column, magnitude, z, value, expected))
    if not n_obs:
        return None
    return max_abs, max_abs * math.sqrt(min(1.0, scaled_squares / n_obs)), top_sensor


def _mean_score(scores: deque[float]) -> float:
    total = sum(scores)
    if math.isfinite(total):
        return total / len(scores)
    peak = max(scores)
    return peak * min(1.0, sum(score / peak for score in scores) / len(scores))


def _select_columns(
    numeric_names: list[str],
    columns: Sequence[str] | None,
    exclude_columns: Sequence[str] | None,
) -> list[str]:
    if columns is not None:
        if exclude_columns is not None:
            raise ValueError("--columns et --exclude-columns sont mutuellement exclusifs")
        if not columns:
            raise ValueError("aucune colonne sélectionnée")
        unknown = set(columns) - set(numeric_names)
        if unknown:
            raise ValueError(f"métriques numériques introuvables: {', '.join(sorted(unknown))}")
        if len(set(columns)) != len(columns):
            raise ValueError("colonnes dupliquées")
        return list(columns)
    excluded = set(exclude_columns or ())
    selected = [c for c in numeric_names if c not in excluded]
    if not selected and excluded:
        raise ValueError("toutes les colonnes numériques ont été exclues")
    return selected


def _f1_metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1_denominator = 2 * tp + fp + fn
    f1 = 2 * tp / f1_denominator if f1_denominator else None
    false_positive_rate = fp / (fp + tn) if (fp + tn) else None
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "false_positive_rate": false_positive_rate,
    }


def _roc_pr_auc(scored: Sequence[tuple[float, bool]]) -> tuple[float | None, float | None]:
    """Calcule ROC-AUC et average precision en groupant les scores ex æquo."""
    n_pos = sum(1 for _, pos in scored if pos)
    n_neg = len(scored) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None, None

    desc = sorted(scored, key=lambda item: item[0], reverse=True)
    n = len(desc)
    tp_cum = 0
    twice_concordant = 0
    ap_sum = 0.0
    i = 0
    while i < n:
        j = i + 1
        pos_in_tie = int(desc[i][1])
        while j < n and desc[j][0] == desc[i][0]:
            pos_in_tie += desc[j][1]
            j += 1
        if pos_in_tie:
            tp_cum += pos_in_tie
            ap_sum += (tp_cum / j) * pos_in_tie
            # Chaque positif devance les négatifs restants et compte pour moitié face aux ex æquo.
            neg_remaining = n_neg - (j - tp_cum)
            neg_tied = j - i - pos_in_tie
            twice_concordant += pos_in_tie * (2 * neg_remaining + neg_tied)
        i = j
    roc_auc = twice_concordant / (2 * n_pos * n_neg)
    pr_auc = ap_sum / n_pos
    return max(0.0, min(1.0, roc_auc)), max(0.0, min(1.0, pr_auc))


def detect_anomalies(
    db: SnapshotSource,
    *,
    baseline_label: str | None = None,
    baseline_boot: str | None = None,
    baseline_since: int | None = None,
    baseline_until: int | None = None,
    exclude_labels: Sequence[str] = (),
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    target_label: str | None = None,
    eval_label: str | None = None,
    negative_label: str | None = None,
    columns: Sequence[str] | None = None,
    exclude_columns: Sequence[str] | None = None,
    control_for: str | None = None,
    group_by: str | None = None,
    score_mode: str = "max",
    direction: str = "both",
    smooth: int = 1,
    max_gap_ms: int | None = None,
    threshold: float = 4.0,
    min_samples: int = 3,
    top_contributors: int = 3,
    event_margin_ms: int = 5000,
    load_model: str | pathlib.Path | None = None,
    save_model: str | pathlib.Path | None = None,
    export_scores: str | pathlib.Path | None = None,
    include_residuals: bool = False,
    export_labels: str | pathlib.Path | None = None,
    label_name: str = "candidate_anomaly",
) -> dict:
    """Ajuste ou charge une référence robuste et détecte les épisodes anormaux."""
    if score_mode not in ("max", "rms"):
        raise ValueError("--score-mode doit valoir 'max' ou 'rms'")
    if direction not in ("both", "high", "low"):
        raise ValueError("--direction doit valoir 'both', 'high' ou 'low'")
    if smooth < 1:
        raise ValueError("--smooth doit être >= 1")
    if max_gap_ms is not None and max_gap_ms < 1:
        raise ValueError("--max-gap-ms doit être >= 1")
    if export_labels is not None and not label_name.strip():
        raise ValueError("--label-name ne peut pas être vide")
    if include_residuals and export_scores is None:
        raise ValueError("--include-residuals nécessite --export-scores")
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("--threshold doit être un nombre fini > 0")
    if min_samples < 1:
        raise ValueError("--min-samples doit être >= 1")
    if top_contributors < 1:
        raise ValueError("top_contributors doit être >= 1")
    if event_margin_ms < 0:
        raise ValueError("--event-margin-ms doit être >= 0")
    if load_model is not None and save_model is not None:
        raise ValueError("--load-model et --save-model sont mutuellement exclusifs")
    _validate_output_paths(save_model, export_scores, export_labels)
    validate_time_range(baseline_since, baseline_until)
    validate_time_range(since, until)
    baseline_label = _normalize_label(baseline_label, "--baseline-label")
    target_label = _normalize_label(target_label, "--target-label")
    eval_label, negative_label = _evaluation_labels(eval_label, negative_label)
    exclude_labels = _excluded_labels(exclude_labels)
    if baseline_label in exclude_labels:
        raise ValueError("le label de référence ne peut pas faire partie de --exclude-label")
    if load_model is not None and exclude_labels:
        raise ValueError("--exclude-label s'applique à l'ajustement d'une nouvelle référence")

    with read_snapshot(db) as conn:
        scoped_labels = has_label_boot_id(conn)
        base_where, base_params = _scoped_where(
            boot_id=baseline_boot, since=baseline_since, until=baseline_until, label=baseline_label,
            boot_scoped=scoped_labels, exclude_labels=exclude_labels,
        )
        target_where, target_params = _scoped_where(
            boot_id=boot_id, since=since, until=until, label=target_label, boot_scoped=scoped_labels,
        )
        metrics, order_col = _numeric_metrics(conn)
        numeric_names = [name for name, _ in metrics]
        all_cols = {f[1] for f in conn.execute("PRAGMA table_info(samples)").fetchall()}
        selected = _select_columns(numeric_names, columns, exclude_columns)

        grouped_fitted: dict[str, dict[str, FeatureBaseline]] = {}
        if load_model is not None:
            loaded_meta, loaded_features, loaded_grouped = load_baseline_model(load_model)
            control_for = loaded_meta.get("control_for")
            group_by = loaded_meta.get("group_by")
            if control_for is not None and control_for not in numeric_names:
                raise ValueError(f"colonne de contrôle du modèle absente: {control_for!r}")
            if group_by is not None and group_by not in all_cols:
                raise ValueError(f"colonne de régime du modèle absente: {group_by!r}")
            selected_set = set(selected)
            fitted = [fb for fb in loaded_features if fb.column in selected_set]
            skipped = [fb.column for fb in loaded_features if fb.column not in selected_set]
            if not fitted:
                raise ValueError("aucune métrique du modèle n'est présente dans la base cible")
            for g_key, g_feats in loaded_grouped.items():
                grouped_fitted[g_key] = {fb.column: fb for fb in g_feats if fb.column in selected_set}
            baseline_meta = {
                **loaded_meta,
                "loaded_from": str(load_model),
                "features_used": len(fitted),
                "features_skipped": skipped,
            }
        else:
            if control_for is not None and control_for not in numeric_names:
                raise ValueError(f"colonne de contrôle introuvable: {control_for!r}")
            if group_by is not None and group_by not in all_cols:
                raise ValueError(f"colonne de régime introuvable: {group_by!r}")
            baseline_count, fitted, skipped, grouped_lists = _fit_grouped_baseline(
                conn, selected, base_where, base_params, control_for, group_by,
            )
            grouped_fitted = {key: {fb.column: fb for fb in columns} for key, columns in grouped_lists.items()}
            baseline_meta = {
                "label": baseline_label,
                "excluded_labels": list(exclude_labels),
                "boot_id": baseline_boot,
                "window": {"since": baseline_since, "until": baseline_until},
                "control_for": control_for,
                "group_by": group_by,
                "groups_fitted": sorted(grouped_fitted),
                "samples": baseline_count,
                "features_used": len(fitted),
                "features_skipped": skipped,
            }
            if save_model is not None:
                save_baseline_model(save_model, baseline_meta, fitted, grouped_lists or None)

        projection = ", ".join(f"s.{quote_identifier(fb.column)}" for fb in fitted)
        control_select = f", s.{quote_identifier(control_for)}" if control_for is not None else ""
        group_select = f", s.{quote_identifier(group_by)}" if group_by is not None else ""
        eval_select = ""
        query_params: list[str | int] = []
        if eval_label is not None:
            clause, e_params = _label_exists_clause(eval_label, boot_scoped=scoped_labels)
            eval_select = f", ({clause}) AS is_eval_positive"
            query_params.extend(e_params)
        if negative_label is not None:
            clause, e_params = _label_exists_clause(negative_label, boot_scoped=scoped_labels)
            eval_select += f", ({clause}) AS is_eval_negative"
            query_params.extend(e_params)
        query_params.extend(target_params)
        sample_select = ""
        if export_scores is not None or eval_label is not None:
            sample_select = f", s.{quote_identifier(order_col)}"

        cursor = conn.execute(
            f"SELECT s.boot_id, s.ts, {projection}{control_select}{group_select}{eval_select}{sample_select}"
            f" FROM samples AS s{target_where}"
            f" ORDER BY s.boot_id, s.{quote_identifier(order_col)}",
            query_params,
        )

        episodes: list[dict] = []
        total_samples = scored_samples = unscored_positives = unscored_negatives = 0
        unlabelled = conflicting = evaluated_episodes = 0
        anomalous_samples = 0
        # Pour l'évaluation : on attend la fin de chaque run pour savoir s'il atteint min_samples.
        tp = fp = fn = tn = 0
        eval_scores: list[tuple[float, bool]] = []
        positive_runs: list[tuple[str, int, int]] = []

        run_boot = ""
        run_ts_start = run_ts_end = 0
        run_key_start = run_key_end = 0
        run_len = 0
        run_peak = 0.0
        run_rms_mean = 0.0
        run_eval_pos = 0
        run_eval_neg = 0
        # column -> (peak_abs_z, signed_peak_z, observed_at_peak, baseline_center)
        run_contrib: dict[str, tuple[float, float, float, float]] = {}

        def flush_run() -> None:
            nonlocal run_len, run_peak, run_rms_mean
            nonlocal run_eval_pos, run_eval_neg, run_contrib, anomalous_samples, evaluated_episodes, tp, fp, fn, tn
            if run_len == 0:
                return
            if run_len >= min_samples:
                anomalous_samples += run_len
                if eval_label is not None:
                    tp += run_eval_pos
                    fp += run_eval_neg
                    evaluated_episodes += int(bool(run_eval_pos or run_eval_neg))
                    if run_eval_pos:
                        positive_runs.append((run_boot, run_key_start, run_key_end))
                ranked = sorted(
                    run_contrib.items(),
                    key=lambda kv: (-kv[1][0], kv[0]),
                )[:top_contributors]
                episodes.append({
                    "boot_id": run_boot,
                    "ts_start": run_ts_start,
                    "ts_end": run_ts_end,
                    "sample_count": run_len,
                    "peak_score": run_peak,
                    "mean_rms_z": run_rms_mean,
                    "top_contributors": [
                        {
                            "column": col,
                            "peak_z": signed_z,
                            "observed_at_peak": obs,
                            "baseline_center": center,
                        }
                        for col, (_, signed_z, obs, center) in ranked
                    ],
                })
            elif eval_label is not None:
                # Run trop court -> prédit négatif.
                fn += run_eval_pos
                tn += run_eval_neg
            run_len = 0
            run_peak = 0.0
            run_rms_mean = 0.0
            run_eval_pos = 0
            run_eval_neg = 0
            run_contrib = {}

        n_feat = len(fitted)
        has_control = control_for is not None
        has_group = group_by is not None

        scores_path = pathlib.Path(export_scores) if export_scores is not None else None
        with _output(scores_path) if scores_path is not None else nullcontext() as scores_stream:
            scores_writer = csv.writer(scores_stream, lineterminator="\n") if scores_stream is not None else None
            if scores_writer is not None:
                header = [
                    "ts", "boot_id", "score", "max_abs_z", "rms_z", "top_sensor", "exceeds_threshold", "sample_id",
                ]
                if include_residuals:
                    header.extend(f"residual_{feature.column}" for feature in fitted)
                scores_writer.writerow(header)
            smooth_window: deque[float] = deque(maxlen=smooth)
            previous: tuple[str, int] | None = None
            for row in cursor:
                boot, ts = row[:2]
                values = row[2 : 2 + n_feat]
                idx = 2 + n_feat
                ctrl_val = row[idx] if has_control else None
                if has_control:
                    idx += 1
                grp_val = row[idx] if has_group else None
                if has_group:
                    idx += 1
                truth = bool(row[idx]) if eval_label is not None else None
                if negative_label is not None and truth == bool(row[idx + 1]):
                    conflicting += int(truth is True)
                    unlabelled += int(truth is False)
                    truth = None
                sample_key = row[-1] if sample_select else ts
                total_samples += 1

                if starts_sample_segment(previous, boot, ts, max_gap_ms):
                    smooth_window.clear()
                    flush_run()
                previous = boot, ts

                active_group = grouped_fitted.get(str(grp_val)) if (has_group and grp_val is not None) else None
                z_obs: list[tuple[str, float, float, float, float]] = []
                signed_residuals: list[float | None] | None = [None] * n_feat if include_residuals else None
                sample = _score_sample(
                    fitted, values, active_group=active_group, control_value=ctrl_val,
                    direction=direction, contributions=z_obs, signed_residuals=signed_residuals,
                )
                if sample is not None:
                    scored_samples += 1
                    max_abs, rms_z, top_sensor = sample
                    raw_score = rms_z if score_mode == "rms" else max_abs
                    smooth_window.append(raw_score)
                    sample_score = _mean_score(smooth_window)
                    if truth is not None:
                        eval_scores.append((sample_score, truth))
                else:
                    smooth_window.clear()
                    unscored_positives += int(truth is True)
                    unscored_negatives += int(truth is False)
                    max_abs = rms_z = sample_score = 0.0
                    top_sensor = ""

                exceeds = sample is not None and sample_score >= threshold
                if scores_writer is not None:
                    record = [
                        ts,
                        boot,
                        f"{sample_score:.6f}" if sample is not None else "",
                        f"{max_abs:.6f}" if sample is not None else "",
                        f"{rms_z:.6f}" if sample is not None else "",
                        top_sensor,
                        int(exceeds),
                        sample_key if order_col == "sample_id" else None,
                    ]
                    if signed_residuals is not None:
                        record.extend(signed_residuals)
                    scores_writer.writerow(record)

                if exceeds:
                    if run_len == 0:
                        run_boot = boot
                        run_ts_start = ts
                        run_key_start = sample_key
                    run_ts_end = ts
                    run_key_end = sample_key
                    run_len += 1
                    if sample_score > run_peak:
                        run_peak = sample_score
                    run_rms_mean += (rms_z - run_rms_mean) / run_len
                    if truth is True:
                        run_eval_pos += 1
                    elif truth is False:
                        run_eval_neg += 1
                    for column, magnitude, z, val, expected in z_obs:
                        prev = run_contrib.get(column)
                        if prev is None or magnitude > prev[0]:
                            run_contrib[column] = (magnitude, z, val, expected)
                else:
                    flush_run()
                    if truth is True:
                        fn += 1
                    elif truth is False:
                        tn += 1
        flush_run()

        event_cols = {row[1] for row in conn.execute("PRAGMA table_info(events)")}
        for ep in episodes:
            if event_cols:
                event_params = [ep["ts_start"] - event_margin_ms, ep["ts_end"] + event_margin_ms]
                boot_filter = ""
                if "boot_id" in event_cols:
                    # Les événements historiques restent rapprochés par leur horodatage.
                    boot_filter = " AND (boot_id = ? OR boot_id IS NULL)"
                    event_params.append(ep["boot_id"])
                ev_rows = conn.execute(
                    "SELECT ts, source, kind, severity, message FROM events"
                    f" WHERE ts >= ? AND ts <= ?{boot_filter} ORDER BY ts, id",
                    event_params,
                ).fetchall()
                ep["events"] = [
                    {"ts": r[0], "source": r[1], "kind": r[2], "severity": r[3], "message": r[4]}
                    for r in ev_rows
                ]
            else:
                ep["events"] = []

        episode_eval = None
        if eval_label is not None:
            # Une annotation compte seulement si la cible contient une mesure de sa fenêtre.
            gt_scope = (target_where + " AND ") if target_where else " WHERE "
            gt_query = (
                "SELECT gt.id FROM labels AS gt WHERE gt.label = ?"
                f" AND EXISTS (SELECT 1 FROM samples AS s{gt_scope}{label_applies_sql('gt', boot_scoped=scoped_labels)}"
            )
            gt_params = [eval_label, *target_params]
            if negative_label is not None:
                clause, params = _label_exists_clause(negative_label, boot_scoped=scoped_labels)
                gt_query += " AND NOT " + clause
                gt_params.extend(params)
            gt_rows = conn.execute(gt_query + ")", gt_params).fetchall()
            matched_gt: set[int] = set()
            run_scope = f" AND s.boot_id = ? AND s.{quote_identifier(order_col)} BETWEEN ? AND ?)"
            for run in positive_runs:
                matched_gt.update(row[0] for row in conn.execute(gt_query + run_scope, [*gt_params, *run]))
            matched_ep = len(positive_runs)
            ep_prec = matched_ep / evaluated_episodes if evaluated_episodes else None
            ep_rec = len(matched_gt) / len(gt_rows) if gt_rows else None
            ep_f1 = 0.0 if evaluated_episodes or gt_rows else None
            if matched_ep:
                ep_f1 = 2 * ep_prec * ep_rec / (ep_prec + ep_rec)
            episode_eval = {
                "gt_windows": len(gt_rows),
                "detected_episodes": len(episodes),
                "evaluated_episodes": evaluated_episodes,
                "matched_gt_windows": len(matched_gt),
                "matched_episodes": matched_ep,
                "episode_precision": ep_prec,
                "episode_recall": ep_rec,
                "episode_f1": ep_f1,
            }

    if export_labels is not None:
        lbl_path = pathlib.Path(export_labels)
        clean_name = label_name.strip()
        candidates = [
            {
                "ts_start": ep["ts_start"],
                "ts_end": ep["ts_end"] + 1,
                "label": clean_name,
                "boot_id": ep["boot_id"],
                "notes": (
                    f"peak={ep['peak_score']:.2f}, n={ep['sample_count']}, "
                    + ", ".join(f"{c['column']}(z={c['peak_z']:+.1f})" for c in ep["top_contributors"])
                ),
            }
            for ep in episodes
        ]
        with _output(lbl_path) as stream:
            json.dump(candidates, stream, ensure_ascii=False, indent=2)
            stream.write("\n")

    result = {
        "baseline": baseline_meta,
        "target": {
            "label": target_label,
            "boot_id": boot_id,
            "window": {"since": since, "until": until},
            "samples": total_samples,
            "scored_samples": scored_samples,
            "unscored_samples": total_samples - scored_samples,
            "anomalous_samples": anomalous_samples,
            "anomalous_pct": (anomalous_samples / total_samples * 100.0) if total_samples else None,
        },
        "score_mode": score_mode,
        "direction": direction,
        "smooth": smooth,
        "max_gap_ms": max_gap_ms,
        "threshold": threshold,
        "min_samples": min_samples,
        "episodes": episodes,
    }
    if eval_label is not None:
        roc_auc, pr_auc = _roc_pr_auc(eval_scores)
        result["evaluation"] = {
            "label": eval_label,
            "negative_label": negative_label,
            "unlabelled_samples": unlabelled,
            "conflicting_samples": conflicting,
            "unscored_positives": unscored_positives,
            **_f1_metrics(tp, fp, fn, tn),
            "scored_only": _f1_metrics(tp, fp, fn - unscored_positives, tn - unscored_negatives),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            **(episode_eval or {}),
        }
    return result


_DEFAULT_TUNE_THRESHOLDS = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0)


def _evaluate_scores_at_threshold(
    scored: Sequence[tuple[bool, float | None, bool | None]],
    threshold: float,
    min_samples: int,
) -> dict:
    tp = fp = fn = tn = 0
    episodes = evaluated_episodes = 0
    run_len = 0
    run_pos = run_neg = 0

    def flush() -> None:
        nonlocal tp, fp, fn, tn, episodes, evaluated_episodes, run_len, run_pos, run_neg
        if run_len == 0:
            return
        if run_len >= min_samples:
            episodes += 1
            evaluated_episodes += int(bool(run_pos or run_neg))
            tp += run_pos
            fp += run_neg
        else:
            fn += run_pos
            tn += run_neg
        run_len = 0
        run_pos = 0
        run_neg = 0

    for starts_segment, score, is_pos in scored:
        if starts_segment:
            flush()
        if score is not None and score >= threshold:
            run_len += 1
            if is_pos is True:
                run_pos += 1
            elif is_pos is False:
                run_neg += 1
        else:
            flush()
            if is_pos is True:
                fn += 1
            elif is_pos is False:
                tn += 1
    flush()
    return {
        "threshold": threshold, "episodes": episodes, "evaluated_episodes": evaluated_episodes,
        **_f1_metrics(tp, fp, fn, tn),
    }


def tune_threshold(
    db: SnapshotSource,
    *,
    eval_label: str | None = None,
    negative_label: str | None = None,
    calibration_quantile: float | None = None,
    max_false_positive_rate: float | None = None,
    baseline_label: str | None = None,
    baseline_boot: str | None = None,
    baseline_since: int | None = None,
    baseline_until: int | None = None,
    exclude_labels: Sequence[str] = (),
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    target_label: str | None = None,
    columns: Sequence[str] | None = None,
    exclude_columns: Sequence[str] | None = None,
    control_for: str | None = None,
    group_by: str | None = None,
    score_mode: str = "max",
    direction: str = "both",
    smooth: int = 1,
    max_gap_ms: int | None = None,
    thresholds: Sequence[float] | None = None,
    min_samples: int = 3,
    load_model: str | pathlib.Path | None = None,
    export_curve: str | pathlib.Path | None = None,
) -> dict:
    """Ajuste un seuil par F1 sur des labels ou par quantile sur une cible normale."""
    if score_mode not in ("max", "rms"):
        raise ValueError("--score-mode doit valoir 'max' ou 'rms'")
    if direction not in ("both", "high", "low"):
        raise ValueError("--direction doit valoir 'both', 'high' ou 'low'")
    if smooth < 1:
        raise ValueError("--smooth doit être >= 1")
    if max_gap_ms is not None and max_gap_ms < 1:
        raise ValueError("--max-gap-ms doit être >= 1")
    baseline_label = _normalize_label(baseline_label, "--baseline-label")
    target_label = _normalize_label(target_label, "--target-label")
    eval_label, negative_label = _evaluation_labels(eval_label, negative_label)
    exclude_labels = _excluded_labels(exclude_labels)
    if baseline_label in exclude_labels or (calibration_quantile is not None and target_label in exclude_labels):
        raise ValueError("un label sélectionné pour la référence ou la calibration figure aussi dans --exclude-label")
    if calibration_quantile is None:
        if eval_label is None:
            raise ValueError("renseignez --eval-label pour calibrer par F1")
        if load_model is not None and exclude_labels:
            raise ValueError("--exclude-label nécessite une nouvelle référence ou une calibration par quantile")
    else:
        if not 0 < calibration_quantile < 1:
            raise ValueError("--calibrate-quantile doit être compris strictement entre 0 et 1")
        if eval_label is not None or thresholds is not None or export_curve is not None:
            raise ValueError("--calibrate-quantile exclut --eval-label, --thresholds et --export-curve")
        if target_label is None and (since is None or until is None):
            raise ValueError("spécifiez --target-label ou une fenêtre --since/--until normale pour la calibration")
    if min_samples < 1:
        raise ValueError("--min-samples doit être >= 1")
    if max_false_positive_rate is not None:
        if not 0 <= max_false_positive_rate <= 1:
            raise ValueError("--max-fpr doit être compris entre 0 et 1")
        if calibration_quantile is not None:
            raise ValueError("--max-fpr s'applique à la calibration par F1")
    grid = list(_DEFAULT_TUNE_THRESHOLDS if thresholds is None else thresholds)
    if not grid or any(not math.isfinite(t) or t <= 0 for t in grid):
        raise ValueError("--thresholds doit contenir des nombres finis > 0")
    validate_time_range(baseline_since, baseline_until)
    validate_time_range(since, until)

    with read_snapshot(db) as conn:
        scoped_labels = has_label_boot_id(conn)
        base_where, base_params = _scoped_where(
            boot_id=baseline_boot, since=baseline_since, until=baseline_until, label=baseline_label,
            boot_scoped=scoped_labels, exclude_labels=exclude_labels,
        )
        target_where, target_params = _scoped_where(
            boot_id=boot_id, since=since, until=until, label=target_label, boot_scoped=scoped_labels,
            exclude_labels=exclude_labels if calibration_quantile is not None else (),
        )
        metrics, order_col = _numeric_metrics(conn)
        numeric_names = [name for name, _ in metrics]
        all_cols = {f[1] for f in conn.execute("PRAGMA table_info(samples)").fetchall()}
        selected = _select_columns(numeric_names, columns, exclude_columns)

        if calibration_quantile is not None and load_model is None:
            filters = [scope.removeprefix(" WHERE ") for scope in (base_where, target_where) if scope]
            overlap = " WHERE " + " AND ".join(filters) if filters else ""
            if conn.execute(
                f"SELECT 1 FROM samples AS s{overlap} LIMIT 1", [*base_params, *target_params],
            ).fetchone():
                raise ValueError("les fenêtres de référence et de calibration partagent des mesures")

        grouped_fitted: dict[str, dict[str, FeatureBaseline]] = {}
        if load_model is not None:
            loaded_meta, loaded_features, loaded_grouped = load_baseline_model(load_model)
            control_for = loaded_meta.get("control_for")
            group_by = loaded_meta.get("group_by")
            if control_for is not None and control_for not in numeric_names:
                raise ValueError(f"colonne de contrôle du modèle absente: {control_for!r}")
            if group_by is not None and group_by not in all_cols:
                raise ValueError(f"colonne de régime du modèle absente: {group_by!r}")
            selected_set = set(selected)
            fitted = [fb for fb in loaded_features if fb.column in selected_set]
            if not fitted:
                raise ValueError("aucune métrique du modèle n'est présente dans la base cible")
            for g_key, g_feats in loaded_grouped.items():
                grouped_fitted[g_key] = {fb.column: fb for fb in g_feats if fb.column in selected_set}
        else:
            if control_for is not None and control_for not in numeric_names:
                raise ValueError(f"colonne de contrôle introuvable: {control_for!r}")
            if group_by is not None and group_by not in all_cols:
                raise ValueError(f"colonne de régime introuvable: {group_by!r}")
            _, fitted, _, grouped_lists = _fit_grouped_baseline(
                conn, selected, base_where, base_params, control_for, group_by,
            )
            grouped_fitted = {key: {fb.column: fb for fb in columns} for key, columns in grouped_lists.items()}

        projection = ", ".join(f"s.{quote_identifier(fb.column)}" for fb in fitted)
        control_select = f", s.{quote_identifier(control_for)}" if control_for is not None else ""
        group_select = f", s.{quote_identifier(group_by)}" if group_by is not None else ""
        eval_sql, e_params = ("0", []) if eval_label is None else _label_exists_clause(eval_label, boot_scoped=scoped_labels)
        negative_sql, negative_params = ("0", [])
        if negative_label is not None:
            negative_sql, negative_params = _label_exists_clause(negative_label, boot_scoped=scoped_labels)
        cursor = conn.execute(
            f"SELECT s.boot_id, s.ts, {projection}{control_select}{group_select}, ({eval_sql}), ({negative_sql})"
            f" FROM samples AS s{target_where}"
            f" ORDER BY s.boot_id, s.{quote_identifier(order_col)}",
            [*e_params, *negative_params, *target_params],
        )
        n_feat = len(fitted)
        has_control = control_for is not None
        has_group = group_by is not None
        scored: list[tuple[bool, float | None, bool | None]] = []
        unlabelled = conflicting = 0
        smooth_window: deque[float] = deque(maxlen=smooth)
        previous: tuple[str, int] | None = None
        for row in cursor:
            boot, ts = row[:2]
            starts_segment = starts_sample_segment(previous, boot, ts, max_gap_ms)
            if starts_segment:
                smooth_window.clear()
            previous = boot, ts
            values = row[2 : 2 + n_feat]
            idx = 2 + n_feat
            ctrl_val = row[idx] if has_control else None
            if has_control:
                idx += 1
            grp_val = row[idx] if has_group else None
            if has_group:
                idx += 1
            truth = bool(row[idx]) if eval_label is not None else None
            if negative_label is not None and truth == bool(row[idx + 1]):
                conflicting += int(truth is True)
                unlabelled += int(truth is False)
                truth = None
            active_group = grouped_fitted.get(str(grp_val)) if (has_group and grp_val is not None) else None
            sample = _score_sample(fitted, values, active_group=active_group, control_value=ctrl_val, direction=direction)
            if sample is not None:
                max_abs, rms_z, _ = sample
                raw_score = rms_z if score_mode == "rms" else max_abs
                smooth_window.append(raw_score)
                sample_score: float | None = _mean_score(smooth_window)
            else:
                smooth_window.clear()
                sample_score = None
            scored.append((starts_segment, sample_score, truth))

    if calibration_quantile is not None:
        ordered_scores = sorted(score for _, score, _ in scored if score is not None)
        if not ordered_scores:
            raise ValueError("aucune mesure de calibration n'a reçu de score")
        rank = math.ceil(calibration_quantile * len(ordered_scores))
        calibration_score = ordered_scores[rank - 1]
        threshold = math.nextafter(calibration_score, math.inf)
        if not math.isfinite(threshold):
            raise ValueError("les scores de calibration dépassent les valeurs de seuil représentables")
        calibration_alerts = len(ordered_scores) - bisect_right(ordered_scores, calibration_score)
        return {
            "target": {"label": target_label, "boot_id": boot_id, "since": since, "until": until},
            "quantile": calibration_quantile,
            "excluded_labels": list(exclude_labels),
            "quantile_score": calibration_score,
            "threshold": threshold,
            "calibration_alerts": calibration_alerts,
            "calibration_alert_rate": calibration_alerts / len(ordered_scores),
            "samples": len(scored),
            "scored_samples": len(ordered_scores),
            "unscored_samples": len(scored) - len(ordered_scores),
            "score_mode": score_mode,
            "direction": direction,
            "smooth": smooth,
            "max_gap_ms": max_gap_ms,
        }

    results = [_evaluate_scores_at_threshold(scored, t, min_samples) for t in sorted(set(grid))]
    feasible = [
        row for row in results
        if max_false_positive_rate is None
        or (row["false_positive_rate"] is not None and row["false_positive_rate"] <= max_false_positive_rate)
    ]
    best = max(
        feasible,
        key=lambda r: (
            r["f1"] if r["f1"] is not None else -1.0,
            r["precision"] if r["precision"] is not None else -1.0,
            r["threshold"],
        ),
        default=None,
    )
    scored_samples = sum(score is not None for _, score, _ in scored)
    eval_scores = [(score, pos) for _, score, pos in scored if score is not None and pos is not None]
    roc_auc, pr_auc = _roc_pr_auc(eval_scores)
    if export_curve is not None:
        curve_path = pathlib.Path(export_curve)
        with _output(curve_path) as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["threshold", "episodes", "tp", "fp", "fn", "tn", "tpr", "fpr", "precision", "recall", "f1"])
            for r in results:
                fmt_opt = lambda v: "" if v is None else f"{v:.6f}"
                writer.writerow([
                    r["threshold"], r["episodes"], r["tp"], r["fp"], r["fn"], r["tn"],
                    fmt_opt(r["recall"]), fmt_opt(r["false_positive_rate"]), fmt_opt(r["precision"]),
                    fmt_opt(r["recall"]), fmt_opt(r["f1"]),
                ])
    return {
        "eval_label": eval_label,
        "negative_label": negative_label,
        "max_false_positive_rate": max_false_positive_rate,
        "feasible_thresholds": len(feasible),
        "excluded_labels": list(exclude_labels),
        "samples": len(scored),
        "scored_samples": scored_samples,
        "unscored_samples": len(scored) - scored_samples,
        "unscored_positives": sum(score is None and positive is True for _, score, positive in scored),
        "unlabelled_samples": unlabelled,
        "conflicting_samples": conflicting,
        "min_samples": min_samples,
        "max_gap_ms": max_gap_ms,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "best": best,
        "grid": results,
    }


def benchmark_configs(
    db: str | pathlib.Path,
    *,
    eval_label: str,
    negative_label: str | None = None,
    max_false_positive_rate: float | None = None,
    baseline_label: str | None = None,
    baseline_boot: str | None = None,
    baseline_since: int | None = None,
    baseline_until: int | None = None,
    exclude_labels: Sequence[str] = (),
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    target_label: str | None = None,
    columns: Sequence[str] | None = None,
    exclude_columns: Sequence[str] | None = None,
    control_for: str | None = None,
    group_by: str | None = None,
    direction: str = "both",
    smooth: int = 1,
    max_gap_ms: int | None = None,
    thresholds: Sequence[float] | None = None,
    min_samples: int = 3,
) -> dict:
    """Compare plusieurs stratégies de détection sur un même dataset labellisé."""
    eval_label, negative_label = _evaluation_labels(eval_label, negative_label)
    if eval_label is None:
        raise ValueError("renseignez --eval-label pour comparer les configurations")
    exclude_labels = _excluded_labels(exclude_labels)
    variants: list[tuple[str, str | None, str | None]] = [("raw", None, None)]
    if control_for is not None:
        variants.append((f"control({control_for})", control_for, None))
    if group_by is not None:
        variants.append((f"group({group_by})", None, group_by))
    if control_for is not None and group_by is not None:
        variants.append((f"control({control_for})+group({group_by})", control_for, group_by))

    runs: list[dict] = []
    with read_snapshot(db) as conn:
        for name, ctrl, grp in variants:
            for mode in ("max", "rms"):
                tuned = tune_threshold(
                    conn,
                    eval_label=eval_label,
                    negative_label=negative_label,
                    max_false_positive_rate=max_false_positive_rate,
                    baseline_label=baseline_label,
                    baseline_boot=baseline_boot,
                    baseline_since=baseline_since,
                    baseline_until=baseline_until,
                    exclude_labels=exclude_labels,
                    boot_id=boot_id,
                    since=since,
                    until=until,
                    target_label=target_label,
                    columns=columns,
                    exclude_columns=exclude_columns,
                    control_for=ctrl,
                    group_by=grp,
                    score_mode=mode,
                    direction=direction,
                    smooth=smooth,
                    max_gap_ms=max_gap_ms,
                    thresholds=thresholds,
                    min_samples=min_samples,
                )
                best = tuned["best"] or {}
                runs.append({
                    "name": f"{name}/{mode}",
                    "control_for": ctrl,
                    "group_by": grp,
                    "score_mode": mode,
                    "scored_samples": tuned["scored_samples"],
                    "unscored_samples": tuned["unscored_samples"],
                    "unlabelled_samples": tuned["unlabelled_samples"],
                    "conflicting_samples": tuned["conflicting_samples"],
                    "roc_auc": tuned["roc_auc"],
                    "pr_auc": tuned["pr_auc"],
                    "best_threshold": best.get("threshold"),
                    "best_f1": best.get("f1"),
                    "best_precision": best.get("precision"),
                    "best_recall": best.get("recall"),
                    "best_false_positive_rate": best.get("false_positive_rate"),
                })

    runs.sort(
        key=lambda r: (
            r["best_threshold"] is None,
            -(r["pr_auc"] if r["pr_auc"] is not None else -1.0),
            -(r["roc_auc"] if r["roc_auc"] is not None else -1.0),
            -(r["best_f1"] if r["best_f1"] is not None else -1.0),
            r["name"],
        )
    )
    return {
        "eval_label": eval_label,
        "negative_label": negative_label,
        "max_false_positive_rate": max_false_positive_rate,
        "excluded_labels": list(exclude_labels),
        "min_samples": min_samples,
        "max_gap_ms": max_gap_ms,
        "best": runs[0] if runs and runs[0]["best_threshold"] is not None else None,
        "runs": runs,
    }


def check_model_compatibility(
    db: str | pathlib.Path,
    model_path: str | pathlib.Path,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
) -> dict:
    """Vérifie la compatibilité d'un modèle JSON sauvegardé avec une base cible."""
    validate_time_range(since, until)
    meta, features, grouped = load_baseline_model(model_path)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    with read_snapshot(db) as conn:
        metrics, _ = _numeric_metrics(conn)
        numeric_set = {name for name, _ in metrics}
        all_cols = {f[1] for f in conn.execute("PRAGMA table_info(samples)").fetchall()}

        model_cols = [fb.column for fb in features]
        matched = [c for c in model_cols if c in numeric_set]
        missing = [c for c in model_cols if c not in numeric_set]

        control_for = meta.get("control_for")
        control_ok = control_for is None or control_for in numeric_set
        checked = list(matched)
        if control_for is not None and control_ok and control_for not in checked:
            checked.append(control_for)
        aggregates = ["COUNT(*)"]
        for column in checked:
            condition = _finite_condition(f"s.{quote_identifier(column)}")
            aggregates.append(f"COUNT(CASE WHEN {condition} THEN 1 END)")
        target_count, *observations = conn.execute(
            f"SELECT {', '.join(aggregates)} FROM samples AS s{where}", params,
        ).fetchone()
        counts = dict(zip(checked, observations))

        group_by = meta.get("group_by")
        group_ok = group_by is None or group_by in all_cols
        seen_groups: list[str] = []
        unseen_groups: list[str] = []
        if group_by is not None and group_ok:
            qg = quote_identifier(group_by)
            prefix = (where + " AND ") if where else " WHERE "
            observed = {
                str(r[0])
                for r in conn.execute(
                    f"SELECT DISTINCT s.{qg} FROM samples AS s{prefix}s.{qg} IS NOT NULL",
                    params,
                )
            }
            trained = set(grouped)
            seen_groups = sorted(observed & trained)
            unseen_groups = sorted(observed - trained)

    compatible = bool(matched) and control_ok and group_ok
    return {
        "model": str(model_path),
        "compatible": compatible,
        "matched_features": matched,
        "missing_features": missing,
        "target_samples": target_count,
        "feature_observations": {column: counts[column] for column in matched},
        "features_without_observations": [column for column in matched if not counts[column]],
        "control_for": control_for,
        "control_for_present": control_ok,
        "control_observations": counts.get(control_for),
        "group_by": group_by,
        "group_by_present": group_ok,
        "seen_groups": seen_groups,
        "unseen_groups": unseen_groups,
    }


def inspect_model(model_path: str | pathlib.Path) -> dict:
    """Retourne les paramètres lisibles d'un modèle JSON sauvegardé."""
    meta, features, grouped = load_baseline_model(model_path)
    return {
        "model": str(model_path),
        "baseline": meta,
        "features": [_serialize_feature(f) for f in features],
        "grouped_features": {
            k: [_serialize_feature(f) for f in v] for k, v in grouped.items()
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Détecteur statistique d'anomalies AAD (z-score robuste / MAD)"
    )
    parser.add_argument("--db", default="data/metrics.db", help="base SQLite existante")
    parser.add_argument("--baseline-label", help="label de référence (ex. normal)")
    parser.add_argument("--baseline-boot", help="boot_id de référence")
    parser.add_argument("--baseline-since", type=int, help="début référence (epoch ms inclusif)")
    parser.add_argument("--baseline-until", type=int, help="fin référence (epoch ms exclusif)")
    parser.add_argument("--exclude-label", action="append", default=[],
                        help="retirer un label de la référence et de la calibration normale, option répétable")
    parser.add_argument("--boot", dest="boot_id", help="limiter la cible à un boot_id")
    parser.add_argument("--latest-boot", action="store_true", help="limiter la cible au boot le plus récent")
    parser.add_argument("--since", type=int, help="début cible (epoch ms inclusif)")
    parser.add_argument("--until", type=int, help="fin cible (epoch ms exclusif)")
    parser.add_argument("--last-minutes", type=float, help="limiter la cible aux N dernières minutes")
    parser.add_argument("--target-label", help="limiter la cible à un label")
    parser.add_argument("--eval-label", help="évaluer précision/rappel/F1 face à un label terrain")
    parser.add_argument("--negative-label", help="limiter l'évaluation aux mesures portant un des deux labels")
    parser.add_argument("--columns", nargs="+", help="sous-ensemble de métriques numériques")
    parser.add_argument("--exclude-columns", nargs="+", help="métriques numériques à exclure du scoring")
    parser.add_argument("--control-for", help="métrique de charge/contexte utilisée pour le scoring par résidus")
    parser.add_argument("--group-by", help="colonne de régime discret (ex. is_gaming) pour ajuster un profil par régime")
    parser.add_argument("--score-mode", choices=("max", "rms"), default="max",
                        help="agrégation du score par tick : max |z| (défaut) ou rms multivarié")
    parser.add_argument("--direction", choices=("both", "high", "low"), default="both",
                        help="direction des dérives scorées : both (défaut), high (z>0) ou low (z<0)")
    parser.add_argument("--smooth", type=int, default=1,
                        help="lissage par moyenne mobile sur N ticks du score (défaut : 1)")
    parser.add_argument("--max-gap-ms", type=int,
                        help="couper les épisodes et le lissage après une interruption plus longue (ms)")
    parser.add_argument("--threshold", type=float, default=4.0,
                        help="seuil de z-score absolu (défaut : 4.0)")
    parser.add_argument("--min-samples", type=int, default=3,
                        help="longueur minimale d'un épisode anormal (défaut : 3)")
    parser.add_argument("--event-margin-ms", type=int, default=5000,
                        help="marge (ms) pour associer les événements autour d'un épisode (défaut : 5000)")
    parser.add_argument("--save-model", type=pathlib.Path, help="sauvegarder le modèle ajusté en JSON")
    parser.add_argument("--load-model", type=pathlib.Path, help="charger un modèle JSON existant")
    parser.add_argument("--export-scores", type=pathlib.Path,
                        help="exporter les scores d'anomalie par échantillon en CSV")
    parser.add_argument("--include-residuals", action="store_true", help="ajouter les z-scores signés par capteur au CSV")
    parser.add_argument("--export-curve", type=pathlib.Path,
                        help="exporter la courbe ROC/PR par seuil en CSV (avec --tune-threshold)")
    parser.add_argument("--export-labels", type=pathlib.Path,
                        help="exporter les épisodes détectés en JSON compatible `label import`")
    parser.add_argument("--label-name", default="candidate_anomaly",
                        help="nom de label pour --export-labels (défaut : candidate_anomaly)")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--tune-threshold", action="store_true",
                        help="calibrer le seuil optimal (F1) sur --eval-label")
    calibration.add_argument("--calibrate-quantile", type=float,
                             help="calibrer le seuil par quantile sur une fenêtre normale distincte")
    calibration.add_argument("--benchmark", action="store_true",
                        help="comparer plusieurs stratégies (raw/control-for/group-by × max/rms) sur --eval-label")
    calibration.add_argument("--check-model", action="store_true",
                        help="vérifier la compatibilité de --load-model avec la base cible")
    calibration.add_argument("--inspect-model", action="store_true",
                        help="afficher les paramètres appris de --load-model sans ouvrir de base")
    parser.add_argument("--thresholds", nargs="+", type=float,
                        help="grille de seuils personnalisée pour --tune-threshold")
    parser.add_argument("--max-fpr", type=float, help="plafond du taux de faux positifs lors de la calibration par F1")
    parser.add_argument("--output", default="-",
                        help="nouveau fichier de sortie, ou - pour stdout (défaut)")
    parser.add_argument("--json", action="store_true", help="sortie JSON pour les scripts")
    args = parser.parse_args(argv)

    has_baseline_opts = any(v is not None for v in (
        args.baseline_label, args.baseline_boot, args.baseline_since, args.baseline_until
    ))
    if args.load_model is not None and has_baseline_opts:
        parser.error("--load-model ne se combine pas avec les options --baseline-*")
    if args.load_model is None and not has_baseline_opts:
        parser.error("spécifiez une référence (--baseline-label, --baseline-boot, --baseline-since/--baseline-until ou --load-model)")
    if (args.check_model or args.inspect_model) and args.load_model is None:
        parser.error("--check-model et --inspect-model nécessitent --load-model")
    if (args.tune_threshold or args.benchmark) and not args.eval_label:
        parser.error("--tune-threshold et --benchmark nécessitent --eval-label")
    if args.negative_label is not None and not args.eval_label:
        parser.error("--negative-label nécessite --eval-label")
    if args.benchmark and args.load_model is not None:
        parser.error("--benchmark nécessite une référence --baseline-* (pas --load-model)")
    if args.export_curve is not None and not args.tune_threshold:
        parser.error("--export-curve nécessite --tune-threshold")
    if args.include_residuals and args.export_scores is None:
        parser.error("--include-residuals nécessite --export-scores")
    if args.thresholds is not None and not (args.tune_threshold or args.benchmark):
        parser.error("--thresholds nécessite --tune-threshold ou --benchmark")
    if args.max_fpr is not None and not (args.tune_threshold or args.benchmark):
        parser.error("--max-fpr nécessite --tune-threshold ou --benchmark")
    score_only_options = args.save_model, args.export_scores, args.export_labels
    alternate_mode = any((
        args.tune_threshold, args.benchmark, args.calibrate_quantile is not None,
        args.check_model, args.inspect_model,
    ))
    if alternate_mode and any(option is not None for option in score_only_options):
        parser.error("--save-model, --export-scores et --export-labels s'appliquent au mode détection")

    try:
        if args.output != "-":
            _validate_output_paths(args.output, args.save_model, args.export_scores, args.export_labels, args.export_curve)
        since, until = resolve_last_minutes(args.last_minutes, args.since, args.until)
        boot_id = (
            None
            if args.inspect_model
            else resolve_boot_id(args.db, boot_id=args.boot_id, latest_boot=args.latest_boot)
        )
        if args.inspect_model:
            result = inspect_model(args.load_model)
        elif args.check_model:
            result = check_model_compatibility(
                args.db, args.load_model, boot_id=boot_id, since=since, until=until,
            )
        elif args.benchmark:
            result = benchmark_configs(
                args.db,
                eval_label=args.eval_label,
                negative_label=args.negative_label,
                max_false_positive_rate=args.max_fpr,
                baseline_label=args.baseline_label,
                baseline_boot=args.baseline_boot,
                baseline_since=args.baseline_since,
                baseline_until=args.baseline_until,
                exclude_labels=args.exclude_label,
                boot_id=boot_id,
                since=since,
                until=until,
                target_label=args.target_label,
                columns=args.columns,
                exclude_columns=args.exclude_columns,
                control_for=args.control_for,
                group_by=args.group_by,
                direction=args.direction,
                smooth=args.smooth,
                max_gap_ms=args.max_gap_ms,
                thresholds=args.thresholds,
                min_samples=args.min_samples,
            )
        elif args.tune_threshold or args.calibrate_quantile is not None:
            result = tune_threshold(
                args.db,
                eval_label=args.eval_label,
                negative_label=args.negative_label,
                calibration_quantile=args.calibrate_quantile,
                max_false_positive_rate=args.max_fpr,
                baseline_label=args.baseline_label,
                baseline_boot=args.baseline_boot,
                baseline_since=args.baseline_since,
                baseline_until=args.baseline_until,
                exclude_labels=args.exclude_label,
                boot_id=boot_id,
                since=since,
                until=until,
                target_label=args.target_label,
                columns=args.columns,
                exclude_columns=args.exclude_columns,
                control_for=args.control_for,
                group_by=args.group_by,
                score_mode=args.score_mode,
                direction=args.direction,
                smooth=args.smooth,
                max_gap_ms=args.max_gap_ms,
                thresholds=args.thresholds,
                min_samples=args.min_samples,
                load_model=args.load_model,
                export_curve=args.export_curve,
            )
        else:
            result = detect_anomalies(
                args.db,
                baseline_label=args.baseline_label,
                baseline_boot=args.baseline_boot,
                baseline_since=args.baseline_since,
                baseline_until=args.baseline_until,
                exclude_labels=args.exclude_label,
                boot_id=boot_id,
                since=since,
                until=until,
                target_label=args.target_label,
                eval_label=args.eval_label,
                negative_label=args.negative_label,
                columns=args.columns,
                exclude_columns=args.exclude_columns,
                control_for=args.control_for,
                group_by=args.group_by,
                score_mode=args.score_mode,
                direction=args.direction,
                smooth=args.smooth,
                max_gap_ms=args.max_gap_ms,
                threshold=args.threshold,
                min_samples=args.min_samples,
                event_margin_ms=args.event_margin_ms,
                load_model=args.load_model,
                save_model=args.save_model,
                export_scores=args.export_scores,
                include_residuals=args.include_residuals,
                export_labels=args.export_labels,
                label_name=args.label_name,
            )
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))

    def emit_output(stream) -> None:
        if args.json:
            stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
            return

        if args.inspect_model:
            base = result["baseline"]
            print(f"Modèle {result['model']} ({len(result['features'])} métriques) :", file=stream)
            if base.get("control_for"):
                print(f"  control_for : {base['control_for']}", file=stream)
            if base.get("group_by"):
                print(f"  group_by    : {base['group_by']} ({len(result['grouped_features'])} régime(s))", file=stream)
            for f in result["features"]:
                reg = f", slope={f['slope']:.3f}, intercept={f['intercept']:.2f}" if f["intercept"] is not None else ""
                print(
                    f"  {f['column']} : center={f['center']:.2f}, scale={f['scale']:.2f} "
                    f"[{f['method']}, n={f['present']}{reg}]",
                    file=stream,
                )
            return

        if args.check_model:
            verdict = "COMPATIBLE" if result["compatible"] else "INCOMPATIBLE"
            print(
                f"Modèle {result['model']} : {verdict} "
                f"({len(result['matched_features'])} présentes, {len(result['missing_features'])} manquantes)",
                file=stream,
            )
            if result["unseen_groups"]:
                print(f"  régimes non vus à l'apprentissage : {', '.join(result['unseen_groups'])}", file=stream)
            if result["features_without_observations"]:
                empty = ", ".join(result["features_without_observations"])
                print(f"  métriques sans mesure utilisable sur la cible : {empty}", file=stream)
            return

        if args.benchmark:
            fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
            print(f"Benchmark ({result['eval_label']}, {len(result['runs'])} configurations) :", file=stream)
            for row in result["runs"]:
                cutoff = row["best_threshold"]
                threshold_text = f"z>={cutoff}" if cutoff is not None else "aucun seuil admissible"
                print(
                    f"  {row['name']:34} pr_auc={fmt(row['pr_auc'])} roc_auc={fmt(row['roc_auc'])} "
                    f"best_f1={fmt(row['best_f1'])} ({threshold_text})",
                    file=stream,
                )
            return

        if args.calibrate_quantile is not None:
            print(
                f"Calibration au quantile {result['quantile']:g} "
                f"({result['scored_samples']}/{result['samples']} mesures scorées) — seuil : {result['threshold']!r}",
                file=stream,
            )
            return

        if args.tune_threshold:
            fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
            best = result["best"]
            headline = f"Calibration ({result['eval_label']}, {result['samples']} mesures)"
            if best is None:
                print(f"{headline} — aucun seuil admissible au plafond de faux positifs", file=stream)
            else:
                print(
                    f"{headline} — meilleur seuil : z >= {best['threshold']} (f1={fmt(best['f1'])}, "
                    f"precision={fmt(best['precision'])}, recall={fmt(best['recall'])})",
                    file=stream,
                )
            for row in result["grid"]:
                print(
                    f"  z >= {row['threshold']:4.1f} : episodes={row['episodes']}, "
                    f"precision={fmt(row['precision'])}, recall={fmt(row['recall'])}, f1={fmt(row['f1'])}",
                    file=stream,
                )
            return

        base = result["baseline"]
        tgt = result["target"]
        pct = "indéfinie" if tgt["anomalous_pct"] is None else f"{tgt['anomalous_pct']:.1f} %"
        print(f"Référence : {base['samples']} mesures, {base['features_used']} métrique(s) active(s)", file=stream)
        print(f"Cible     : {tgt['samples']} mesures, {tgt['anomalous_samples']} anormale(s) ({pct})", file=stream)
        if tgt["unscored_samples"]:
            print(f"            {tgt['unscored_samples']} mesure(s) sans score", file=stream)
        print(f"Épisodes  : {len(result['episodes'])} (seuil z >= {result['threshold']}, min {result['min_samples']} mesures)", file=stream)
        for idx, ep in enumerate(result["episodes"], 1):
            contribs = ", ".join(
                f"{c['column']} (z={c['peak_z']:+.1f}, val={c['observed_at_peak']:.2f} vs {c['baseline_center']:.2f})"
                for c in ep["top_contributors"]
            )
            print(
                f"  #{idx} boot={ep['boot_id']} [{ep['ts_start']}..{ep['ts_end']}] "
                f"n={ep['sample_count']} pic={ep['peak_score']:.1f} — {contribs}",
                file=stream,
            )
            if ep["events"]:
                kinds = ", ".join(sorted({f"{e['source']}/{e['kind']}" for e in ep["events"]}))
                print(f"       événements proches ({len(ep['events'])}) : {kinds}", file=stream)
        if "evaluation" in result:
            ev = result["evaluation"]
            fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
            print(
                f"Évaluation ({ev['label']}) : precision={fmt(ev['precision'])}, "
                f"recall={fmt(ev['recall'])}, f1={fmt(ev['f1'])} "
                f"(tp={ev['tp']} fp={ev['fp']} fn={ev['fn']} tn={ev['tn']})",
                file=stream,
            )

    try:
        with _output(args.output) as stream:
            emit_output(stream)
            stream.flush()
    except OSError as exc:
        parser.error(f"écriture impossible: {exc}")


if __name__ == "__main__":
    main()
