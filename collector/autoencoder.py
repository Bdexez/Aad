"""Entraînement et calibration chronologiques d'un autoencodeur sur SQLite."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
import json
import math
import pathlib
import random
import sqlite3

from .analysis_core import _numeric_metrics
from .database import read_snapshot, validate_time_range
from .detector import _scoped_where, _select_columns
from .export import _output
from .neural import Autoencoder, _numpy, fit_autoencoder
from .storage import quote_identifier


@dataclass(frozen=True)
class NeuralDetector:
    columns: tuple[str, ...]
    network: Autoencoder
    threshold: float
    calibration_until: int


def _is_complete(values: Sequence[object]) -> bool:
    return all(isinstance(value, (int, float)) and math.isfinite(value) for value in values)


def _normal_sample(
    conn: sqlite3.Connection,
    projection: str,
    order_column: str,
    *,
    label: str,
    boot_id: str | None,
    since: int | None,
    until: int,
    limit: int,
    rng: random.Random,
) -> tuple[list[tuple], dict[str, int]]:
    where, params = _scoped_where(boot_id=boot_id, since=since, until=until, label=label)
    cursor = conn.execute(
        f"SELECT {projection} FROM samples AS s{where} ORDER BY s.ts, s.{quote_identifier(order_column)}",
        params,
    )
    selected: list[tuple] = []
    complete = incomplete = 0
    for row in cursor:
        if not _is_complete(row):
            incomplete += 1
            continue
        complete += 1
        if len(selected) < limit:
            selected.append(row)
        else:
            # Échantillonnage réservoir uniforme et reproductible avec une mémoire bornée.
            position = rng.randrange(complete)
            if position < limit:
                selected[position] = row
    return selected, {"complete": complete, "incomplete": incomplete, "used": len(selected)}


def _root_mean_square(residuals):
    np = _numpy()
    with np.errstate(over="raise", invalid="raise"):
        return np.sqrt(np.mean(np.square(residuals), axis=1))


def train_detector(
    db: str | pathlib.Path,
    *,
    columns: Sequence[str],
    normal_label: str,
    train_until: int,
    calibration_until: int,
    train_since: int | None = None,
    boot_id: str | None = None,
    hidden_size: int | None = None,
    epochs: int = 80,
    quantile: float = 0.99,
    sample_limit: int = 10_000,
    seed: int = 0,
) -> tuple[NeuralDetector, dict]:
    """Apprend sur des mesures normales et calibre le seuil sur une fenêtre ultérieure."""
    validate_time_range(train_since, train_until)
    validate_time_range(train_until, calibration_until)
    normal_label = normal_label.strip()
    if not normal_label or not 0 < quantile < 1 or sample_limit < 2 or epochs < 1 or seed < 0:
        raise ValueError("label, quantile, limite de mesures, nombre d'époques ou graine invalide")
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
        training, training_stats = _normal_sample(
            conn, projection, order_column, label=normal_label, boot_id=boot_id,
            since=train_since, until=train_until, limit=sample_limit, rng=rng,
        )
        calibration, calibration_stats = _normal_sample(
            conn, projection, order_column, label=normal_label, boot_id=boot_id,
            since=train_until, until=calibration_until, limit=sample_limit, rng=rng,
        )
    if len(training) < 2 or not calibration:
        raise ValueError("au moins deux mesures d'entraînement et une mesure de calibration complètes sont requises")

    network = fit_autoencoder(training, hidden_size=hidden_size, epochs=epochs, seed=seed)
    calibration_scores = np.sort(_root_mean_square(network.residuals(calibration)))
    threshold = float(calibration_scores[math.ceil(quantile * len(calibration_scores)) - 1])
    return NeuralDetector(tuple(selected), network, threshold, calibration_until), {
        "label": normal_label,
        "boot_id": boot_id,
        "train_since": train_since,
        "train_until": train_until,
        "calibration_until": calibration_until,
        "training": training_stats,
        "calibration": calibration_stats,
        "quantile": quantile,
        "epochs": epochs,
        "seed": seed,
    }


def save_model(path: str | pathlib.Path, detector: NeuralDetector, training: dict) -> None:
    payload = {
        "kind": "aad-autoencoder",
        "version": 1,
        "columns": detector.columns,
        "threshold": detector.threshold,
        "calibration_until": detector.calibration_until,
        "training": training,
        "parameters": {f.name: getattr(detector.network, f.name).tolist() for f in fields(Autoencoder)},
    }
    with _output(str(pathlib.Path(path))) as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def load_model(path: str | pathlib.Path) -> NeuralDetector:
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("kind") != "aad-autoencoder" or data.get("version") != 1:
        raise ValueError("modèle d'autoencodeur invalide ou version non supportée")
    columns = data.get("columns")
    threshold = data.get("threshold")
    calibration_until = data.get("calibration_until")
    params = data.get("parameters")
    if (
        not isinstance(columns, list) or len(columns) < 2
        or not all(isinstance(c, str) and c for c in columns) or len(set(columns)) != len(columns)
        or type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold < 0
        or type(calibration_until) is not int or not isinstance(params, dict)
    ):
        raise ValueError("métadonnées invalides dans le modèle d'autoencodeur")

    np = _numpy()
    try:
        arrays = {f.name: np.asarray(params[f.name], dtype=float) for f in fields(Autoencoder)}
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("paramètres invalides dans le modèle d'autoencodeur") from exc
    width = len(columns)
    hidden = arrays["hidden_bias"].size
    shapes = {
        "center": (width,), "scale": (width,), "encoder": (width, hidden),
        "hidden_bias": (hidden,), "decoder": (hidden, width), "output_bias": (width,),
    }
    if (
        not 1 <= hidden < width
        or any(array.shape != shapes[name] or not np.isfinite(array).all() for name, array in arrays.items())
        or (arrays["scale"] <= 0).any()
    ):
        raise ValueError("paramètres invalides dans le modèle d'autoencodeur")
    return NeuralDetector(tuple(columns), Autoencoder(**arrays), float(threshold), calibration_until)
