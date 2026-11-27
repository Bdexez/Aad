"""Analyse exploratoire du dataset AAD, en lecture seule sans migration.

Fournit trois diagnostics essentiels avant d'entraîner un modèle d'anomalies :
- cadence d'échantillonnage par boot (médiane, p95, trous, retours d'horloge) ;
- statistiques descriptives par métrique numérique (calculées dans SQLite) ;
- équilibre des classes labellisées et comparaison entre deux expériences.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from collections.abc import Sequence
import json
import math
import pathlib
import re
import sqlite3

from .analysis_core import (
    _MAD_SCALE,
    _META_COLUMNS,
    _OnlineCovariance,
    _STATS_BATCH_SIZE,
    _compute_numeric_stats,
    _finite_condition,
    _finite_sql,
    _fmt,
    _is_finite_number,
    _numeric_metrics,
    _pearson_from_sums,
    _percentage,
    _quantile,
    _spearman_lists,
)
from .database import (
    _SQLITE_INT_MAX, _SQLITE_INT_MIN, SnapshotSource, exclusive_timestamp_end, has_event_boot_id, has_label_boot_id,
    label_applies_sql, label_record, read_snapshot, resolve_boot_id, resolve_last_minutes, sample_filter_sql,
    starts_sample_segment, validate_epoch_ms, validate_time_range,
)
from .storage import column_affinity, quote_identifier


def _mean_shift(
    before: float | None, after: float | None, std: float | None,
) -> tuple[float | None, float | None]:
    if before is None or after is None:
        return None, None
    delta = after - before
    finite_delta = math.isfinite(delta)
    if std is None or std <= 0.0:
        return delta if finite_delta else None, None
    standardized = delta / std if finite_delta else after / std - before / std
    return delta if finite_delta else None, standardized if math.isfinite(standardized) else None


def _interval_quantile(histogram: Sequence[tuple[int, int]], count: int, q: float) -> float | None:
    if not count:
        return None
    position = (count - 1) * q
    lower_rank, upper_rank = math.floor(position), math.ceil(position)
    lower_value = None
    seen = 0
    for interval, frequency in histogram:
        seen += frequency
        if lower_value is None and seen > lower_rank:
            lower_value = interval
        if seen > upper_rank:
            return lower_value + (interval - lower_value) * (position - lower_rank)
    raise ValueError("histogramme de cadence incompatible avec le nombre d'intervalles")


def _compute_cadence(
    conn: sqlite3.Connection,
    order_col: str,
    where: str,
    params: Sequence[str | int],
    gap_factor: float,
) -> list[dict]:
    cursor = conn.execute(
        f"SELECT s.boot_id, s.ts FROM samples AS s{where}"
        f" ORDER BY s.boot_id, s.{quote_identifier(order_col)}",
        params,
    )
    boots: list[dict] = []
    current_boot: str | None = None
    prev_ts: int | None = None
    samples = 0
    duplicates = 0
    regressions = 0
    positive_dts: Counter[int] = Counter()

    def finish_boot() -> None:
        if current_boot is None:
            return
        histogram = sorted(positive_dts.items())
        interval_count = sum(positive_dts.values())
        median_dt = _interval_quantile(histogram, interval_count, 0.5)
        p95_dt = _interval_quantile(histogram, interval_count, 0.95)
        gaps = 0
        if median_dt is not None and median_dt > 0:
            threshold = gap_factor * median_dt
            gaps = sum(count for dt, count in histogram if dt > threshold)
        boots.append({
            "boot_id": current_boot,
            "samples": samples,
            "intervals": max(0, samples - 1),
            "min_dt_ms": histogram[0][0] if histogram else None,
            "median_dt_ms": median_dt,
            "p95_dt_ms": p95_dt,
            "max_dt_ms": histogram[-1][0] if histogram else None,
            "mean_dt_ms": sum(dt * n for dt, n in histogram) / interval_count if interval_count else None,
            "duplicate_timestamps": duplicates,
            "clock_regressions": regressions,
            "gaps": gaps,
        })

    for boot, ts in cursor:
        if boot != current_boot:
            finish_boot()
            current_boot = boot
            prev_ts = ts
            samples = 1
            duplicates = 0
            regressions = 0
            positive_dts.clear()
            continue
        samples += 1
        dt = ts - prev_ts
        if dt == 0:
            duplicates += 1
        elif dt < 0:
            regressions += 1
        else:
            positive_dts[dt] += 1
        prev_ts = ts

    finish_boot()
    return boots


def _compute_label_summary(
    conn: sqlite3.Connection,
    sample_where: str,
    sample_params: Sequence[str | int],
    since: int | None,
    until: int | None,
    boot_id: str | None,
) -> list[dict]:
    label_filters: list[str] = []
    time_params: list[int] = []
    event_filters: list[str] = []
    if since is not None:
        label_filters.append("(ts_end IS NULL OR ts_end > ?)")
        event_filters.append("e.ts >= ?")
        time_params.append(since)
    if until is not None:
        label_filters.append("ts_start < ?")
        event_filters.append("e.ts < ?")
        time_params.append(until)
    label_where = (
        " WHERE (ts_end IS NULL OR ts_start < ts_end) AND " + " AND ".join(label_filters)
        if label_filters
        else ""
    )
    scoped_labels = has_label_boot_id(conn)
    scoped_events = has_event_boot_id(conn)
    labels_params: list[int | str] = list(time_params)
    if boot_id is not None and scoped_labels:
        label_where += (" AND " if label_where else " WHERE ") + "(boot_id = ? OR boot_id IS NULL)"
        labels_params.append(boot_id)
    rows = conn.execute(
        "SELECT label, COUNT(*), COALESCE(SUM(ts_end IS NULL), 0),"
        " COALESCE(SUM(CASE WHEN ts_end IS NOT NULL THEN ts_end - ts_start ELSE 0 END), 0)"
        " FROM labels" + label_where + " GROUP BY label ORDER BY label",
        labels_params,
    ).fetchall()

    sample_and = (sample_where + " AND ") if sample_where else " WHERE "
    event_params: list[int | str] = list(time_params)
    if boot_id is not None and scoped_events:
        event_filters.append("(e.boot_id = ? OR e.boot_id IS NULL)")
        event_params.append(boot_id)
    event_where = (" WHERE " + " AND ".join(event_filters) + " AND ") if event_filters else " WHERE "
    sample_match = label_applies_sql(boot_scoped=scoped_labels)
    event_match = label_applies_sql(row_alias="e", boot_scoped=scoped_labels, row_has_boot=scoped_events)

    summary = []
    for name, windows, open_windows, closed_duration_ms in rows:
        sample_count = conn.execute(
            "SELECT COUNT(*) FROM samples AS s" + sample_and
            + f"EXISTS (SELECT 1 FROM labels AS l WHERE l.label = ? AND {sample_match})",
            [*sample_params, name],
        ).fetchone()[0]
        event_count = conn.execute(
            "SELECT COUNT(*) FROM events AS e" + event_where
            + f"EXISTS (SELECT 1 FROM labels AS l WHERE l.label = ? AND {event_match})",
            [*event_params, name],
        ).fetchone()[0]
        summary.append({
            "label": name,
            "windows": windows,
            "open_windows": open_windows,
            "closed_duration_ms": closed_duration_ms,
            "samples": sample_count,
            "events": event_count,
        })
    return summary


def analyze_dataset(
    db: SnapshotSource,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    gap_factor: float = 2.0,
) -> dict:
    """Analyse exploratoire sur un snapshot SQLite cohérent en lecture seule."""
    validate_time_range(since, until)
    if not math.isfinite(gap_factor) or gap_factor <= 1.0:
        raise ValueError("--gap-factor doit être un nombre fini > 1")
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    with read_snapshot(db) as conn:
        metrics, order_col = _numeric_metrics(conn)
        total_samples = conn.execute(
            "SELECT COUNT(*) FROM samples AS s" + where, params
        ).fetchone()[0]
        return {
            "boot_id": boot_id,
            "window": {"since": since, "until": until},
            "gap_factor": gap_factor,
            "samples": total_samples,
            "cadence": _compute_cadence(conn, order_col, where, params, gap_factor),
            "metrics": _compute_numeric_stats(conn, metrics, total_samples, where, params),
            "labels": _compute_label_summary(conn, where, params, since, until, boot_id),
        }


def compare_labels(
    db: str | pathlib.Path,
    baseline_label: str,
    target_label: str,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
) -> dict:
    """Compare la distribution des métriques numériques entre deux labels.

    Mesure le décalage moyen (`delta_mean`) et le décalage normalisé par
    l'écart-type de la référence (`z_shift`), sans inférer de vérité terrain.
    """
    baseline_label = baseline_label.strip()
    target_label = target_label.strip()
    if not baseline_label or not target_label:
        raise ValueError("les noms de labels à comparer ne peuvent pas être vides")
    validate_time_range(since, until)
    base_where, base_params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    prefix = (base_where + " AND ") if base_where else " WHERE "

    with read_snapshot(db) as conn:
        label_match = label_applies_sql(boot_scoped=has_label_boot_id(conn))
        label_exists = f"EXISTS (SELECT 1 FROM labels AS l WHERE l.label = ? AND {label_match})"
        single_where = prefix + label_exists
        overlap_where = prefix + label_exists + " AND " + label_exists
        metrics, _ = _numeric_metrics(conn)
        baseline_params = [*base_params, baseline_label]
        target_params = [*base_params, target_label]
        baseline_count = conn.execute(
            "SELECT COUNT(*) FROM samples AS s" + single_where, baseline_params
        ).fetchone()[0]
        target_count = conn.execute(
            "SELECT COUNT(*) FROM samples AS s" + single_where, target_params
        ).fetchone()[0]
        overlap_count = conn.execute(
            "SELECT COUNT(*) FROM samples AS s" + overlap_where,
            [*base_params, baseline_label, target_label],
        ).fetchone()[0]

        base_stats = _compute_numeric_stats(conn, metrics, baseline_count, single_where, baseline_params)
        target_stats = _compute_numeric_stats(conn, metrics, target_count, single_where, target_params)

    comparisons = []
    for base, target in zip(base_stats, target_stats):
        b_mean, b_std = base["mean"], base["std"]
        t_mean, t_std = target["mean"], target["std"]
        delta, z_shift = _mean_shift(b_mean, t_mean, b_std)
        comparisons.append({
            "column": base["column"],
            "baseline_present": base["present"],
            "baseline_mean": b_mean,
            "baseline_std": b_std,
            "target_present": target["present"],
            "target_mean": t_mean,
            "target_std": t_std,
            "delta_mean": delta,
            "z_shift": z_shift,
        })
    comparisons.sort(
        key=lambda item: (item["z_shift"] is None, -(abs(item["z_shift"]) if item["z_shift"] is not None else 0.0), item["column"])
    )
    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "baseline": {"label": baseline_label, "samples": baseline_count},
        "target": {"label": target_label, "samples": target_count},
        "overlap_samples": overlap_count,
        "metrics": comparisons,
    }


def _pearson_batch(
    conn: sqlite3.Connection,
    target: str,
    columns: Sequence[str],
    where: str,
    params: Sequence[str | int],
    min_pairs: int,
) -> list[dict]:
    pairs = []
    p1_exprs = []
    target_finite = _finite_condition(target)
    for column in columns:
        quoted = quote_identifier(column)
        condition = f"{target_finite} AND {_finite_condition(quoted)}"
        pairs.append((column, quoted, condition))
        p1_exprs.append(
            f"COUNT(CASE WHEN {condition} THEN 1 END),"
            f" AVG(CASE WHEN {condition} THEN {target} END),"
            f" AVG(CASE WHEN {condition} THEN {quoted} END)"
        )
    source = " FROM samples AS s" + where
    p1_row = conn.execute("SELECT " + ", ".join(p1_exprs) + source, params).fetchone()

    p2_exprs = []
    p2_params: list[float] = []
    p2_columns: list[str] = []
    counts: dict[str, int] = {}
    for index, (column, quoted, condition) in enumerate(pairs):
        count, mean_x, mean_y = p1_row[index * 3 : (index + 1) * 3]
        counts[column] = count
        if count >= min_pairs and _is_finite_number(mean_x) and _is_finite_number(mean_y):
            dx, dy = f"({target} - ?)", f"({quoted} - ?)"
            p2_exprs.append(
                f"SUM(CASE WHEN {condition} THEN {dx} * {dy} END),"
                f" SUM(CASE WHEN {condition} THEN {dx} * {dx} END),"
                f" SUM(CASE WHEN {condition} THEN {dy} * {dy} END)"
            )
            p2_params.extend((mean_x, mean_y, mean_x, mean_x, mean_y, mean_y))
            p2_columns.append(column)

    coefficients: dict[str, float | None] = {}
    if p2_columns:
        p2_row = conn.execute(
            "SELECT " + ", ".join(p2_exprs) + source,
            [*p2_params, *params],
        ).fetchone()
        for index, column in enumerate(p2_columns):
            coefficients[column] = _pearson_from_sums(*p2_row[index * 3 : (index + 1) * 3])

    result = []
    for column in columns:
        r = coefficients.get(column)
        result.append({"column": column, "pairs": counts[column], "r": r, "r_squared": None if r is None else r * r})
    return result


def correlate_metric(
    db: str | pathlib.Path,
    target_column: str,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    min_pairs: int = 3,
    method: str = "pearson",
) -> dict:
    """Corrélation de Pearson ou Spearman entre une métrique cible et les autres sondes.

    En mode Pearson (défaut), le calcul s'effectue en deux passes SQLite sur
    l'intersection non-NULL de chaque paire (O(1) mémoire Python). En mode
    Spearman, la corrélation de rang capture les relations monotones non linéaires
    (ex. courbe ventilateur vs température), sans imputation des valeurs manquantes.
    """
    if min_pairs < 2:
        raise ValueError("--min-pairs doit être >= 2")
    if method not in {"pearson", "spearman"}:
        raise ValueError("--method doit valoir 'pearson' ou 'spearman'")
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    prefix = (where + " AND ") if where else " WHERE "
    with read_snapshot(db) as conn:
        metrics, _ = _numeric_metrics(conn)
        numeric_names = [name for name, _ in metrics]
        if target_column not in numeric_names:
            raise ValueError(f"métrique numérique introuvable: {target_column!r}")
        others = [name for name in numeric_names if name != target_column]
        qt = quote_identifier(target_column)
        correlations: list[dict] = []
        if others and method == "spearman":
            for col in others:
                qc = quote_identifier(col)
                rows = conn.execute(
                    f"SELECT {qt}, {qc} FROM samples AS s{prefix}{_finite_condition(qt)} AND {_finite_condition(qc)}",
                    params,
                ).fetchall()
                pairs = len(rows)
                r = _spearman_lists([float(a) for a, _ in rows], [float(b) for _, b in rows]) if pairs >= min_pairs else None
                correlations.append({
                    "column": col,
                    "pairs": pairs,
                    "r": r,
                    "r_squared": None if r is None else r * r,
                })
        else:
            for start in range(0, len(others), _STATS_BATCH_SIZE):
                batch = others[start:start + _STATS_BATCH_SIZE]
                correlations.extend(_pearson_batch(conn, qt, batch, where, params, min_pairs))
        correlations.sort(
            key=lambda item: (
                item["r"] is None,
                -(abs(item["r"]) if item["r"] is not None else 0.0),
                item["column"],
            )
        )
    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "target": target_column,
        "method": method,
        "min_pairs": min_pairs,
        "correlations": correlations,
    }


def detect_outliers(
    db: str | pathlib.Path,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    z_threshold: float = 3.5,
    columns: Sequence[str] | None = None,
) -> dict:
    """Détecte les valeurs atypiques par médiane/MAD (z-score modifié) et IQR.

    Ne modifie ni les mesures ni les labels : signale simplement les sondes qui
    présentent des pics extrêmes ou des artefacts capteurs avant modélisation.
    """
    if not math.isfinite(z_threshold) or z_threshold <= 0:
        raise ValueError("--z-threshold doit être un nombre fini > 0")
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    prefix = (where + " AND ") if where else " WHERE "
    with read_snapshot(db) as conn:
        metrics, _ = _numeric_metrics(conn)
        numeric_names = [name for name, _ in metrics]
        if columns is not None:
            selected = list(columns)
            if not selected:
                raise ValueError("aucune colonne spécifiée pour --outliers")
            unknown = set(selected) - set(numeric_names)
            if unknown:
                raise ValueError(f"métriques numériques introuvables: {', '.join(sorted(unknown))}")
        else:
            selected = numeric_names

        results: list[dict] = []
        for col in selected:
            qc = quote_identifier(col)
            values = [
                row[0]
                for row in conn.execute(
                    f"SELECT {qc} FROM samples AS s{prefix}{_finite_condition(qc)} ORDER BY {qc}",
                    params,
                )
            ]
            present = len(values)
            if not present:
                results.append({
                    "column": col, "present": 0, "p25": None, "median": None, "p75": None,
                    "iqr": None, "mad": None, "outlier_count": 0, "outlier_pct": None,
                    "min_outlier": None, "max_outlier": None,
                })
                continue
            p25 = _quantile(values, 0.25)
            median = _quantile(values, 0.50)
            p75 = _quantile(values, 0.75)
            iqr = p75 - p25
            scale = 1.0
            if not math.isfinite(max(median - values[0], values[-1] - median)):
                scale = float(max(abs(values[0]), abs(values[-1])))
            center = median / scale
            abs_devs = sorted(abs(v / scale - center) for v in values)
            scaled_mad = _quantile(abs_devs, 0.50)
            mad = scaled_mad * scale
            if scaled_mad > 0.0:
                outliers = [v for v in values if _MAD_SCALE * abs(v / scale - center) / scaled_mad > z_threshold]
            else:
                outliers = []
            results.append({
                "column": col,
                "present": present,
                "p25": p25,
                "median": median,
                "p75": p75,
                "iqr": iqr if math.isfinite(iqr) else None,
                "mad": mad if math.isfinite(mad) else None,
                "outlier_count": len(outliers),
                "outlier_pct": _percentage(len(outliers), present),
                "min_outlier": outliers[0] if outliers else None,
                "max_outlier": outliers[-1] if outliers else None,
            })
        results.sort(key=lambda item: (-item["outlier_count"], item["column"]))
    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "z_threshold": z_threshold,
        "metrics": results,
    }


def audit_labels(
    db: SnapshotSource,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
) -> dict:
    """Vérifie la qualité des fenêtres d'annotations avant entraînement.

    Signale les fenêtres vides, ouvertes, sans aucune mesure associée, et les
    chevauchements (en distinguant les chevauchements entre labels distincts).
    """
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    prefix = (where + " AND ") if where else " WHERE "
    label_filters = []
    label_params: list[int | str] = []
    if since is not None:
        # Une fenêtre vide appartient au périmètre si son début y est inclus.
        label_filters.append("(ts_end IS NULL OR ts_end > ? OR (ts_end <= ts_start AND ts_start >= ?))")
        label_params.extend((since, since))
    if until is not None:
        label_filters.append("ts_start < ?")
        label_params.append(until)
    with read_snapshot(db) as conn:
        _numeric_metrics(conn)  # valide la présence de samples
        scoped_labels = has_label_boot_id(conn)
        if boot_id is not None and scoped_labels:
            label_filters.append("(boot_id = ? OR boot_id IS NULL)")
            label_params.append(boot_id)
        label_where = " WHERE " + " AND ".join(label_filters) if label_filters else ""
        label_boot = "boot_id" if scoped_labels else "NULL"
        rows = conn.execute(
            f"SELECT id, ts_start, ts_end, label, notes, {label_boot} FROM labels" + label_where + " ORDER BY ts_start, id",
            label_params,
        ).fetchall()
        windows = [label_record(row) for row in rows]
        empty_windows = [w for w in windows if w["ts_end"] is not None and w["ts_end"] <= w["ts_start"]]
        open_windows = [w for w in windows if w["ts_end"] is None]
        non_empty = [w for w in windows if w["ts_end"] is None or w["ts_end"] > w["ts_start"]]

        sampleless_windows = []
        multi_boot_windows = []
        scope_boots = [boot_id] if boot_id is not None else []
        if non_empty and boot_id is None:
            scope_boots = [row[0] for row in conn.execute(
                f"SELECT DISTINCT s.boot_id FROM samples AS s{where} ORDER BY s.boot_id", params,
            )]
        for w in non_empty:
            start = w["ts_start"] if since is None else max(w["ts_start"], since)
            end = w["ts_end"]
            if until is not None:
                end = until if end is None else min(end, until)
            matching_boots = []
            for candidate in scope_boots:
                if w.get("boot_id") not in (None, candidate):
                    continue
                window_where, window_params = sample_filter_sql(boot_id=candidate, since=start, until=end)
                if conn.execute(
                    f"SELECT 1 FROM samples{window_where} LIMIT 1", window_params,
                ).fetchone() is not None:
                    matching_boots.append(candidate)
            if not matching_boots:
                sampleless_windows.append(w)
            elif len(matching_boots) > 1:
                multi_boot_windows.append({**w, "boot_ids": matching_boots})

        overlaps = []
        for i, a in enumerate(non_empty):
            for j in range(i + 1, len(non_empty)):
                b = non_empty[j]
                if a["ts_end"] is not None and b["ts_start"] >= a["ts_end"]:
                    break  # trié par ts_start : aucun suivant ne peut chevaucher a
                if b["ts_end"] is not None and a["ts_start"] >= b["ts_end"]:
                    continue
                if a.get("boot_id") is not None and b.get("boot_id") not in (None, a["boot_id"]):
                    continue
                ov_start = max(a["ts_start"], b["ts_start"])
                if since is not None:
                    ov_start = max(ov_start, since)
                if a["ts_end"] is None:
                    ov_end = b["ts_end"]
                elif b["ts_end"] is None:
                    ov_end = a["ts_end"]
                else:
                    ov_end = min(a["ts_end"], b["ts_end"])
                if until is not None:
                    ov_end = until if ov_end is None else min(ov_end, until)
                overlaps.append({
                    "id_a": a["id"],
                    "label_a": a["label"],
                    "id_b": b["id"],
                    "label_b": b["label"],
                    "same_label": a["label"] == b["label"],
                    "overlap_start": ov_start,
                    "overlap_end": ov_end,
                })

        cross_label_overlap_samples = conn.execute(
            "SELECT COUNT(*) FROM samples AS s" + prefix
            + f"(SELECT COUNT(DISTINCT l.label) FROM labels AS l WHERE {label_applies_sql(boot_scoped=scoped_labels)}) > 1",
            params,
        ).fetchone()[0]

    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "total_windows": len(windows),
        "empty_windows": empty_windows,
        "open_windows": open_windows,
        "sampleless_windows": sampleless_windows,
        "multi_boot_windows": multi_boot_windows,
        "overlaps": overlaps,
        "cross_label_overlap_samples": cross_label_overlap_samples,
    }


def analyze_drift(
    db: str | pathlib.Path,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    slices: int = 2,
) -> dict:
    """Mesure la dérive entre la première et la dernière tranche temporelle.

    Découpe l'étendue observée [min_ts, max_ts] en `slices` tranches de durée
    égale et compare les statistiques SQLite de la première et de la dernière
    tranche (útil pour repérer un encrassement ou un échauffement progressif).
    """
    if slices < 2:
        raise ValueError("--slices doit être >= 2")
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    with read_snapshot(db) as conn:
        metrics, _ = _numeric_metrics(conn)
        total, min_ts, max_ts = conn.execute(
            "SELECT COUNT(*), MIN(s.ts), MAX(s.ts) FROM samples AS s" + where, params
        ).fetchone()
        if not total or min_ts is None or max_ts is None or max_ts <= min_ts:
            return {
                "boot_id": boot_id,
                "window": {"since": since, "until": until},
                "slices": slices,
                "first_slice": {"since": min_ts, "until": min_ts, "samples": 0},
                "last_slice": {"since": max_ts, "until": max_ts, "samples": 0},
                "metrics": [],
            }
        span = max_ts - min_ts + 1
        width = max(1, span // slices)
        first_until = min_ts + width
        last_since = max_ts + 1 - width
        last_until = exclusive_timestamp_end(max_ts)

        f_where, f_params = sample_filter_sql(boot_id=boot_id, since=min_ts, until=first_until, alias="s")
        l_where, l_params = sample_filter_sql(boot_id=boot_id, since=last_since, until=last_until, alias="s")
        first_count = conn.execute("SELECT COUNT(*) FROM samples AS s" + f_where, f_params).fetchone()[0]
        last_count = conn.execute("SELECT COUNT(*) FROM samples AS s" + l_where, l_params).fetchone()[0]
        first_stats = _compute_numeric_stats(conn, metrics, first_count, f_where, f_params)
        last_stats = _compute_numeric_stats(conn, metrics, last_count, l_where, l_params)

    drifts = []
    for first, last in zip(first_stats, last_stats):
        f_mean, f_std = first["mean"], first["std"]
        l_mean, l_std = last["mean"], last["std"]
        delta, z_drift = _mean_shift(f_mean, l_mean, f_std)
        drifts.append({
            "column": first["column"],
            "first_present": first["present"],
            "first_mean": f_mean,
            "first_std": f_std,
            "last_present": last["present"],
            "last_mean": l_mean,
            "last_std": l_std,
            "delta_mean": delta,
            "z_drift": z_drift,
        })
    drifts.sort(
        key=lambda item: (item["z_drift"] is None, -(abs(item["z_drift"]) if item["z_drift"] is not None else 0.0), item["column"])
    )
    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "slices": slices,
        "first_slice": {"since": min_ts, "until": first_until, "samples": first_count},
        "last_slice": {"since": last_since, "until": last_until, "samples": last_count},
        "metrics": drifts,
    }


def analyze_by_group(
    db: str | pathlib.Path,
    group_column: str,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    columns: Sequence[str] | None = None,
    max_groups: int = 50,
) -> dict:
    """Statistiques descriptives ventilées par valeur discrète d'une colonne de contexte.

    Conserve `NULL` comme groupe explicite (contexte inconnu). Rejette les
    colonnes à trop forte cardinalité (`> max_groups`) pour éviter de grouper
    par erreur sur une métrique continue.
    """
    if max_groups < 1:
        raise ValueError("max_groups doit être >= 1")
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    prefix = (where + " AND ") if where else " WHERE "
    with read_snapshot(db) as conn:
        fields = conn.execute("PRAGMA table_info(samples)").fetchall()
        all_names = [f[1] for f in fields]
        if group_column not in all_names:
            raise ValueError(f"colonne de regroupement introuvable: {group_column!r}")
        numeric_metrics = [
            (f[1], f[2])
            for f in fields
            if f[1] not in _META_COLUMNS and f[1] != group_column and (f[2] or "").upper() != "TEXT"
        ]
        if columns is not None:
            numeric_by_name = dict(numeric_metrics)
            selected = list(columns)
            if not selected:
                raise ValueError("aucune colonne numérique sélectionnée")
            unknown = set(selected) - set(numeric_by_name)
            if unknown:
                raise ValueError(f"métriques numériques introuvables: {', '.join(sorted(unknown))}")
            metrics = [(col, numeric_by_name[col]) for col in selected]
        else:
            metrics = numeric_metrics

        qg = quote_identifier(group_column)
        group_rows = conn.execute(
            f"SELECT s.{qg}, COUNT(*) FROM samples AS s{where} GROUP BY s.{qg}"
            f" ORDER BY s.{qg} IS NULL, s.{qg}",
            params,
        ).fetchall()
        if len(group_rows) > max_groups:
            raise ValueError(
                f"trop de groupes distincts pour {group_column!r} ({len(group_rows)} > {max_groups})"
            )

        groups = []
        for g_val, g_count in group_rows:
            if g_val is None:
                g_where = f"{prefix}s.{qg} IS NULL"
                g_params = list(params)
            else:
                g_where = f"{prefix}s.{qg} = ?"
                g_params = [*params, g_val]
            stats = _compute_numeric_stats(conn, metrics, g_count, g_where, g_params)
            groups.append({
                "value": g_val,
                "samples": g_count,
                "metrics": stats,
            })

    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "group_by": group_column,
        "groups": groups,
    }


_PHYSICAL_BOUND_RULES: tuple[tuple[re.Pattern[str], float | None, float | None, str], ...] = (
    (re.compile(r"^(cpu|cpu\d+)_util$"), 0.0, 1.0, "ratio [0, 1]"),
    (re.compile(r"(_pct$|^gpu_(mem_)?util$|^psi_)"), 0.0, 100.0, "% [0, 100]"),
    (re.compile(r"(_w$|_watts$)"), 0.0, 1000.0, "W [0, 1000]"),
    (re.compile(r"_rpm$"), 0.0, 20000.0, "RPM [0, 20000]"),
    (re.compile(r"(_mhz$|^cpu_freq_avg$|^gpu_clock_)"), 0.0, 10000.0, "MHz [0, 10000]"),
    (re.compile(r"_v$"), 0.0, 20.0, "V [0, 20]"),
    (re.compile(r"(_tctl$|_tccd\d*$|^gpu_temp$|_temp\d*$|^nvme\d*_(composite|sensor)|^amdgpu_(edge|junction|mem)$)"), -20.0, 150.0, "°C [-20, 150]"),
    (re.compile(r"(_mb$|^load1$|^uptime_s$|^n_procs$|^err_|^kmsg_)"), 0.0, None, ">= 0"),
)


def _physical_bounds_for(column: str) -> tuple[float | None, float | None, str] | None:
    for pattern, lo, hi, unit in _PHYSICAL_BOUND_RULES:
        if pattern.search(column):
            return lo, hi, unit
    return None


def check_physical_bounds(
    db: SnapshotSource,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
) -> dict:
    """Vérifie si les métriques numériques connues respectent des bornes physiques plausibles.

    Calculé intégralement dans SQLite ; ne modifie aucune donnée.
    """
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    with read_snapshot(db) as conn:
        metrics, _ = _numeric_metrics(conn)
        checked: list[tuple[str, float | None, float | None, str]] = []
        for col, _ in metrics:
            bounds = _physical_bounds_for(col)
            if bounds is not None:
                checked.append((col, *bounds))
        violations: list[dict] = []
        invalid: list[dict] = []
        if checked:
            exprs = []
            query_params: list[float] = []
            for col, lo, hi, _ in checked:
                qc = quote_identifier(col)
                finite = _finite_sql(qc)
                if lo is not None:
                    exprs.append(f"COUNT(CASE WHEN ({finite}) < ? THEN 1 END)")
                    query_params.append(lo)
                else:
                    exprs.append("0")
                if hi is not None:
                    exprs.append(f"COUNT(CASE WHEN ({finite}) > ? THEN 1 END)")
                    query_params.append(hi)
                else:
                    exprs.append("0")
                exprs.append(f"MIN({finite})")
                exprs.append(f"MAX({finite})")
                exprs.append(f"COUNT({qc}) - COUNT({finite})")
            row = conn.execute(
                "SELECT " + ", ".join(exprs) + " FROM samples AS s" + where,
                [*query_params, *params],
            ).fetchone()
            for idx, (col, lo, hi, unit) in enumerate(checked):
                below, above, minimum, maximum, rejected = row[idx * 5 : (idx + 1) * 5]
                if rejected:
                    invalid.append({"column": col, "count": rejected})
                if below or above:
                    violations.append({
                        "column": col,
                        "unit": unit,
                        "expected_min": lo,
                        "expected_max": hi,
                        "below_min": below,
                        "above_max": above,
                        "observed_min": minimum,
                        "observed_max": maximum,
                    })
            violations.sort(key=lambda item: (-(item["below_min"] + item["above_max"]), item["column"]))
    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "checked_metrics": len(checked),
        "total_violations": sum(v["below_min"] + v["above_max"] for v in violations),
        "total_invalid": sum(item["count"] for item in invalid),
        "invalid_measurements": invalid,
        "violations": violations,
    }


def detect_stuck_runs(
    db: str | pathlib.Path,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    min_run: int = 30,
    columns: Sequence[str] | None = None,
) -> dict:
    """Détecte les séquences consécutives de valeurs identiques (capteur figé).

    Réinitialise le suivi aux changements de boot, retours d'horloge et mesures invalides.
    Utile pour repérer un capteur gelé après une veille ou un blocage de pilote
    alors que la sonde n'est pas constante sur l'ensemble du dataset.
    """
    if min_run < 2:
        raise ValueError("--min-run doit être >= 2")
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    with read_snapshot(db) as conn:
        metrics, order_col = _numeric_metrics(conn)
        numeric_names = [name for name, _ in metrics]
        if columns is not None:
            selected = list(columns)
            if not selected:
                raise ValueError("aucune colonne sélectionnée")
            unknown = set(selected) - set(numeric_names)
            if unknown:
                raise ValueError(f"métriques numériques introuvables: {', '.join(sorted(unknown))}")
        else:
            selected = numeric_names

        findings: list[dict] = []
        if selected:
            proj = ", ".join(f"s.{quote_identifier(c)}" for c in selected)
            cursor = conn.execute(
                f"SELECT s.boot_id, s.ts, {proj} FROM samples AS s{where}"
                f" ORDER BY s.boot_id, s.{quote_identifier(order_col)}",
                params,
            )
            # Par colonne : (cur_val, cur_len, cur_start_ts, cur_end_ts)
            state: list[list] = [[None, 0, None, None] for _ in selected]
            # Par colonne : [run_count, stuck_samples, longest_len, longest_val, longest_boot, longest_start, longest_end]
            agg: list[list] = [[0, 0, 0, None, None, None, None] for _ in selected]
            previous: tuple[str, int] | None = None

            def flush_col(idx: int, boot_name: str | None) -> None:
                val, length, start_ts, end_ts = state[idx]
                if length >= min_run:
                    a = agg[idx]
                    a[0] += 1
                    a[1] += length
                    if length > a[2]:
                        a[2] = length
                        a[3] = val
                        a[4] = boot_name
                        a[5] = start_ts
                        a[6] = end_ts
                state[idx] = [None, 0, None, None]

            for row in cursor:
                boot, ts = row[0], row[1]
                if previous is not None and starts_sample_segment(previous, boot, ts):
                    for i in range(len(selected)):
                        flush_col(i, previous[0])
                previous = boot, ts
                for i, val in enumerate(row[2:]):
                    if not _is_finite_number(val):
                        flush_col(i, boot)
                        continue
                    cur_val, cur_len, cur_start, _ = state[i]
                    if cur_len > 0 and val == cur_val:
                        state[i][1] = cur_len + 1
                        state[i][3] = ts
                    else:
                        flush_col(i, boot)
                        state[i] = [val, 1, ts, ts]
            if previous is not None:
                for i in range(len(selected)):
                    flush_col(i, previous[0])

            for col, a in zip(selected, agg):
                if a[0] > 0:
                    findings.append({
                        "column": col,
                        "run_count": a[0],
                        "stuck_samples": a[1],
                        "longest_run": a[2],
                        "longest_value": a[3],
                        "longest_boot": a[4],
                        "longest_ts_start": a[5],
                        "longest_ts_end": a[6],
                    })
            findings.sort(key=lambda item: (-item["longest_run"], item["column"]))

    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "min_run": min_run,
        "stuck_metrics": findings,
    }


def _welch_changepoints(series: list[tuple[int, float]], boot: str, window: int, threshold: float) -> list[dict]:
    n = len(series)
    if n < 2 * window:
        return []
    origin = series[0][1]
    pref_sum = [0.0] * (n + 1)
    pref_sq = [0.0] * (n + 1)
    for idx, (_, value) in enumerate(series):
        centered = value - origin
        pref_sum[idx + 1] = pref_sum[idx] + centered
        pref_sq[idx + 1] = pref_sq[idx] + centered * centered

    candidates: list[tuple[int, float, float, float]] = []
    for i in range(window, n - window + 1):
        s1 = pref_sum[i] - pref_sum[i - window]
        sq1 = pref_sq[i] - pref_sq[i - window]
        s2 = pref_sum[i + window] - pref_sum[i]
        sq2 = pref_sq[i + window] - pref_sq[i]
        if not all(map(math.isfinite, (s1, sq1, s2, sq2))):
            continue
        m1, m2 = s1 / window, s2 / window
        v1 = max(0.0, (sq1 - window * m1 * m1) / (window - 1))
        v2 = max(0.0, (sq2 - window * m2 * m2) / (window - 1))
        se = math.sqrt((v1 + v2) / window)
        if se > 0.0:
            score = (m2 - m1) / se
        elif m2 != m1:
            score = math.copysign(1e9, m2 - m1)
        else:
            score = 0.0
        if abs(score) >= threshold:
            candidates.append((i, m1, m2, score))

    # Suppression des non-maxima dans un voisinage de +/- window.
    candidates.sort(key=lambda item: -abs(item[3]))
    kept = []
    for cand in candidates:
        if all(abs(cand[0] - prev[0]) >= window for prev in kept):
            kept.append(cand)
    return [
        {
            "boot_id": boot, "ts": series[i][0], "before_mean": origin + m1,
            "after_mean": origin + m2, "delta": m2 - m1, "score": score,
        }
        for i, m1, m2, score in kept
    ]


def detect_changepoints(
    db: str | pathlib.Path,
    column: str,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    window: int = 30,
    threshold: float = 4.0,
) -> dict:
    """Détecte les ruptures de régime par fenêtre glissante bilatérale (score de Welch).

    Compare [i - window : i] et [i : i + window] sur chaque segment continu, puis
    applique une suppression des non-maxima sur une portée de `window` ticks.
    """
    if window < 3:
        raise ValueError("--window doit être >= 3")
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("--cp-threshold doit être un nombre fini > 0")
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    changepoints: list[dict] = []
    with read_snapshot(db) as conn:
        metrics, order_col = _numeric_metrics(conn)
        numeric_names = [name for name, _ in metrics]
        if column not in numeric_names:
            raise ValueError(f"métrique numérique introuvable: {column!r}")
        qc = quote_identifier(column)
        cursor = conn.execute(
            f"SELECT s.boot_id, s.ts, s.{qc} FROM samples AS s{where}"
            f" ORDER BY s.boot_id, s.{quote_identifier(order_col)}",
            params,
        )
        series: list[tuple[int, float]] = []
        previous: tuple[str, int] | None = None
        for boot, ts, value in cursor:
            usable = _is_finite_number(value)
            if series and previous is not None and (not usable or starts_sample_segment(previous, boot, ts)):
                changepoints.extend(_welch_changepoints(series, previous[0], window, threshold))
                series.clear()
            if usable:
                series.append((ts, float(value)))
            previous = boot, ts
        if series and previous is not None:
            changepoints.extend(_welch_changepoints(series, previous[0], window, threshold))

    changepoints.sort(key=lambda item: (-abs(item["score"]), item["ts"]))
    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "column": column,
        "window_size": window,
        "threshold": threshold,
        "changepoints": changepoints,
    }


def detect_collinearity(
    db: str | pathlib.Path,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    r_threshold: float = 0.95,
    min_pairs: int = 3,
    columns: Sequence[str] | None = None,
    method: str = "pearson",
) -> dict:
    """Identifie les paires de sondes numériques redondantes (|r| >= r_threshold).

    Utile avant modélisation pour éviter de sur-pondérer deux capteurs qui
    mesurent essentiellement le même signal physique (ex. Tctl vs Tccd1).
    """
    if not math.isfinite(r_threshold) or not (0.0 < r_threshold <= 1.0):
        raise ValueError("--r-threshold doit être dans ]0, 1]")
    if min_pairs < 2:
        raise ValueError("--min-pairs doit être >= 2")
    if method not in {"pearson", "spearman"}:
        raise ValueError("--method doit valoir 'pearson' ou 'spearman'")
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    prefix = (where + " AND ") if where else " WHERE "
    with read_snapshot(db) as conn:
        metrics, _ = _numeric_metrics(conn)
        numeric_names = [name for name, _ in metrics]
        if columns is not None:
            selected = list(columns)
            if not selected:
                raise ValueError("aucune colonne sélectionnée")
            unknown = set(selected) - set(numeric_names)
            if unknown:
                raise ValueError(f"métriques numériques introuvables: {', '.join(sorted(unknown))}")
        else:
            selected = numeric_names

        pairs_found: list[dict] = []
        for i, col_a in enumerate(selected):
            qa = quote_identifier(col_a)
            for col_b in selected[i + 1 :]:
                qb = quote_identifier(col_b)
                cond = f"{_finite_condition(qa)} AND {_finite_condition(qb)}"
                if method == "spearman":
                    rows = conn.execute(
                        f"SELECT {qa}, {qb} FROM samples AS s{prefix}{cond}",
                        params,
                    ).fetchall()
                    n = len(rows)
                    if n < min_pairs:
                        continue
                    r = _spearman_lists([float(a) for a, _ in rows], [float(b) for _, b in rows])
                    if r is None:
                        continue
                else:
                    n, ma, mb = conn.execute(
                        f"SELECT COUNT(CASE WHEN {cond} THEN 1 END),"
                        f" AVG(CASE WHEN {cond} THEN {qa} END),"
                        f" AVG(CASE WHEN {cond} THEN {qb} END)"
                        f" FROM samples AS s{where}",
                        params,
                    ).fetchone()
                    if n < min_pairs or not (_is_finite_number(ma) and _is_finite_number(mb)):
                        continue
                    sxy, sxx, syy = conn.execute(
                        f"SELECT SUM(CASE WHEN {cond} THEN ({qa} - ?) * ({qb} - ?) END),"
                        f" SUM(CASE WHEN {cond} THEN ({qa} - ?) * ({qa} - ?) END),"
                        f" SUM(CASE WHEN {cond} THEN ({qb} - ?) * ({qb} - ?) END)"
                        f" FROM samples AS s{where}",
                        [ma, mb, ma, ma, mb, mb, *params],
                    ).fetchone()
                    r = _pearson_from_sums(sxy, sxx, syy)
                    if r is None:
                        continue
                if abs(r) >= r_threshold:
                    pairs_found.append({
                        "column_a": col_a,
                        "column_b": col_b,
                        "pairs": n,
                        "r": r,
                        "r_squared": r * r,
                    })
        pairs_found.sort(key=lambda item: (-abs(item["r"]), item["column_a"], item["column_b"]))

    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "method": method,
        "r_threshold": r_threshold,
        "min_pairs": min_pairs,
        "collinear_pairs": pairs_found,
    }


def detect_missing_blocks(
    db: str | pathlib.Path,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    min_run: int = 5,
    columns: Sequence[str] | None = None,
) -> dict:
    """Détecte les coupures contiguës de valeurs manquantes ou invalides par boot.

    Utile pour repérer une sonde disparue à chaud (GPU en runtime PM, pilote
    hwmon déchargé) ou un reader désactivé en cours de collecte.
    """
    if min_run < 1:
        raise ValueError("--min-missing doit être >= 1")
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    with read_snapshot(db) as conn:
        metrics, order_col = _numeric_metrics(conn)
        numeric_names = [name for name, _ in metrics]
        if columns is not None:
            selected = list(columns)
            if not selected:
                raise ValueError("aucune colonne sélectionnée")
            unknown = set(selected) - set(numeric_names)
            if unknown:
                raise ValueError(f"métriques numériques introuvables: {', '.join(sorted(unknown))}")
        else:
            selected = numeric_names

        blocks: list[dict] = []
        if selected:
            proj = ", ".join(f"s.{quote_identifier(c)}" for c in selected)
            cursor = conn.execute(
                f"SELECT s.boot_id, s.ts, {proj} FROM samples AS s{where}"
                f" ORDER BY s.boot_id, s.{quote_identifier(order_col)}",
                params,
            )
            # [cur_len, start_ts, end_ts]
            state: list[list] = [[0, None, None] for _ in selected]
            # [block_count, missing_samples, longest_len, longest_boot, longest_start, longest_end]
            agg: list[list] = [[0, 0, 0, None, None, None] for _ in selected]
            previous: tuple[str, int] | None = None

            def flush_col(idx: int, boot_name: str | None) -> None:
                length, start_ts, end_ts = state[idx]
                if length >= min_run:
                    a = agg[idx]
                    a[0] += 1
                    a[1] += length
                    if length > a[2]:
                        a[2] = length
                        a[3] = boot_name
                        a[4] = start_ts
                        a[5] = end_ts
                state[idx] = [0, None, None]

            for row in cursor:
                boot, ts = row[0], row[1]
                if previous is not None and starts_sample_segment(previous, boot, ts):
                    for i in range(len(selected)):
                        flush_col(i, previous[0])
                previous = boot, ts
                for i, val in enumerate(row[2:]):
                    if not _is_finite_number(val):
                        if state[i][0] == 0:
                            state[i] = [1, ts, ts]
                        else:
                            state[i][0] += 1
                            state[i][2] = ts
                    else:
                        flush_col(i, boot)
            if previous is not None:
                for i in range(len(selected)):
                    flush_col(i, previous[0])

            for col, a in zip(selected, agg):
                if a[0] > 0:
                    blocks.append({
                        "column": col,
                        "block_count": a[0],
                        "missing_samples": a[1],
                        "longest_block": a[2],
                        "longest_boot": a[3],
                        "longest_ts_start": a[4],
                        "longest_ts_end": a[5],
                    })
            blocks.sort(key=lambda item: (-item["longest_block"], item["column"]))

    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "min_run": min_run,
        "missing_blocks": blocks,
    }


def lag_correlate(
    db: str | pathlib.Path,
    target_column: str,
    source_column: str,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    max_lag: int = 10,
    min_pairs: int = 3,
) -> dict:
    """Corrélation croisée décalée entre `source[t - lag]` et `target[t]` par boot.

    Mesure le temps de réponse physique (ex. inertie thermique entre puissance
    `rapl_pkg_watts` et température `k10temp_tctl`) avec un tampon par segment.
    """
    if max_lag < 0:
        raise ValueError("--max-lag doit être >= 0")
    if min_pairs < 2:
        raise ValueError("--min-pairs doit être >= 2")
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    with read_snapshot(db) as conn:
        metrics, order_col = _numeric_metrics(conn)
        numeric_names = [name for name, _ in metrics]
        for col in (target_column, source_column):
            if col not in numeric_names:
                raise ValueError(f"métrique numérique introuvable: {col!r}")
        qt = quote_identifier(target_column)
        qs = quote_identifier(source_column)
        cursor = conn.execute(
            f"SELECT s.boot_id, s.ts, s.{qt}, s.{qs} FROM samples AS s{where}"
            f" ORDER BY s.boot_id, s.{quote_identifier(order_col)}",
            params,
        )
        accumulated = [_OnlineCovariance() for _ in range(max_lag + 1)]
        history: deque[float | None] = deque(maxlen=max_lag + 1)
        previous: tuple[str, int] | None = None
        for boot, ts, target_value, source_value in cursor:
            if starts_sample_segment(previous, boot, ts):
                history.clear()
            previous = boot, ts
            history.appendleft(float(source_value) if _is_finite_number(source_value) else None)
            if _is_finite_number(target_value):
                y = float(target_value)
                for stats, x in zip(accumulated, history):
                    if x is not None:
                        stats.add(x, y)

    lags: list[dict] = []
    for lag, stats in enumerate(accumulated):
        n = stats.pairs
        r = stats.correlation() if n >= min_pairs else None
        lags.append({
            "lag": lag,
            "pairs": n,
            "r": r,
            "r_squared": None if r is None else r * r,
        })

    valid = [item for item in lags if item["r"] is not None]
    best = max(valid, key=lambda item: (abs(item["r"]), -item["lag"])) if valid else None
    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "target": target_column,
        "source": source_column,
        "max_lag": max_lag,
        "min_pairs": min_pairs,
        "best": best,
        "lags": lags,
    }


def detect_clipping(
    db: str | pathlib.Path,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    min_pct: float = 10.0,
    columns: Sequence[str] | None = None,
) -> dict:
    """Détecte les sondes saturées (valeurs empilées exactement au min ou au max).

    Calculé en deux passes SQLite (O(1) mémoire). Ignore les sondes constantes
    (`min == max`, déjà signalées par `is_constant`). Utile pour repérer un
    plafonnement thermique (TjMax), une limite PPT ou un ventilateur bloqué à 100 %.
    """
    if not math.isfinite(min_pct) or not (0.0 < min_pct <= 100.0):
        raise ValueError("--clip-pct doit être dans ]0, 100]")
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    with read_snapshot(db) as conn:
        metrics, _ = _numeric_metrics(conn)
        numeric_names = [name for name, _ in metrics]
        if columns is not None:
            selected = list(columns)
            if not selected:
                raise ValueError("aucune colonne sélectionnée")
            unknown = set(selected) - set(numeric_names)
            if unknown:
                raise ValueError(f"métriques numériques introuvables: {', '.join(sorted(unknown))}")
        else:
            selected = numeric_names

        clipped: list[dict] = []
        for start in range(0, len(selected), _STATS_BATCH_SIZE):
            batch = selected[start:start + _STATS_BATCH_SIZE]
            p1_exprs = []
            for col in batch:
                qc = _finite_sql(quote_identifier(col))
                p1_exprs.append(f"COUNT({qc}), MIN({qc}), MAX({qc})")
            p1_row = conn.execute(
                "SELECT " + ", ".join(p1_exprs) + " FROM samples AS s" + where, params
            ).fetchone()

            non_const: list[tuple[str, int, float, float]] = []
            p2_exprs = []
            p2_params: list[float] = []
            for idx, col in enumerate(batch):
                n, lo, hi = p1_row[idx * 3 : (idx + 1) * 3]
                if n >= 2 and lo is not None and hi is not None and lo < hi:
                    qc = quote_identifier(col)
                    non_const.append((col, n, lo, hi))
                    p2_exprs.append(
                        f"COUNT(CASE WHEN {qc} = ? THEN 1 END),"
                        f" COUNT(CASE WHEN {qc} = ? THEN 1 END)"
                    )
                    p2_params.extend((lo, hi))

            if non_const:
                p2_row = conn.execute(
                    "SELECT " + ", ".join(p2_exprs) + " FROM samples AS s" + where,
                    [*p2_params, *params],
                ).fetchone()
                for idx, (col, n, lo, hi) in enumerate(non_const):
                    at_min, at_max = p2_row[idx * 2 : (idx + 1) * 2]
                    pct_min = at_min / n * 100.0
                    pct_max = at_max / n * 100.0
                    if pct_min >= min_pct or pct_max >= min_pct:
                        clipped.append({
                            "column": col,
                            "present": n,
                            "min": lo,
                            "max": hi,
                            "at_min_count": at_min,
                            "at_min_pct": pct_min,
                            "at_max_count": at_max,
                            "at_max_pct": pct_max,
                        })
        clipped.sort(key=lambda item: (-max(item["at_min_pct"], item["at_max_pct"]), item["column"]))

    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "min_pct": min_pct,
        "clipped_metrics": clipped,
    }


def _fit_ols_sql(
    conn: sqlite3.Connection,
    temp_col: str,
    power_col: str,
    where: str,
    params: Sequence[str | int],
    min_pairs: int,
) -> dict:
    qt = quote_identifier(temp_col)
    qp = quote_identifier(power_col)
    cond = f"{_finite_condition(qt)} AND {_finite_condition(qp)}"
    n, mt, mp, max_t, max_p = conn.execute(
        f"SELECT COUNT(CASE WHEN {cond} THEN 1 END),"
        f" AVG(CASE WHEN {cond} THEN {qt} END),"
        f" AVG(CASE WHEN {cond} THEN {qp} END),"
        f" MAX(CASE WHEN {cond} THEN {qt} END),"
        f" MAX(CASE WHEN {cond} THEN {qp} END)"
        f" FROM samples AS s{where}",
        params,
    ).fetchone()
    r_th = None
    t_idle = None
    r_sq = None
    mt = mt if _is_finite_number(mt) else None
    mp = mp if _is_finite_number(mp) else None
    if n >= min_pairs and mt is not None and mp is not None:
        sxy, sxx, syy = conn.execute(
            f"SELECT SUM(CASE WHEN {cond} THEN ({qp} - ?) * ({qt} - ?) END),"
            f" SUM(CASE WHEN {cond} THEN ({qp} - ?) * ({qp} - ?) END),"
            f" SUM(CASE WHEN {cond} THEN ({qt} - ?) * ({qt} - ?) END)"
            f" FROM samples AS s{where}",
            [mp, mt, mp, mp, mt, mt, *params],
        ).fetchone()
        if _is_finite_number(sxy) and _is_finite_number(sxx) and sxx > 0.0:
            slope = sxy / sxx
            offset = mt - slope * mp
            if _is_finite_number(slope) and _is_finite_number(offset):
                r_th, t_idle = slope, offset
            r = _pearson_from_sums(sxy, sxx, syy)
            r_sq = r * r if r is not None else None
    return {
        "pairs": n,
        "r_th_c_per_w": r_th,
        "t_idle_c": t_idle,
        "r_squared": r_sq,
        "mean_temp": mt,
        "mean_power": mp,
        "max_temp": max_t,
        "max_power": max_p,
    }


def thermal_profile(
    db: str | pathlib.Path,
    temp_column: str,
    power_column: str,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    min_pairs: int = 3,
) -> dict:
    """Estime la résistance thermique effective R_th (°C/W) : temp ≈ T_idle + R_th * power."""
    if min_pairs < 2:
        raise ValueError("--min-pairs doit être >= 2")
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    with read_snapshot(db) as conn:
        metrics, _ = _numeric_metrics(conn)
        numeric_names = {name for name, _ in metrics}
        for col in (temp_column, power_column):
            if col not in numeric_names:
                raise ValueError(f"métrique numérique introuvable: {col!r}")
        overall = _fit_ols_sql(conn, temp_column, power_column, where, params, min_pairs)
        boots = [
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT s.boot_id FROM samples AS s" + where + " ORDER BY s.boot_id",
                params,
            )
        ]
        per_boot = []
        for b in boots:
            bw, bp = sample_filter_sql(boot_id=b, since=since, until=until, alias="s")
            per_boot.append({"boot_id": b, **_fit_ols_sql(conn, temp_column, power_column, bw, bp, min_pairs)})
    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "temp_column": temp_column,
        "power_column": power_column,
        "overall": overall,
        "per_boot": per_boot,
    }


def compare_boots(
    db: str | pathlib.Path,
    baseline_boot: str,
    target_boot: str,
    *,
    since: int | None = None,
    until: int | None = None,
) -> dict:
    """Compare la distribution des métriques numériques entre deux boots distincts."""
    baseline_boot = baseline_boot.strip()
    target_boot = target_boot.strip()
    if not baseline_boot or not target_boot:
        raise ValueError("les boot_id à comparer ne peuvent pas être vides")
    validate_time_range(since, until)
    b_where, b_params = sample_filter_sql(boot_id=baseline_boot, since=since, until=until, alias="s")
    t_where, t_params = sample_filter_sql(boot_id=target_boot, since=since, until=until, alias="s")
    with read_snapshot(db) as conn:
        metrics, _ = _numeric_metrics(conn)
        b_count = conn.execute("SELECT COUNT(*) FROM samples AS s" + b_where, b_params).fetchone()[0]
        t_count = conn.execute("SELECT COUNT(*) FROM samples AS s" + t_where, t_params).fetchone()[0]
        b_stats = _compute_numeric_stats(conn, metrics, b_count, b_where, b_params)
        t_stats = _compute_numeric_stats(conn, metrics, t_count, t_where, t_params)

    comparisons = []
    for base, target in zip(b_stats, t_stats):
        b_mean, b_std = base["mean"], base["std"]
        t_mean, t_std = target["mean"], target["std"]
        delta, z_shift = _mean_shift(b_mean, t_mean, b_std)
        comparisons.append({
            "column": base["column"],
            "baseline_present": base["present"],
            "baseline_mean": b_mean,
            "baseline_std": b_std,
            "target_present": target["present"],
            "target_mean": t_mean,
            "target_std": t_std,
            "delta_mean": delta,
            "z_shift": z_shift,
        })
    comparisons.sort(
        key=lambda item: (item["z_shift"] is None, -(abs(item["z_shift"]) if item["z_shift"] is not None else 0.0), item["column"])
    )
    return {
        "window": {"since": since, "until": until},
        "baseline": {"boot_id": baseline_boot, "samples": b_count},
        "target": {"boot_id": target_boot, "samples": t_count},
        "metrics": comparisons,
    }


def event_impact(
    db: str | pathlib.Path,
    kind: str,
    *,
    window_ms: int = 30_000,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
) -> dict:
    """Compare les métriques juste avant [t-W, t) vs juste après [t, t+W) un genre d'événement."""
    kind = kind.strip()
    if not kind:
        raise ValueError("--event-impact ne peut pas être vide")
    if window_ms <= 0:
        raise ValueError("--impact-window-ms doit être > 0")
    validate_epoch_ms(window_ms, "--impact-window-ms")
    validate_time_range(since, until)
    base_where, base_params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    prefix = (base_where + " AND ") if base_where else " WHERE "

    ev_filters = ["e.kind = ?"]
    ev_params: list[str | int] = [kind]
    if since is not None:
        ev_filters.append("e.ts >= ?")
        ev_params.append(since)
    if until is not None:
        ev_filters.append("e.ts < ?")
        ev_params.append(until)
    with read_snapshot(db) as conn:
        metrics, _ = _numeric_metrics(conn)
        association = ""
        if has_event_boot_id(conn):
            if boot_id is not None:
                ev_filters.append("(e.boot_id = ? OR e.boot_id IS NULL)")
                ev_params.append(boot_id)
            association = " AND (e.boot_id = s.boot_id OR e.boot_id IS NULL)"
        ev_cond = " AND ".join(ev_filters)
        match = prefix + f"EXISTS (SELECT 1 FROM events AS e WHERE {ev_cond}{association}"
        # Les bornes inclusives restent des contraintes d'index sur e.ts.
        before_where = match + " AND e.ts > s.ts AND e.ts <= min(?, s.ts + ?))"
        after_where = match + " AND e.ts <= s.ts AND e.ts >= max(?, s.ts - ?))"
        before_params = [*base_params, *ev_params, _SQLITE_INT_MAX, window_ms]
        after_params = [*base_params, *ev_params, _SQLITE_INT_MIN, window_ms - 1]

        events_found = conn.execute(
            f"SELECT COUNT(*) FROM events AS e WHERE {ev_cond}", ev_params
        ).fetchone()[0]
        before_count = conn.execute(
            "SELECT COUNT(*) FROM samples AS s" + before_where, before_params
        ).fetchone()[0]
        after_count = conn.execute(
            "SELECT COUNT(*) FROM samples AS s" + after_where, after_params
        ).fetchone()[0]
        before_stats = _compute_numeric_stats(conn, metrics, before_count, before_where, before_params)
        after_stats = _compute_numeric_stats(conn, metrics, after_count, after_where, after_params)

    diffs = []
    for before, after in zip(before_stats, after_stats):
        b_mean, b_std = before["mean"], before["std"]
        a_mean, a_std = after["mean"], after["std"]
        delta, z_shift = _mean_shift(b_mean, a_mean, b_std)
        diffs.append({
            "column": before["column"],
            "before_present": before["present"],
            "before_mean": b_mean,
            "before_std": b_std,
            "after_present": after["present"],
            "after_mean": a_mean,
            "after_std": a_std,
            "delta_mean": delta,
            "z_shift": z_shift,
        })
    diffs.sort(
        key=lambda item: (item["z_shift"] is None, -(abs(item["z_shift"]) if item["z_shift"] is not None else 0.0), item["column"])
    )
    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "kind": kind,
        "window_ms": window_ms,
        "events_found": events_found,
        "before_samples": before_count,
        "after_samples": after_count,
        "metrics": diffs,
    }


_CORE_UTIL_RE = re.compile(r"^cpu(\d+)_util$")


def analyze_core_skew(
    db: str | pathlib.Path,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    skew_threshold: float = 0.5,
) -> dict:
    """Mesure l'asymétrie inter-cœurs (`cpu0_util..cpuN_util`) masquée par `cpu_util`.

    Calcule à chaque tick l'amplitude `max - min` entre cœurs et comptabilise
    les ticks fortement asymétriques (`spread >= skew_threshold`) ainsi que la
    fréquence à laquelle chaque cœur est le plus ou le moins chargé.
    """
    if not math.isfinite(skew_threshold) or not (0.0 < skew_threshold <= 1.0):
        raise ValueError("--skew-threshold doit être dans ]0, 1]")
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    with read_snapshot(db) as conn:
        metrics, _ = _numeric_metrics(conn)
        core_matches = [
            (int(m.group(1)), name)
            for name, _ in metrics
            if (m := _CORE_UTIL_RE.fullmatch(name))
        ]
        core_matches.sort()
        cores = [name for _, name in core_matches]
        if len(cores) < 2:
            return {
                "boot_id": boot_id,
                "window": {"since": since, "until": until},
                "skew_threshold": skew_threshold,
                "cores_found": len(cores),
                "samples_evaluated": 0,
                "skewed_samples": 0,
                "skewed_pct": None,
                "mean_spread": None,
                "max_spread": None,
                "cores": [],
            }
        proj = ", ".join(f"s.{quote_identifier(c)}" for c in cores)
        cursor = conn.execute(f"SELECT {proj} FROM samples AS s{where}", params)
        n_eval = 0
        skewed = 0
        spread_sum = 0.0
        max_spread = 0.0
        core_sums = [0.0] * len(cores)
        core_counts = [0] * len(cores)
        max_hits = [0] * len(cores)
        min_hits = [0] * len(cores)
        for row in cursor:
            obs = [(i, float(v)) for i, v in enumerate(row) if v is not None]
            if len(obs) < 2:
                continue
            n_eval += 1
            for i, v in obs:
                core_sums[i] += v
                core_counts[i] += 1
            hi_idx, hi_val = max(obs, key=lambda item: item[1])
            lo_idx, lo_val = min(obs, key=lambda item: item[1])
            spread = hi_val - lo_val
            spread_sum += spread
            if spread > max_spread:
                max_spread = spread
            if spread >= skew_threshold:
                skewed += 1
                max_hits[hi_idx] += 1
                min_hits[lo_idx] += 1

    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "skew_threshold": skew_threshold,
        "cores_found": len(cores),
        "samples_evaluated": n_eval,
        "skewed_samples": skewed,
        "skewed_pct": _percentage(skewed, n_eval),
        "mean_spread": (spread_sum / n_eval) if n_eval else None,
        "max_spread": max_spread if n_eval else None,
        "cores": [
            {
                "column": col,
                "mean_util": (core_sums[i] / core_counts[i]) if core_counts[i] else None,
                "hottest_in_skewed": max_hits[i],
                "coldest_in_skewed": min_hits[i],
            }
            for i, col in enumerate(cores)
        ],
    }


def detect_event_bursts(
    db: str | pathlib.Path,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    gap_ms: int = 10_000,
    min_events: int = 2,
    include_collector: bool = False,
) -> dict:
    """Regroupe les événements rapprochés (<= gap_ms) en rafales d'incidents."""
    if gap_ms < 0:
        raise ValueError("--burst-gap-ms doit être >= 0")
    if min_events < 2:
        raise ValueError("--burst-min doit être >= 2")
    validate_time_range(since, until)
    filters = []
    params: list[int | str] = []
    if since is not None:
        filters.append("ts >= ?")
        params.append(since)
    if until is not None:
        filters.append("ts < ?")
        params.append(until)
    if not include_collector:
        filters.append("NOT (source = 'collector' AND kind IN ('start', 'stop'))")
    bursts: list[dict] = []
    current: dict | None = None
    with read_snapshot(db) as conn:
        boot_expr = "NULL"
        if has_event_boot_id(conn):
            boot_expr = "boot_id"
            if boot_id is not None:
                filters.append("(boot_id = ? OR boot_id IS NULL)")
                params.append(boot_id)
        where = " WHERE " + " AND ".join(filters) if filters else ""
        cursor = conn.execute(
            f"SELECT {boot_expr} AS event_boot, ts, kind, severity FROM events{where} ORDER BY event_boot, ts, id",
            params,
        )
        for event_boot, ts, kind, severity in cursor:
            if current is None or event_boot != current["boot_id"] or ts - current["ts_end"] > gap_ms:
                if current is not None and current["count"] >= min_events:
                    bursts.append(current)
                current = {
                    "boot_id": event_boot, "ts_start": ts, "ts_end": ts, "duration_ms": 0,
                    "count": 0, "kinds": {}, "severities": {},
                }
            current["ts_end"] = ts
            current["duration_ms"] = ts - current["ts_start"]
            current["count"] += 1
            current["kinds"][kind] = current["kinds"].get(kind, 0) + 1
            sev = severity or "unknown"
            current["severities"][sev] = current["severities"].get(sev, 0) + 1
    if current is not None and current["count"] >= min_events:
        bursts.append(current)
    bursts.sort(key=lambda b: (-b["count"], b["ts_start"]))
    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "gap_ms": gap_ms,
        "min_events": min_events,
        "bursts": bursts,
    }


def describe_schema(
    db: str | pathlib.Path,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
) -> dict:
    """Produit un dictionnaire de données complet pour toutes les colonnes de `samples`."""
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    with read_snapshot(db) as conn:
        fields = conn.execute("PRAGMA table_info(samples)").fetchall()
        total = conn.execute("SELECT COUNT(*) FROM samples AS s" + where, params).fetchone()[0]
        numeric_cols = [
            (f[1], f[2]) for f in fields
            if f[1] not in _META_COLUMNS and column_affinity(f[2]) != "TEXT"
        ]
        num_stats = {m["column"]: m for m in _compute_numeric_stats(conn, numeric_cols, total, where, params)}
        text_cols = [f[1] for f in fields if f[1] not in _META_COLUMNS and column_affinity(f[2]) == "TEXT"]
        text_counts: dict[str, int] = {}
        if text_cols:
            row = conn.execute(
                "SELECT " + ", ".join(f"COUNT({quote_identifier(c)})" for c in text_cols)
                + " FROM samples AS s" + where,
                params,
            ).fetchone()
            text_counts = dict(zip(text_cols, row))

        columns_info = []
        for _, name, coltype, *_ in fields:
            if name in _META_COLUMNS:
                columns_info.append({
                    "column": name, "type": coltype, "role": "meta",
                    "unit": "epoch ms" if name == "ts" else None,
                    "present": total, "coverage_pct": _percentage(total, total), "is_constant": None,
                })
            elif name in num_stats:
                st = num_stats[name]
                bounds = _physical_bounds_for(name)
                columns_info.append({
                    "column": name, "type": coltype, "role": "numeric",
                    "unit": bounds[2] if bounds else None,
                    "present": st["present"], "coverage_pct": st["coverage_pct"],
                    "is_constant": st["is_constant"],
                })
            else:
                present = text_counts.get(name, 0)
                columns_info.append({
                    "column": name, "type": coltype, "role": "text",
                    "unit": None,
                    "present": present, "coverage_pct": _percentage(present, total),
                    "is_constant": None,
                })
    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "samples": total,
        "columns": columns_info,
    }


def format_markdown(report: dict) -> str:
    """Formate le rapport exploratoire `analyze_dataset()` en tableaux Markdown (GFM)."""
    lines = [f"# Analyse du dataset AAD ({report['samples']} mesures)", ""]
    lines.append("## Cadence par boot")
    lines.append("| Boot | Mesures | Médiane (ms) | p95 (ms) | Trous | Doublons | Retours |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for b in report["cadence"]:
        lines.append(
            f"| `{b['boot_id']}` | {b['samples']} | {_fmt(b['median_dt_ms'], 1)} | "
            f"{_fmt(b['p95_dt_ms'], 1)} | {b['gaps']} | {b['duplicate_timestamps']} | {b['clock_regressions']} |"
        )
    lines.append("")
    lines.append("## Métriques numériques")
    lines.append("| Colonne | Présence | Min | Moyenne | Écart-type | Max | Constante |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | :---: |")
    for m in report["metrics"]:
        lines.append(
            f"| `{m['column']}` | {m['present']} | {_fmt(m['min'])} | "
            f"{_fmt(m['mean'])} | {_fmt(m['std'])} | {_fmt(m['max'])} | {'oui' if m['is_constant'] else 'non'} |"
        )
    if report["labels"]:
        lines.append("")
        lines.append("## Classes labellisées")
        lines.append("| Label | Fenêtres | Ouvertes | Mesures | Événements |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for item in report["labels"]:
            lines.append(
                f"| `{item['label']}` | {item['windows']} | {item['open_windows']} | "
                f"{item['samples']} | {item['events']} |"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, *, prog: str | None = None) -> None:
    parser = argparse.ArgumentParser(prog=prog, description="Analyse exploratoire du dataset AAD")
    parser.add_argument("--db", default="data/metrics.db", help="base SQLite existante")
    parser.add_argument("--boot", dest="boot_id", help="limiter les mesures à un boot_id")
    parser.add_argument("--latest-boot", action="store_true", help="limiter au boot le plus récent")
    parser.add_argument("--since", type=int, help="epoch ms inclusif")
    parser.add_argument("--until", type=int, help="epoch ms exclusif")
    parser.add_argument("--last-minutes", type=float, help="limiter aux N dernières minutes")
    parser.add_argument("--gap-factor", type=float, default=2.0,
                        help="multiple de la cadence médiane définissant un trou (défaut : 2.0)")
    parser.add_argument("--min-pairs", type=int, default=3,
                        help="paires minimales pour calculer une corrélation (défaut : 3)")
    parser.add_argument("--method", choices=("pearson", "spearman"), default="pearson",
                        help="méthode de corrélation pour --correlate et --collinear (défaut : pearson)")
    parser.add_argument("--z-threshold", type=float, default=3.5,
                        help="seuil de z-score modifié (MAD) pour --outliers (défaut : 3.5)")
    parser.add_argument("--slices", type=int, default=2,
                        help="nombre de tranches temporelles pour --drift (défaut : 2)")
    parser.add_argument("--min-run", type=int, default=30,
                        help="longueur minimale d'une séquence figée pour --stuck-runs (défaut : 30)")
    parser.add_argument("--window", type=int, default=30,
                        help="taille de demi-fenêtre pour --changepoints (défaut : 30)")
    parser.add_argument("--cp-threshold", type=float, default=4.0,
                        help="seuil de score de Welch pour --changepoints (défaut : 4.0)")
    parser.add_argument("--r-threshold", type=float, default=0.95,
                        help="seuil |r| pour --collinear (défaut : 0.95)")
    parser.add_argument("--min-missing", type=int, default=5,
                        help="longueur minimale d'une coupure NULL pour --missing-blocks (défaut : 5)")
    parser.add_argument("--max-lag", type=int, default=10,
                        help="décalage maximal en ticks pour --lag-correlate (défaut : 10)")
    parser.add_argument("--clip-pct", type=float, default=10.0,
                        help="pourcentage minimal au min/max pour --clipping (défaut : 10.0)")
    parser.add_argument("--impact-window-ms", type=int, default=30_000,
                        help="demi-fenêtre avant/après en ms pour --event-impact (défaut : 30000)")
    parser.add_argument("--skew-threshold", type=float, default=0.5,
                        help="écart max-min d'utilisation inter-cœurs pour --core-skew (défaut : 0.5)")
    parser.add_argument("--burst-gap-ms", type=int, default=10_000,
                        help="écart max (ms) entre deux événements d'une même rafale (défaut : 10000)")
    parser.add_argument("--burst-min", type=int, default=2,
                        help="nombre minimal d'événements pour former une rafale (défaut : 2)")
    parser.add_argument("--columns", nargs="+", help="sous-ensemble de métriques (pour --outliers, --by, --stuck-runs, --collinear, --missing-blocks, --clipping)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare", nargs=2, metavar=("BASELINE", "TARGET"),
                      help="comparer les métriques numériques entre deux labels")
    mode.add_argument("--correlate", metavar="COLUMN",
                      help="corrélations de Pearson entre une métrique cible et les autres sondes")
    mode.add_argument("--outliers", action="store_true",
                      help="détecter les valeurs atypiques par médiane/MAD et IQR")
    mode.add_argument("--check-labels", action="store_true",
                      help="auditer les fenêtres d'annotations (vides, ouvertes, chevauchements)")
    mode.add_argument("--drift", action="store_true",
                      help="mesurer la dérive entre la première et la dernière tranche temporelle")
    mode.add_argument("--by", metavar="COLUMN",
                      help="ventiler les statistiques numériques par valeur discrète de contexte")
    mode.add_argument("--check-bounds", action="store_true",
                      help="vérifier les bornes physiques plausibles des sondes connues")
    mode.add_argument("--stuck-runs", action="store_true",
                      help="détecter les séquences consécutives de valeurs identiques (capteur figé)")
    mode.add_argument("--changepoints", metavar="COLUMN",
                      help="localiser les ruptures de régime d'une métrique par fenêtre glissante")
    mode.add_argument("--collinear", action="store_true",
                      help="lister les paires de sondes numériques redondantes (|r| >= --r-threshold)")
    mode.add_argument("--missing-blocks", action="store_true",
                      help="détecter les coupures contiguës de valeurs NULL par métrique")
    mode.add_argument("--lag-correlate", nargs=2, metavar=("TARGET", "SOURCE"),
                      help="corrélation croisée décalée source[t-lag] -> target[t]")
    mode.add_argument("--clipping", action="store_true",
                      help="détecter les sondes saturées sur leur min ou max observé")
    mode.add_argument("--thermal-profile", nargs=2, metavar=("TEMP", "POWER"),
                      help="estimer la résistance thermique effective R_th (°C/W) par boot")
    mode.add_argument("--compare-boots", nargs=2, metavar=("BOOT_A", "BOOT_B"),
                      help="comparer les métriques numériques entre deux boots")
    mode.add_argument("--event-impact", metavar="KIND",
                      help="comparer les métriques avant vs après les événements d'un genre donné")
    mode.add_argument("--core-skew", action="store_true",
                      help="mesurer l'asymétrie d'utilisation entre cœurs CPU (cpu0_util..cpuN_util)")
    mode.add_argument("--event-bursts", action="store_true",
                      help="regrouper les événements rapprochés en rafales d'incidents")
    mode.add_argument("--describe-schema", action="store_true",
                      help="produire le dictionnaire de données (types, unités, complétude)")
    output_fmt = parser.add_mutually_exclusive_group()
    output_fmt.add_argument("--json", action="store_true", help="sortie JSON pour les scripts")
    output_fmt.add_argument("--markdown", action="store_true",
                            help="sortie Markdown GFM (mode exploratoire par défaut)")
    args = parser.parse_args(argv)
    if args.markdown and any((
        args.compare, args.correlate, args.outliers, args.check_labels,
        args.drift, args.by, args.check_bounds, args.stuck_runs, args.changepoints,
        args.collinear, args.missing_blocks, args.lag_correlate, args.clipping,
        args.thermal_profile, args.compare_boots, args.event_impact, args.core_skew,
        args.event_bursts, args.describe_schema,
    )):
        parser.error("--markdown s'applique uniquement au mode exploratoire par défaut")

    try:
        boot_id = resolve_boot_id(args.db, boot_id=args.boot_id, latest_boot=args.latest_boot)
        since, until = resolve_last_minutes(args.last_minutes, args.since, args.until)
        if args.compare:
            result = compare_labels(
                args.db, args.compare[0], args.compare[1],
                boot_id=boot_id, since=since, until=until,
            )
        elif args.correlate:
            result = correlate_metric(
                args.db, args.correlate,
                boot_id=boot_id, since=since, until=until,
                min_pairs=args.min_pairs, method=args.method,
            )
        elif args.outliers:
            result = detect_outliers(
                args.db, boot_id=boot_id, since=since, until=until,
                z_threshold=args.z_threshold, columns=args.columns,
            )
        elif args.check_labels:
            result = audit_labels(
                args.db, boot_id=boot_id, since=since, until=until,
            )
        elif args.drift:
            result = analyze_drift(
                args.db, boot_id=boot_id, since=since, until=until,
                slices=args.slices,
            )
        elif args.by:
            result = analyze_by_group(
                args.db, args.by, boot_id=boot_id, since=since,
                until=until, columns=args.columns,
            )
        elif args.check_bounds:
            result = check_physical_bounds(
                args.db, boot_id=boot_id, since=since, until=until,
            )
        elif args.stuck_runs:
            result = detect_stuck_runs(
                args.db, boot_id=boot_id, since=since, until=until,
                min_run=args.min_run, columns=args.columns,
            )
        elif args.changepoints:
            result = detect_changepoints(
                args.db, args.changepoints, boot_id=boot_id, since=since, until=until,
                window=args.window, threshold=args.cp_threshold,
            )
        elif args.collinear:
            result = detect_collinearity(
                args.db, boot_id=boot_id, since=since, until=until,
                r_threshold=args.r_threshold, min_pairs=args.min_pairs,
                columns=args.columns, method=args.method,
            )
        elif args.missing_blocks:
            result = detect_missing_blocks(
                args.db, boot_id=boot_id, since=since, until=until,
                min_run=args.min_missing, columns=args.columns,
            )
        elif args.lag_correlate:
            result = lag_correlate(
                args.db, args.lag_correlate[0], args.lag_correlate[1],
                boot_id=boot_id, since=since, until=until,
                max_lag=args.max_lag, min_pairs=args.min_pairs,
            )
        elif args.clipping:
            result = detect_clipping(
                args.db, boot_id=boot_id, since=since, until=until,
                min_pct=args.clip_pct, columns=args.columns,
            )
        elif args.thermal_profile:
            result = thermal_profile(
                args.db, args.thermal_profile[0], args.thermal_profile[1],
                boot_id=boot_id, since=since, until=until, min_pairs=args.min_pairs,
            )
        elif args.compare_boots:
            result = compare_boots(
                args.db, args.compare_boots[0], args.compare_boots[1],
                since=since, until=until,
            )
        elif args.event_impact:
            result = event_impact(
                args.db, args.event_impact, window_ms=args.impact_window_ms,
                boot_id=boot_id, since=since, until=until,
            )
        elif args.core_skew:
            result = analyze_core_skew(
                args.db, boot_id=boot_id, since=since, until=until,
                skew_threshold=args.skew_threshold,
            )
        elif args.event_bursts:
            result = detect_event_bursts(
                args.db, boot_id=boot_id, since=since, until=until,
                gap_ms=args.burst_gap_ms, min_events=args.burst_min,
            )
        elif args.describe_schema:
            result = describe_schema(
                args.db, boot_id=boot_id, since=since, until=until,
            )
        else:
            result = analyze_dataset(
                args.db, boot_id=boot_id, since=since,
                until=until, gap_factor=args.gap_factor,
            )
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.markdown:
        print(format_markdown(result))
        return

    if args.event_bursts:
        print(f"Rafales d'événements (>= {result['min_events']} événements, écart <= {result['gap_ms']} ms) :")
        for b in result["bursts"]:
            kinds = ", ".join(f"{k}×{v}" for k, v in sorted(b["kinds"].items()))
            boot = f" boot={b['boot_id']}" if b["boot_id"] is not None else ""
            print(f"  [{b['ts_start']}..{b['ts_end']}] n={b['count']} ({b['duration_ms']} ms){boot} — {kinds}")
        return

    if args.describe_schema:
        print(f"Dictionnaire de données ({len(result['columns'])} colonnes, {result['samples']} mesures) :")
        for c in result["columns"]:
            unit = f" [{c['unit']}]" if c["unit"] else ""
            print(f"  {c['column']:24} {c['type']:8} ({c['role']}){unit} — {_fmt(c['coverage_pct'], 1)} %")
        return

    if args.core_skew:
        print(
            f"Asymétrie inter-cœurs ({result['cores_found']} cœurs, seuil >= {result['skew_threshold']}) : "
            f"{result['skewed_samples']}/{result['samples_evaluated']} ({_fmt(result['skewed_pct'], 1)} %), "
            f"écart moy={_fmt(result['mean_spread'])}, max={_fmt(result['max_spread'])}"
        )
        for c in result["cores"]:
            print(
                f"  {c['column']} : moy={_fmt(c['mean_util'])}, "
                f"max_skew={c['hottest_in_skewed']}, min_skew={c['coldest_in_skewed']}"
            )
        return

    if args.event_impact:
        print(
            f"Impact de {result['kind']} ({result['events_found']} événement(s), "
            f"±{result['window_ms']} ms : {result['before_samples']} → {result['after_samples']} mesures) :"
        )
        for item in result["metrics"]:
            print(
                f"  {item['column']} : {_fmt(item['before_mean'])} → {_fmt(item['after_mean'])} "
                f"(Δ={_fmt(item['delta_mean'])}, z={_fmt(item['z_shift'])})"
            )
        return

    if args.thermal_profile:
        ov = result["overall"]
        print(
            f"Profil thermique {result['temp_column']} vs {result['power_column']} — "
            f"global : R_th={_fmt(ov['r_th_c_per_w'], 3)} °C/W, T_idle={_fmt(ov['t_idle_c'])} °C "
            f"(r²={_fmt(ov['r_squared'], 3)}, n={ov['pairs']})"
        )
        for b in result["per_boot"]:
            print(
                f"  boot {b['boot_id']} : R_th={_fmt(b['r_th_c_per_w'], 3)} °C/W, "
                f"T_idle={_fmt(b['t_idle_c'])} °C (r²={_fmt(b['r_squared'], 3)}, n={b['pairs']})"
            )
        return

    if args.compare_boots:
        b, t = result["baseline"], result["target"]
        print(f"Comparaison boots : {b['boot_id']} ({b['samples']}) vs {t['boot_id']} ({t['samples']})")
        for item in result["metrics"]:
            print(
                f"  {item['column']} : {_fmt(item['baseline_mean'])} ± {_fmt(item['baseline_std'])}"
                f" → {_fmt(item['target_mean'])} ± {_fmt(item['target_std'])}"
                f" (Δ={_fmt(item['delta_mean'])}, z={_fmt(item['z_shift'])})"
            )
        return

    if args.clipping:
        print(f"Saturation / clipping (>= {result['min_pct']:.1f} % au min ou au max) :")
        for item in result["clipped_metrics"]:
            print(
                f"  {item['column']} : min={_fmt(item['min'])} ({item['at_min_pct']:.1f} %), "
                f"max={_fmt(item['max'])} ({item['at_max_pct']:.1f} %)"
            )
        return

    if args.lag_correlate:
        best = result["best"]
        best_txt = f"meilleur lag={best['lag']} (r={_fmt(best['r'], 3)})" if best else "aucune corrélation"
        print(f"Corrélation décalée {result['source']}[t-lag] → {result['target']}[t] ({best_txt}) :")
        for item in result["lags"]:
            print(f"  lag={item['lag']:2d} : r={_fmt(item['r'], 3)}, r²={_fmt(item['r_squared'], 3)} (n={item['pairs']})")
        return

    if args.missing_blocks:
        print(f"Coupures NULL (>= {result['min_run']} mesures consécutives) :")
        for item in result["missing_blocks"]:
            print(
                f"  {item['column']} : {item['block_count']} coupure(s), "
                f"max={item['longest_block']} (boot={item['longest_boot']})"
            )
        return

    if args.collinear:
        print(f"Paires colinéaires (|r| >= {result['r_threshold']}, min_pairs={result['min_pairs']}) :")
        for item in result["collinear_pairs"]:
            print(f"  {item['column_a']} ↔ {item['column_b']} : r={_fmt(item['r'], 3)} (n={item['pairs']})")
        return

    if args.changepoints:
        print(f"Ruptures de régime pour {result['column']} (fenêtre={result['window_size']}, seuil={result['threshold']}) :")
        for cp in result["changepoints"]:
            print(
                f"  boot={cp['boot_id']} ts={cp['ts']} : {_fmt(cp['before_mean'])} → {_fmt(cp['after_mean'])} "
                f"(Δ={_fmt(cp['delta'])}, score={_fmt(cp['score'])})"
            )
        return

    if args.stuck_runs:
        print(f"Séquences figées (>= {result['min_run']} mesures identiques consécutives) :")
        for item in result["stuck_metrics"]:
            print(
                f"  {item['column']} : {item['run_count']} séquence(s), "
                f"max={item['longest_run']} (val={_fmt(item['longest_value'])}, boot={item['longest_boot']})"
            )
        return

    if args.check_bounds:
        print(
            f"Contrôle des bornes physiques ({result['checked_metrics']} sonde(s) vérifiée(s), "
            f"{result['total_violations']} violation(s)) :"
        )
        if result["total_invalid"]:
            print(f"  Mesures numériques invalides : {result['total_invalid']}")
        for v in result["violations"]:
            print(
                f"  {v['column']} ({v['unit']}) : <min={v['below_min']}, >max={v['above_max']} "
                f"(observé [{_fmt(v['observed_min'])}, {_fmt(v['observed_max'])}])"
            )
        return

    if args.by:
        print(f"Statistiques ventilées par {result['group_by']} :")
        for group in result["groups"]:
            label = "NULL" if group["value"] is None else str(group["value"])
            print(f"  [{label}] ({group['samples']} mesure(s))")
            for m in group["metrics"]:
                print(f"    {m['column']} : moy={_fmt(m['mean'])}, std={_fmt(m['std'])}, min={_fmt(m['min'])}, max={_fmt(m['max'])}")
        return

    if args.drift:
        f, l = result["first_slice"], result["last_slice"]
        print(f"Dérive temporelle ({result['slices']} tranches : {f['samples']} → {l['samples']} mesures) :")
        for item in result["metrics"]:
            print(
                f"  {item['column']} : {_fmt(item['first_mean'])} ± {_fmt(item['first_std'])}"
                f" → {_fmt(item['last_mean'])} ± {_fmt(item['last_std'])}"
                f" (Δ={_fmt(item['delta_mean'])}, z={_fmt(item['z_drift'])})"
            )
        return

    if args.check_labels:
        print(f"Audit des annotations ({result['total_windows']} fenêtre(s)) :")
        print(f"  Fenêtres vides : {len(result['empty_windows'])}")
        print(f"  Fenêtres ouvertes : {len(result['open_windows'])}")
        print(f"  Fenêtres sans mesure : {len(result['sampleless_windows'])}")
        if result["multi_boot_windows"]:
            print(f"  Fenêtres couvrant plusieurs boots : {len(result['multi_boot_windows'])}")
        cross = [ov for ov in result["overlaps"] if not ov["same_label"]]
        print(
            f"  Chevauchements : {len(result['overlaps'])} "
            f"(dont {len(cross)} inter-labels, "
            f"{result['cross_label_overlap_samples']} mesure(s) multi-labels)"
        )
        return

    if args.outliers:
        print(f"Valeurs atypiques (z-score modifié MAD > {result['z_threshold']}) :")
        for item in result["metrics"]:
            print(
                f"  {item['column']} : médiane={_fmt(item['median'])}, "
                f"IQR={_fmt(item['iqr'])}, MAD={_fmt(item['mad'])}, "
                f"outliers={item['outlier_count']}/{item['present']} ({_fmt(item['outlier_pct'], 1)} %)"
            )
        return

    if args.correlate:
        label = "Spearman" if result["method"] == "spearman" else "Pearson"
        print(f"Corrélations de {label} avec {result['target']} (min_pairs={result['min_pairs']}) :")
        for item in result["correlations"]:
            print(
                f"  {item['column']} : r={_fmt(item['r'], 3)}, "
                f"r²={_fmt(item['r_squared'], 3)} (n={item['pairs']})"
            )
        return

    if args.compare:
        b = result["baseline"]
        t = result["target"]
        print(f"Comparaison : {b['label']} ({b['samples']} mesures) vs {t['label']} ({t['samples']} mesures)")
        if result["overlap_samples"]:
            print(f"Attention : {result['overlap_samples']} mesure(s) portent les deux labels")
        for item in result["metrics"]:
            print(
                f"  {item['column']} : {_fmt(item['baseline_mean'])} ± {_fmt(item['baseline_std'])}"
                f" → {_fmt(item['target_mean'])} ± {_fmt(item['target_std'])}"
                f" (Δ={_fmt(item['delta_mean'])}, z={_fmt(item['z_shift'])})"
            )
        return

    print(f"Mesures analysées : {result['samples']}")
    print("Cadence par boot :")
    for boot in result["cadence"]:
        print(
            f"  boot {boot['boot_id']} : {boot['samples']} mesures, "
            f"médiane={_fmt(boot['median_dt_ms'], 1)} ms, p95={_fmt(boot['p95_dt_ms'], 1)} ms, "
            f"trous={boot['gaps']}, doublons={boot['duplicate_timestamps']}, "
            f"retours={boot['clock_regressions']}"
        )
    print("Métriques numériques :")
    for metric in result["metrics"]:
        flag = " [constante]" if metric["is_constant"] else ""
        print(
            f"  {metric['column']} : n={metric['present']}, "
            f"min={_fmt(metric['min'])}, max={_fmt(metric['max'])}, "
            f"moy={_fmt(metric['mean'])}, std={_fmt(metric['std'])}{flag}"
        )
    if result["labels"]:
        print("Classes labellisées :")
        for item in result["labels"]:
            print(
                f"  {item['label']} : {item['windows']} fenêtre(s) ({item['open_windows']} ouverte(s)), "
                f"{item['samples']} mesure(s), {item['events']} événement(s)"
            )


if __name__ == "__main__":
    main()
