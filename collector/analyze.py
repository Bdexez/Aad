"""Analyse exploratoire du dataset AAD, en lecture seule sans migration.

Fournit trois diagnostics essentiels avant d'entraîner un modèle d'anomalies :
- cadence d'échantillonnage par boot (médiane, p95, trous, retours d'horloge) ;
- statistiques descriptives par métrique numérique (calculées dans SQLite) ;
- équilibre des classes labellisées et comparaison entre deux expériences.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import json
import math
import pathlib
import sqlite3

from .analysis_core import (
    _MAD_SCALE,
    _META_COLUMNS,
    _STATS_BATCH_SIZE,
    _compute_numeric_stats,
    _finite_condition,
    _fmt,
    _is_finite_number,
    _mean_shift,
    _numeric_metrics,
    _pearson_from_sums,
    _percentage,
    _quantile,
    _spearman_lists,
)
from .analysis_quality import (
    _PHYSICAL_BOUND_RULES, _physical_bounds_for, audit_labels, check_physical_bounds,
    describe_schema, detect_clipping, detect_missing_blocks, detect_stuck_runs,
)
from .analysis_temporal import (
    _CORE_UTIL_RE, _fit_ols_sql, analyze_boot_stability, analyze_core_skew,
    analyze_drift, analyze_trend, compare_boots, detect_changepoints,
    detect_event_bursts, event_impact, lag_correlate, thermal_profile,
)
from .database import (
    SnapshotSource, has_event_boot_id, has_label_boot_id, label_applies_sql, read_snapshot,
    resolve_boot_id, resolve_last_minutes, sample_filter_sql, validate_time_range,
)
from .storage import quote_identifier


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


def analyze_quantiles(
    db: str | pathlib.Path,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    columns: Sequence[str] | None = None,
) -> dict:
    """Calcule les quantiles étendus (p05..p99), l'IQR et l'asymétrie (skewness).

    Complète `min/mean/std/max` pour les métriques à distribution asymétrique ou
    à longue traîne (PSI, latences, pics thermiques). Ne modifie aucune donnée.
    """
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

        results: list[dict] = []
        for col in selected:
            qc = quote_identifier(col)
            values = [
                float(row[0])
                for row in conn.execute(
                    f"SELECT {qc} FROM samples AS s{prefix}{_finite_condition(qc)} ORDER BY {qc}",
                    params,
                )
            ]
            n = len(values)
            if not n:
                results.append({
                    "column": col, "present": 0,
                    "p05": None, "p25": None, "p50": None, "p75": None, "p95": None, "p99": None,
                    "iqr": None, "skewness": None,
                })
                continue
            p05 = _quantile(values, 0.05)
            p25 = _quantile(values, 0.25)
            p50 = _quantile(values, 0.50)
            p75 = _quantile(values, 0.75)
            p95 = _quantile(values, 0.95)
            p99 = _quantile(values, 0.99)
            skewness: float | None = None
            scale = max(abs(values[0]), abs(values[-1]))
            if n >= 3 and scale:
                normalized = [value / scale for value in values]
                mean = math.fsum(normalized) / n
                m2 = math.fsum((v - mean) ** 2 for v in normalized) / (n - 1)
                if m2 > 0.0:
                    std = math.sqrt(m2)
                    m3 = math.fsum(((v - mean) / std) ** 3 for v in normalized)
                    skewness = (n / ((n - 1) * (n - 2))) * m3
            iqr = p75 - p25
            results.append({
                "column": col,
                "present": n,
                "p05": p05,
                "p25": p25,
                "p50": p50,
                "p75": p75,
                "p95": p95,
                "p99": p99,
                "iqr": iqr if math.isfinite(iqr) else None,
                "skewness": skewness,
            })
    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "metrics": results,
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
    mode.add_argument("--quantiles", action="store_true",
                      help="calculer les quantiles étendus (p05..p99), l'IQR et l'asymétrie (skewness)")
    mode.add_argument("--boot-stability", action="store_true",
                      help="comparer la variance inter-boots vs intra-boot (rapport F ANOVA)")
    mode.add_argument("--trend", action="store_true",
                      help="estimer la tendance linéaire par heure (pente/h et r²) de chaque métrique")
    args = parser.parse_args(argv)
    if args.markdown and any((
        args.compare, args.correlate, args.outliers, args.check_labels,
        args.drift, args.by, args.check_bounds, args.stuck_runs, args.changepoints,
        args.collinear, args.missing_blocks, args.lag_correlate, args.clipping,
        args.thermal_profile, args.compare_boots, args.event_impact, args.core_skew,
        args.event_bursts, args.describe_schema, args.quantiles, args.boot_stability, args.trend,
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
                max_lag=args.max_lag, min_pairs=args.min_pairs, method=args.method,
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
        elif args.quantiles:
            result = analyze_quantiles(
                args.db, boot_id=boot_id, since=since, until=until, columns=args.columns,
            )
        elif args.boot_stability:
            result = analyze_boot_stability(
                args.db, since=since, until=until, columns=args.columns,
            )
        elif args.trend:
            result = analyze_trend(
                args.db, boot_id=boot_id, since=since, until=until,
                min_pairs=args.min_pairs, columns=args.columns,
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

    if args.trend:
        print("Tendances linéaires par heure :")
        for t in result["trends"]:
            print(
                f"  {t['column']} (n={t['pairs']}) : pente={_fmt(t['slope_per_hour'], 3)}/h, "
                f"Δ={_fmt(t['total_change'])}, r²={_fmt(t['r_squared'], 3)}"
            )
        return

    if args.boot_stability:
        print(f"Stabilité inter-boots ({result['boots']} boots) :")
        for m in result["metrics"]:
            print(
                f"  {m['column']} (boots={m['boots_present']}) : "
                f"inter_std={_fmt(m['between_std'])}, intra_std={_fmt(m['within_std'])}, "
                f"F={_fmt(m['f_ratio'])}"
            )
        return

    if args.quantiles:
        print("Quantiles étendus et asymétrie :")
        for m in result["metrics"]:
            print(
                f"  {m['column']} (n={m['present']}) : p05={_fmt(m['p05'])}, p50={_fmt(m['p50'])}, "
                f"p95={_fmt(m['p95'])}, p99={_fmt(m['p99'])}, IQR={_fmt(m['iqr'])}, skew={_fmt(m['skewness'])}"
            )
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
        if result["single_boot_labels"]:
            print(f"  Labels sur 1 seul boot : {', '.join(result['single_boot_labels'])}")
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
