"""Analyses temporelles, physiques et événementielles du dataset AAD.

Extrait de `collector/analyze.py` pour garder chaque module concis et lisible ;
toutes les fonctions publiques restent ré-exportées par `collector.analyze`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
import math
import pathlib
import re
import sqlite3

from .analysis_core import (
    _OnlineCovariance, _compute_numeric_stats, _finite_condition, _is_finite_number,
    _mean_shift, _numeric_metrics, _pearson_from_sums, _percentage, _spearman_lists,
)
from .database import (
    _SQLITE_INT_MAX, _SQLITE_INT_MIN, exclusive_timestamp_end, has_event_boot_id,
    read_snapshot, sample_filter_sql, starts_sample_segment, validate_epoch_ms, validate_time_range,
)
from .storage import quote_identifier

_CORE_UTIL_RE = re.compile(r"^cpu(\d+)_util$")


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
    method: str = "pearson",
) -> dict:
    """Corrélation croisée décalée entre `source[t - lag]` et `target[t]` par boot.

    Mesure le temps de réponse physique (ex. inertie thermique entre puissance
    `rapl_pkg_watts` et température `k10temp_tctl`) avec un tampon par segment.
    """
    if max_lag < 0:
        raise ValueError("--max-lag doit être >= 0")
    if min_pairs < 2:
        raise ValueError("--min-pairs doit être >= 2")
    if method not in {"pearson", "spearman"}:
        raise ValueError("--method doit valoir pearson ou spearman")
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
        previous: tuple[str, int] | None = None
        if method == "pearson":
            accumulated = [_OnlineCovariance() for _ in range(max_lag + 1)]
            history: deque[float | None] = deque(maxlen=max_lag + 1)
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
            coefficients = [
                (stats.pairs, stats.correlation() if stats.pairs >= min_pairs else None) for stats in accumulated
            ]
        else:
            segments: list[list[tuple[float | None, float | None]]] = []
            for boot, ts, target_value, source_value in cursor:
                if starts_sample_segment(previous, boot, ts):
                    segments.append([])
                previous = boot, ts
                x = float(source_value) if _is_finite_number(source_value) else None
                y = float(target_value) if _is_finite_number(target_value) else None
                segments[-1].append((x, y))
            coefficients = []
            for lag in range(max_lag + 1):
                xs, ys = [], []
                for segment in segments:
                    for index in range(lag, len(segment)):
                        x, y = segment[index - lag][0], segment[index][1]
                        if x is not None and y is not None:
                            xs.append(x)
                            ys.append(y)
                count = len(xs)
                coefficients.append((count, _spearman_lists(xs, ys) if count >= min_pairs else None))

    lags: list[dict] = []
    for lag, (n, r) in enumerate(coefficients):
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
        "method": method,
        "max_lag": max_lag,
        "min_pairs": min_pairs,
        "best": best,
        "lags": lags,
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


def analyze_boot_stability(
    db: str | pathlib.Path,
    *,
    since: int | None = None,
    until: int | None = None,
    columns: Sequence[str] | None = None,
) -> dict:
    """Compare la variance inter-boots vs intra-boot (rapport F ANOVA) par métrique.

    Un `f_ratio` élevé signale une sonde dont la ligne de base dérive d'un boot
    à l'autre (température ambiante, décalage hwmon, profil BIOS) et qui gagne à
    être normalisée par boot plutôt que globalement.
    """
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=None, since=since, until=until, alias="s")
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
            sel_metrics = [(c, dict(metrics)[c]) for c in selected]
        else:
            sel_metrics = metrics

        boots = [
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT s.boot_id FROM samples AS s" + where + " ORDER BY s.boot_id",
                params,
            )
        ]
        per_boot_stats: dict[str, dict[str, dict]] = {}
        for b in boots:
            bw, bp = sample_filter_sql(boot_id=b, since=since, until=until, alias="s")
            cnt = conn.execute("SELECT COUNT(*) FROM samples AS s" + bw, bp).fetchone()[0]
            per_boot_stats[b] = {
                m["column"]: m for m in _compute_numeric_stats(conn, sel_metrics, cnt, bw, bp)
            }

    results: list[dict] = []
    for col, _ in sel_metrics:
        groups = [
            (st["present"], st["mean"], st["std"])
            for b in boots
            if (st := per_boot_stats[b][col])["present"] > 0 and st["mean"] is not None
        ]
        k = len(groups)
        total_n = sum(n for n, _, _ in groups)
        if k < 2 or total_n <= k:
            results.append({
                "column": col, "boots_present": k, "samples": total_n,
                "grand_mean": (sum(n * m for n, m, _ in groups) / total_n) if total_n else None,
                "between_std": None, "within_std": None, "f_ratio": None,
            })
            continue
        grand_mean = sum(n * m for n, m, _ in groups) / total_n
        ss_between = sum(n * (m - grand_mean) ** 2 for n, m, _ in groups)
        ss_within = sum((n - 1) * (s ** 2) for n, _, s in groups if n > 1 and s is not None)
        ms_between = ss_between / (k - 1)
        ms_within = ss_within / (total_n - k)
        between_std = math.sqrt(max(0.0, ms_between))
        within_std = math.sqrt(max(0.0, ms_within))
        f_ratio = (ms_between / ms_within) if ms_within > 0.0 else None
        results.append({
            "column": col,
            "boots_present": k,
            "samples": total_n,
            "grand_mean": grand_mean,
            "between_std": between_std,
            "within_std": within_std,
            "f_ratio": f_ratio,
        })
    results.sort(
        key=lambda item: (item["f_ratio"] is None, -(item["f_ratio"] if item["f_ratio"] is not None else 0.0), item["column"])
    )
    return {
        "window": {"since": since, "until": until},
        "boots": len(boots),
        "metrics": results,
    }


def analyze_trend(
    db: str | pathlib.Path,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    min_pairs: int = 3,
    columns: Sequence[str] | None = None,
) -> dict:
    """Estime la tendance linéaire par heure (`slope_per_hour`, `r_squared`) par métrique.

    Calculé en deux passes SQLite (O(1) mémoire Python). Utile pour repérer une
    fuite mémoire lente (`mem_used_mb` en MiB/h) ou un échauffement progressif.
    """
    if min_pairs < 2:
        raise ValueError("--min-pairs doit être >= 2")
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

        trends: list[dict] = []
        for col in selected:
            qc = quote_identifier(col)
            cond = _finite_condition(qc)
            n, t0, t1, mt, my = conn.execute(
                f"SELECT COUNT(CASE WHEN {cond} THEN 1 END),"
                f" MIN(CASE WHEN {cond} THEN s.ts END),"
                f" MAX(CASE WHEN {cond} THEN s.ts END),"
                f" AVG(CASE WHEN {cond} THEN s.ts END),"
                f" AVG(CASE WHEN {cond} THEN {qc} END)"
                f" FROM samples AS s{where}",
                params,
            ).fetchone()
            slope_h: float | None = None
            total_change: float | None = None
            r_sq: float | None = None
            span_h = ((t1 - t0) / 3_600_000.0) if (t0 is not None and t1 is not None) else None
            if n >= min_pairs and mt is not None and my is not None and t1 is not None and t0 is not None and t1 > t0:
                sxy, sxx, syy = conn.execute(
                    f"SELECT SUM(CASE WHEN {cond} THEN ((s.ts - ?) / 3600000.0) * ({qc} - ?) END),"
                    f" SUM(CASE WHEN {cond} THEN ((s.ts - ?) / 3600000.0) * ((s.ts - ?) / 3600000.0) END),"
                    f" SUM(CASE WHEN {cond} THEN ({qc} - ?) * ({qc} - ?) END)"
                    f" FROM samples AS s{where}",
                    [mt, my, mt, mt, my, my, *params],
                ).fetchone()
                if sxy is not None and sxx is not None and sxx > 0.0:
                    slope_h = sxy / sxx
                    total_change = slope_h * span_h
                    if syy is not None and syy > 0.0:
                        r = max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
                        r_sq = r * r
            trends.append({
                "column": col,
                "pairs": n,
                "span_hours": span_h,
                "slope_per_hour": slope_h,
                "total_change": total_change,
                "r_squared": r_sq,
            })
        trends.sort(
            key=lambda item: (
                item["r_squared"] is None,
                -(item["r_squared"] if item["r_squared"] is not None else 0.0),
                item["column"],
            )
        )

    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "min_pairs": min_pairs,
        "trends": trends,
    }
