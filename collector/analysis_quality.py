"""Diagnostics de qualité de données, bornes physiques et dictionnaire de schéma.

Extrait de `collector/analyze.py` pour garder chaque module concis et lisible ;
toutes les fonctions publiques restent ré-exportées par `collector.analyze`.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import pathlib
import re

from .analysis_core import (
    _META_COLUMNS,
    _compute_numeric_stats,
    _numeric_metrics,
    _percentage,
)
from .database import read_snapshot, sample_filter_sql, validate_time_range
from .storage import quote_identifier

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


def audit_labels(
    db: str | pathlib.Path,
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
    with read_snapshot(db) as conn:
        _numeric_metrics(conn)  # valide la présence de samples
        rows = conn.execute(
            "SELECT id, ts_start, ts_end, label, notes FROM labels ORDER BY ts_start, id"
        ).fetchall()
        windows = [
            {"id": r[0], "ts_start": r[1], "ts_end": r[2], "label": r[3], "notes": r[4]}
            for r in rows
        ]
        empty_windows = [w for w in windows if w["ts_end"] is not None and w["ts_end"] <= w["ts_start"]]
        open_windows = [w for w in windows if w["ts_end"] is None]
        non_empty = [w for w in windows if w["ts_end"] is None or w["ts_end"] > w["ts_start"]]

        sampleless_windows = []
        for w in non_empty:
            if w["ts_end"] is None:
                count = conn.execute(
                    f"SELECT COUNT(*) FROM samples AS s{prefix}s.ts >= ?",
                    [*params, w["ts_start"]],
                ).fetchone()[0]
            else:
                count = conn.execute(
                    f"SELECT COUNT(*) FROM samples AS s{prefix}s.ts >= ? AND s.ts < ?",
                    [*params, w["ts_start"], w["ts_end"]],
                ).fetchone()[0]
            if count == 0:
                sampleless_windows.append(w)

        overlaps = []
        for i, a in enumerate(non_empty):
            for b in non_empty[i + 1 :]:
                if a["ts_end"] is not None and b["ts_start"] >= a["ts_end"]:
                    break  # trié par ts_start : aucun suivant ne peut chevaucher a
                if b["ts_end"] is not None and a["ts_start"] >= b["ts_end"]:
                    continue
                ov_start = max(a["ts_start"], b["ts_start"])
                if a["ts_end"] is None:
                    ov_end = b["ts_end"]
                elif b["ts_end"] is None:
                    ov_end = a["ts_end"]
                else:
                    ov_end = min(a["ts_end"], b["ts_end"])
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
            + "(SELECT COUNT(DISTINCT l.label) FROM labels AS l"
            " WHERE l.ts_start <= s.ts AND (l.ts_end IS NULL OR s.ts < l.ts_end)) > 1",
            params,
        ).fetchone()[0]

        distinct_boots = conn.execute(
            "SELECT COUNT(DISTINCT s.boot_id) FROM samples AS s" + where, params
        ).fetchone()[0]
        boot_rows = conn.execute(
            "SELECT l.label, s.boot_id, COUNT(DISTINCT s.rowid)"
            " FROM labels AS l JOIN samples AS s"
            " ON l.ts_start <= s.ts AND (l.ts_end IS NULL OR s.ts < l.ts_end)"
            + where
            + " GROUP BY l.label, s.boot_id ORDER BY l.label, s.boot_id",
            params,
        ).fetchall()
        label_boot_coverage: dict[str, dict[str, int]] = {}
        for lbl, b_id, cnt in boot_rows:
            label_boot_coverage.setdefault(lbl, {})[b_id] = cnt
        single_boot_labels = (
            sorted(lbl for lbl, bmap in label_boot_coverage.items() if len(bmap) == 1)
            if distinct_boots >= 2
            else []
        )

    return {
        "boot_id": boot_id,
        "window": {"since": since, "until": until},
        "total_windows": len(windows),
        "empty_windows": empty_windows,
        "open_windows": open_windows,
        "sampleless_windows": sampleless_windows,
        "overlaps": overlaps,
        "cross_label_overlap_samples": cross_label_overlap_samples,
        "label_boot_coverage": label_boot_coverage,
        "single_boot_labels": single_boot_labels,
    }


def check_physical_bounds(
    db: str | pathlib.Path,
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
        if checked:
            exprs = []
            query_params: list[float] = []
            for col, lo, hi, _ in checked:
                qc = quote_identifier(col)
                if lo is not None:
                    exprs.append(f"COUNT(CASE WHEN {qc} < ? THEN 1 END)")
                    query_params.append(lo)
                else:
                    exprs.append("0")
                if hi is not None:
                    exprs.append(f"COUNT(CASE WHEN {qc} > ? THEN 1 END)")
                    query_params.append(hi)
                else:
                    exprs.append("0")
                exprs.append(f"MIN({qc})")
                exprs.append(f"MAX({qc})")
            row = conn.execute(
                "SELECT " + ", ".join(exprs) + " FROM samples AS s" + where,
                [*query_params, *params],
            ).fetchone()
            for idx, (col, lo, hi, unit) in enumerate(checked):
                below, above, minimum, maximum = row[idx * 4 : (idx + 1) * 4]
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

    Réinitialise le suivi à chaque changement de `boot_id` ou de valeur `NULL`.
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
            state: list[list] = [[None, 0, None, None] for _ in selected]
            agg: list[list] = [[0, 0, 0, None, None, None, None] for _ in selected]
            current_boot: str | None = None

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
                if boot != current_boot:
                    if current_boot is not None:
                        for i in range(len(selected)):
                            flush_col(i, current_boot)
                    current_boot = boot
                for i, val in enumerate(row[2:]):
                    if val is None:
                        flush_col(i, current_boot)
                        continue
                    cur_val, cur_len, cur_start, _ = state[i]
                    if cur_len > 0 and val == cur_val:
                        state[i][1] = cur_len + 1
                        state[i][3] = ts
                    else:
                        flush_col(i, current_boot)
                        state[i] = [val, 1, ts, ts]
            if current_boot is not None:
                for i in range(len(selected)):
                    flush_col(i, current_boot)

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


def detect_missing_blocks(
    db: str | pathlib.Path,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    min_run: int = 5,
    columns: Sequence[str] | None = None,
) -> dict:
    """Détecte les coupures contiguës de valeurs NULL par métrique numérique et par boot.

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
            state: list[list] = [[0, None, None] for _ in selected]
            agg: list[list] = [[0, 0, 0, None, None, None] for _ in selected]
            current_boot: str | None = None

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
                if boot != current_boot:
                    if current_boot is not None:
                        for i in range(len(selected)):
                            flush_col(i, current_boot)
                    current_boot = boot
                for i, val in enumerate(row[2:]):
                    if val is None:
                        if state[i][0] == 0:
                            state[i] = [1, ts, ts]
                        else:
                            state[i][0] += 1
                            state[i][2] = ts
                    else:
                        flush_col(i, current_boot)
            if current_boot is not None:
                for i in range(len(selected)):
                    flush_col(i, current_boot)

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
        if selected:
            p1_exprs = []
            for col in selected:
                qc = quote_identifier(col)
                p1_exprs.append(f"COUNT({qc}), MIN({qc}), MAX({qc})")
            p1_row = conn.execute(
                "SELECT " + ", ".join(p1_exprs) + " FROM samples AS s" + where, params
            ).fetchone()

            non_const: list[tuple[str, int, float, float]] = []
            p2_exprs = []
            p2_params: list[float] = []
            for idx, col in enumerate(selected):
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
            if f[1] not in _META_COLUMNS and (f[2] or "").upper() != "TEXT"
        ]
        num_stats = {m["column"]: m for m in _compute_numeric_stats(conn, numeric_cols, total, where, params)}
        text_cols = [f[1] for f in fields if f[1] not in _META_COLUMNS and (f[2] or "").upper() == "TEXT"]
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
