"""Export ML avec ingénierie de features temporelles en streaming (zéro dépendance).

Calcule à la volée, sans fuite entre boots ni imputation des valeurs manquantes :
- variations instantanées (`_delta`) et taux par seconde (`_rate_s`) ;
- moyennes et écarts-types glissants (`_roll{N}_mean`, `_roll{N}_std`) ;
- décomposition binaire des flags NVML `gpu_throttle_mask`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import csv
from fractions import Fraction
import json
import math
import pathlib
import sqlite3
import sys
from typing import TextIO

from .analysis_core import _compute_numeric_stats, _is_finite_number, _select_columns
from .database import (
    has_label_boot_id, label_applies_sql, label_record, read_snapshot, resolve_boot_id,
    resolve_last_minutes, sample_filter_sql, starts_sample_segment, validate_time_range,
)
from .export import _output
from .storage import column_affinity, quote_identifier

#: Masques NVML officiels (nvmlClocksEventReason* / nvmlClocksThrottleReason*).
THROTTLE_FLAGS: tuple[tuple[str, int], ...] = (
    ("gpu_throttle_idle", 0x01),
    ("gpu_throttle_power_cap", 0x04),
    ("gpu_throttle_hw_slowdown", 0x08),
    ("gpu_throttle_sw_thermal", 0x20),
    ("gpu_throttle_hw_thermal", 0x40),
    ("gpu_throttle_hw_power_brake", 0x80),
)


def decode_throttle_mask(mask: float | int | None) -> dict[str, int | None]:
    """Décompose un bitmask NVML en indicateurs binaires explicites (0/1/None)."""
    if not _is_finite_number(mask) or mask < 0 or int(mask) != mask:
        return {name: None for name, _ in THROTTLE_FLAGS}
    bits = int(mask)
    return {name: int(bool(bits & flag)) for name, flag in THROTTLE_FLAGS}


_Moments = tuple[int, float, float]  # count, mean, sum of squared deviations
_RollingEntry = tuple[float | None, _Moments]
_EMPTY_MOMENTS: _Moments = (0, 0.0, 0.0)


class _RollingStats:
    """File à deux piles avec moments cumulés, en O(1) amorti par mesure."""

    def __init__(self, size: int):
        self.size = size
        self.incoming: list[_RollingEntry] = []
        self.outgoing: list[_RollingEntry] = []

    @staticmethod
    def _push(stack: list[_RollingEntry], value: float | None) -> None:
        moments = stack[-1][1] if stack else _EMPTY_MOMENTS
        if value is not None:
            count, mean, m2 = moments
            count += 1
            delta = value - mean
            mean += delta / count
            moments = count, mean, m2 + delta * (value - mean)
        stack.append((value, moments))

    def append(self, value: float | None) -> tuple[float | None, float | None]:
        if len(self.incoming) + len(self.outgoing) == self.size:
            if not self.outgoing:
                # Inverser la pile place la mesure la plus ancienne au sommet.
                while self.incoming:
                    old_value, _ = self.incoming.pop()
                    self._push(self.outgoing, old_value)
            self.outgoing.pop()
        self._push(self.incoming, value)

        n_right, mean_right, m2_right = self.incoming[-1][1]
        n_left, mean_left, m2_left = self.outgoing[-1][1] if self.outgoing else _EMPTY_MOMENTS
        count = n_left + n_right
        if count == 0:
            return None, None
        if n_left == 0:
            mean, m2 = mean_right, m2_right
        elif n_right == 0:
            mean, m2 = mean_left, m2_left
        else:
            # Fusion des moments sans soustraire la variance de la mesure évincée.
            delta = mean_right - mean_left
            mean = mean_left + delta * (n_right / count)
            m2 = m2_left + m2_right + delta * delta * (n_left * n_right / count)
        std = math.sqrt(max(0.0, m2 / (count - 1))) if count > 1 and math.isfinite(m2) else None
        return mean if math.isfinite(mean) else None, std


def _partition(value: int, train_end: int | float, val_end: int | float) -> str:
    if value < train_end:
        return "train"
    return "val" if value < val_end else "test"


def export_features(
    db: str | pathlib.Path,
    target: TextIO,
    *,
    fmt: str = "csv",
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    columns: Sequence[str] | None = None,
    exclude_columns: Sequence[str] | None = None,
    rolling: int | None = None,
    ema_alpha: float | None = None,
    per_boot_zscore: bool = False,
    deltas: bool = False,
    max_gap_ms: int | None = None,
    decode_throttle: bool = False,
    split_ratios: tuple[float, float, float] | None = None,
    split_by: str = "time",
    reset_on_split: bool = False,
) -> int:
    """Exporte mesures + features dérivées + labels en flux depuis un snapshot lecture seule."""
    if columns is not None and exclude_columns is not None:
        raise ValueError("--columns et --exclude-columns sont mutuellement exclusifs")
    if fmt not in ("csv", "jsonl"):
        raise ValueError(f"format non supporté: {fmt!r}")
    if rolling is not None and rolling < 2:
        raise ValueError("--rolling doit être >= 2")
    if ema_alpha is not None and (not math.isfinite(ema_alpha) or not 0 < ema_alpha <= 1):
        raise ValueError("--ema-alpha doit être dans ]0, 1]")
    if max_gap_ms is not None and max_gap_ms < 1:
        raise ValueError("--max-gap-ms doit être >= 1")
    if split_by not in ("time", "boot"):
        raise ValueError("--split-by doit valoir 'time' ou 'boot'")
    if split_by == "boot" and split_ratios is None:
        raise ValueError("--split-by boot nécessite --split-ratios")
    if reset_on_split and split_ratios is None:
        raise ValueError("--reset-on-split nécessite --split-ratios")
    if split_ratios is not None:
        if len(split_ratios) != 3 or any(not math.isfinite(r) or r < 0 for r in split_ratios):
            raise ValueError("--split-ratios attend 3 nombres finis >= 0 (train val test)")
        train_ratio, val_ratio, test_ratio = (Fraction(str(r)) for r in split_ratios)
        ratio_sum = train_ratio + val_ratio + test_ratio
        if ratio_sum <= 0:
            raise ValueError("la somme de --split-ratios doit être > 0")
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")

    with read_snapshot(db) as conn:
        fields = conn.execute("PRAGMA table_info(samples)").fetchall()
        available = [field[1] for field in fields]
        if not {"ts", "boot_id"} <= set(available):
            raise ValueError("la base ne contient pas de table samples compatible")
        primary = [field[1] for field in fields if field[5]]
        if len(primary) != 1:
            raise ValueError("la table samples doit avoir une clé primaire unique")

        numeric_cols = [
            field[1]
            for field in fields
            if field[1] not in ("sample_id", "ts", "boot_id") and column_affinity(field[2]) != "TEXT"
        ]
        selected_metrics = _select_columns(numeric_cols, columns, exclude_columns)

        meta_cols = [c for c in ("sample_id", "ts", "boot_id") if c in available]
        query_cols = [*meta_cols, *selected_metrics]
        key = f"s.{quote_identifier(primary[0])}"
        projection = ", ".join(f"s.{quote_identifier(c)}" for c in query_cols)

        train_end = val_end = math.inf
        boot_partitions: dict[str, str] = {}
        if split_ratios is not None and split_by == "boot":
            boots = conn.execute(
                f"SELECT s.boot_id FROM samples AS s{where} GROUP BY s.boot_id ORDER BY MIN(s.ts), s.boot_id",
                params,
            ).fetchall()
            train_size = math.ceil(len(boots) * train_ratio / ratio_sum)
            train_val_size = math.ceil(len(boots) * (train_ratio + val_ratio) / ratio_sum)
            positive_splits = sum(ratio > 0 for ratio in (train_ratio, val_ratio, test_ratio))
            if len(boots) >= positive_splits:
                # Réserve un boot à chaque partition demandée quand c'est possible.
                reserve_val = int(val_ratio > 0)
                reserve_test = int(test_ratio > 0)
                train_size = min(train_size, len(boots) - reserve_val - reserve_test)
                train_val_size = (
                    min(max(train_val_size, train_size + 1), len(boots) - reserve_test)
                    if val_ratio > 0 else train_size
                )
            boot_partitions = {
                boot: _partition(index, train_size, train_val_size) for index, (boot,) in enumerate(boots)
            }
        elif split_ratios is not None:
            total = conn.execute("SELECT COUNT(*) FROM samples AS s" + where, params).fetchone()[0]

            def cutoff(ratio: Fraction) -> int | float:
                # Deux mesures au même instant restent dans la même partition.
                boundary = conn.execute(
                    f"SELECT s.ts FROM samples AS s{where} ORDER BY s.ts LIMIT 1 OFFSET ?",
                    [*params, math.ceil(total * ratio / ratio_sum)],
                ).fetchone()
                return boundary[0] if boundary is not None else math.inf

            train_end = cutoff(train_ratio)
            val_end = cutoff(train_ratio + val_ratio)

        boot_norm: dict[str, dict[str, tuple[float | None, float | None]]] = {}
        if per_boot_zscore and selected_metrics:
            col_types = {field[1]: field[2] for field in fields}
            sel_pairs = [(col, col_types[col]) for col in selected_metrics]
            boot_rows = conn.execute(
                f"SELECT s.boot_id, COUNT(*) FROM samples AS s{where} GROUP BY s.boot_id", params,
            ).fetchall()
            for boot, count in boot_rows:
                boot_where, boot_params = sample_filter_sql(boot_id=boot, since=since, until=until, alias="s")
                stats = _compute_numeric_stats(conn, sel_pairs, count, boot_where, boot_params)
                boot_norm[boot] = {m["column"]: (m["mean"], m["std"]) for m in stats}

        scoped_labels = has_label_boot_id(conn)
        label_boot = "l.boot_id" if scoped_labels else "NULL"
        cursor = conn.execute(
            f"SELECT {key}, {projection}, l.id, l.ts_start, l.ts_end, l.label, l.notes, {label_boot}"
            " FROM samples AS s LEFT JOIN labels AS l"
            f" ON {label_applies_sql(boot_scoped=scoped_labels)}"
            + where + f" ORDER BY s.boot_id, {key}, l.id",
            params,
        )

        # Construire l'en-tête de sortie
        out_cols: list[str] = [*meta_cols]
        for col in selected_metrics:
            out_cols.append(col)
            if deltas:
                out_cols.append(f"{col}_delta")
                out_cols.append(f"{col}_rate_s")
            if rolling is not None:
                out_cols.append(f"{col}_roll{rolling}_mean")
                out_cols.append(f"{col}_roll{rolling}_std")
            if ema_alpha is not None:
                out_cols.append(f"{col}_ema")
            if per_boot_zscore:
                out_cols.append(f"{col}_z_boot")
        has_throttle = decode_throttle and "gpu_throttle_mask" in selected_metrics
        if has_throttle:
            out_cols.extend(name for name, _ in THROTTLE_FLAGS)
        if split_ratios is not None:
            out_cols.append("split")

        label_col = "labels_json" if fmt == "csv" else "labels"
        header = [*out_cols, label_col]
        collisions = sorted(name for name, count in Counter(header).items() if count > 1)
        if collisions:
            raise ValueError(f"noms de colonnes en conflit dans l'export: {', '.join(collisions)}")
        writer = csv.writer(target, lineterminator="\n") if fmt == "csv" else None
        if writer is not None:
            writer.writerow(header)

        idx_ts = query_cols.index("ts")
        idx_boot = query_cols.index("boot_id")
        metric_offset = len(meta_cols)

        # État dans l'ordre d'acquisition, réinitialisé aux frontières temporelles.
        previous: tuple[str, int] | None = None
        previous_partition: str | None = None
        prev_vals: dict[str, float | None] = {}
        windows: dict[str, _RollingStats] = {}
        ema_state: dict[str, float] = {}

        def emit_sample(values: tuple, labels: list[dict]) -> None:
            nonlocal previous, previous_partition, prev_vals, windows
            boot = values[idx_boot]
            ts = values[idx_ts]
            partition = None
            if split_ratios is not None:
                partition = boot_partitions[boot] if split_by == "boot" else _partition(ts, train_end, val_end)
            if starts_sample_segment(previous, boot, ts, max_gap_ms) or (
                reset_on_split and partition != previous_partition
            ):
                previous = None
                prev_vals = {}
                ema_state.clear()
                windows = {col: _RollingStats(rolling) for col in selected_metrics} if rolling else {}

            prev_ts = previous[1] if previous is not None else None
            dt_s = (ts - prev_ts) / 1000.0 if (prev_ts is not None and ts > prev_ts) else None
            row_out: list = list(values[:metric_offset])
            throttle_val = None
            for offset, col in enumerate(selected_metrics):
                raw = values[metric_offset + offset]
                val = raw if _is_finite_number(raw) else None
                if col == "gpu_throttle_mask":
                    throttle_val = val
                row_out.append(val)
                if deltas:
                    prev = prev_vals.get(col)
                    if val is None or prev is None:
                        delta, rate = None, None
                    else:
                        delta = val - prev
                        rate = (delta / dt_s) if dt_s is not None else None
                    row_out.append(delta if _is_finite_number(delta) else None)
                    row_out.append(rate if _is_finite_number(rate) else None)
                    prev_vals[col] = val
                if rolling is not None:
                    r_mean, r_std = windows[col].append(val)
                    row_out.append(r_mean)
                    row_out.append(r_std)
                if ema_alpha is not None:
                    ema = None
                    if val is not None:
                        previous_ema = ema_state.get(col)
                        ema = float(val) if previous_ema is None else ema_alpha * val + (1 - ema_alpha) * previous_ema
                        if _is_finite_number(ema):
                            ema_state[col] = ema
                        else:
                            ema = None
                    row_out.append(ema)
                if per_boot_zscore:
                    mean, std = boot_norm[boot][col]
                    z = None
                    if val is not None and mean is not None and std:
                        delta = val - mean
                        z = delta / std if math.isfinite(delta) else val / std - mean / std
                    row_out.append(z if _is_finite_number(z) else None)
            if has_throttle:
                decoded = decode_throttle_mask(throttle_val)
                row_out.extend(decoded[name] for name, _ in THROTTLE_FLAGS)
            if partition is not None:
                row_out.append(partition)
            previous = boot, ts
            previous_partition = partition

            if writer is not None:
                writer.writerow([*row_out, json.dumps(labels, ensure_ascii=False, separators=(",", ":"))])
            else:
                record = dict(zip(out_cols, row_out))
                record[label_col] = labels
                target.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")

        count = 0
        previous_pk = None
        sample_values: tuple = ()
        sample_labels: list[dict] = []
        width = 1 + len(query_cols)
        for row in cursor:
            if row[0] != previous_pk:
                if previous_pk is not None:
                    emit_sample(sample_values, sample_labels)
                    count += 1
                previous_pk = row[0]
                sample_values = row[1:width]
                sample_labels = []
            if row[width] is not None:
                sample_labels.append(label_record(row[width:]))
        if previous_pk is not None:
            emit_sample(sample_values, sample_labels)
            count += 1
        return count


def main(argv: Sequence[str] | None = None, *, prog: str | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Exporter un dataset AAD enrichi de features temporelles"
    )
    parser.add_argument("--db", default="data/metrics.db", help="base SQLite existante")
    parser.add_argument("--output", default="-", help="nouveau fichier de sortie, ou - pour stdout")
    parser.add_argument("--format", choices=("csv", "jsonl"), default="csv", help="format (défaut : csv)")
    parser.add_argument("--boot", dest="boot_id", help="limiter à un boot_id")
    parser.add_argument("--latest-boot", action="store_true", help="limiter au boot le plus récent")
    parser.add_argument("--since", type=int, help="epoch ms inclusif")
    parser.add_argument("--until", type=int, help="epoch ms exclusif")
    parser.add_argument("--last-minutes", type=float, help="limiter aux N dernières minutes")
    parser.add_argument("--columns", nargs="+", help="métriques numériques à inclure")
    parser.add_argument("--exclude-columns", nargs="+", help="métriques numériques à exclure")
    parser.add_argument("--rolling", type=int, help="taille de fenêtre glissante (moyenne + écart-type)")
    parser.add_argument("--ema-alpha", type=float, help="facteur de lissage EMA dans ]0, 1] (<col>_ema par boot)")
    parser.add_argument("--per-boot-zscore", action="store_true", help="normaliser les métriques par boot (<col>_z_boot)")
    parser.add_argument("--deltas", action="store_true", help="ajouter delta et vitesse par seconde")
    parser.add_argument("--max-gap-ms", type=int, help="réinitialiser les features temporelles après un écart en ms")
    parser.add_argument("--decode-throttle", action="store_true",
                        help="décomposer gpu_throttle_mask en flags binaires NVML")
    parser.add_argument("--split-ratios", nargs=3, type=float, metavar=("TRAIN", "VAL", "TEST"),
                        help="ajouter une partition train/val/test")
    parser.add_argument("--split-by", choices=("time", "boot"), default="time",
                        help="répartir par horodatage ou par boot complet (défaut : time)")
    parser.add_argument("--reset-on-split", action="store_true",
                        help="réinitialiser les features temporelles à chaque changement de partition")
    args = parser.parse_args(argv)
    try:
        boot_id = resolve_boot_id(args.db, boot_id=args.boot_id, latest_boot=args.latest_boot)
        since, until = resolve_last_minutes(args.last_minutes, args.since, args.until)
        with _output(args.output) as target:
            count = export_features(
                args.db, target, fmt=args.format, boot_id=boot_id,
                since=since, until=until, columns=args.columns,
                exclude_columns=args.exclude_columns,
                rolling=args.rolling, deltas=args.deltas, max_gap_ms=args.max_gap_ms,
                ema_alpha=args.ema_alpha, per_boot_zscore=args.per_boot_zscore, decode_throttle=args.decode_throttle,
                split_ratios=tuple(args.split_ratios) if args.split_ratios else None,
                split_by=args.split_by, reset_on_split=args.reset_on_split,
            )
            target.flush()
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(f"export de features impossible: {exc}")
    print(f"{count} mesure(s) enrichie(s) exportée(s)", file=sys.stderr)


if __name__ == "__main__":
    main()
