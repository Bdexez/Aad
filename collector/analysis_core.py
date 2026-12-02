"""Primitives partagées d'agrégation SQLite et de statistiques descriptives.

Extraites de `collector/analyze.py` pour être réutilisées proprement par les
modules d'analyse, de détection d'anomalies et de rapport HTML.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import math
import sqlite3
import sys
from typing import TypeGuard

from .database import _label_exists_clause, expand_timestamp_bounds, has_label_boot_id, label_applies_sql
from .storage import column_affinity, quote_identifier

_META_COLUMNS = frozenset({"sample_id", "ts", "boot_id"})
#: Facteur de cohérence normale pour le z-score modifié d'Iglewicz & Hoaglin.
_MAD_SCALE = 0.6744897501960817
# Les agrégats utilisent jusqu'à quatre colonnes et six paramètres par métrique.
_STATS_BATCH_SIZE = 128


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    try:
        return isinstance(value, (int, float)) and math.isfinite(value)
    except OverflowError:
        return False


def _finite_condition(quoted_column: str) -> str:
    limit = sys.float_info.max
    return f"{quoted_column} BETWEEN {-limit} AND {limit}"


def _finite_sql(quoted_column: str) -> str:
    return f"CASE WHEN {_finite_condition(quoted_column)} THEN {quoted_column} END"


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


def _percentage(part: int, total: int) -> float | None:
    return part / total * 100.0 if total else None


def _quantile(sorted_values: Sequence[int | float], q: float) -> float | None:
    """Quantile par interpolation linéaire (méthode R7, identique à numpy/pandas)."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    lower, upper = sorted_values[lo], sorted_values[hi]
    fraction = pos - lo
    span = upper - lower
    if lower < 0 < upper and math.isinf(span):
        return lower * (1 - fraction) + upper * fraction
    return lower + span * fraction


def _numeric_metrics(conn: sqlite3.Connection) -> tuple[list[tuple[str, str]], str]:
    fields = conn.execute("PRAGMA table_info(samples)").fetchall()
    names = {field[1] for field in fields}
    if not {"ts", "boot_id"} <= names:
        raise ValueError("la base ne contient pas de table samples compatible")
    order_col = "sample_id" if "sample_id" in names else "ts"
    metrics = [
        (field[1], field[2])
        for field in fields
        if field[1] not in _META_COLUMNS and column_affinity(field[2]) != "TEXT"
    ]
    return metrics, order_col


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


def _scaled_numeric_stats(
    conn: sqlite3.Connection,
    expression: str,
    where: str,
    params: Sequence[str | int],
    present: int,
    magnitude: float,
) -> tuple[float, float | None]:
    """Recalcule à une échelle bornée quand les agrégats bruts dépassent la précision flottante."""
    scaled = f"({expression} / ?)"
    source = " FROM samples AS s" + where
    (mean,) = conn.execute(f"SELECT AVG({scaled})" + source, [magnitude, *params]).fetchone()
    delta = f"({scaled} - ?)"
    (sum_sq,) = conn.execute(
        f"SELECT SUM({delta} * {delta})" + source,
        [magnitude, mean, magnitude, mean, *params],
    ).fetchone()
    mean = magnitude * max(-1.0, min(1.0, mean))
    std = magnitude * math.sqrt(sum_sq / (present - 1))
    return mean, std if math.isfinite(std) else None


def _compute_numeric_stats(
    conn: sqlite3.Connection,
    metrics: list[tuple[str, str]],
    total_samples: int,
    where: str,
    params: Sequence[str | int],
) -> list[dict]:
    """Agrège les métriques par lot, avec une mémoire indépendante du nombre de mesures."""
    result = []
    for start in range(0, len(metrics), _STATS_BATCH_SIZE):
        batch = metrics[start:start + _STATS_BATCH_SIZE]
        result.extend(_compute_numeric_stats_batch(conn, batch, total_samples, where, params))
    return result


def _compute_numeric_stats_batch(
    conn: sqlite3.Connection,
    metrics: list[tuple[str, str]],
    total_samples: int,
    where: str,
    params: Sequence[str | int],
) -> list[dict]:
    def aggregates(expressions: Sequence[str]) -> tuple:
        parts = [f"COUNT({expr}), MIN({expr}), MAX({expr}), AVG({expr})" for expr in expressions]
        return conn.execute("SELECT " + ", ".join(parts) + " FROM samples AS s" + where, params).fetchone()

    expressions = [quote_identifier(name) for name, _ in metrics]
    raw = aggregates(expressions)
    invalid_columns = [
        idx for idx in range(len(metrics))
        if raw[idx * 4] and not all(_is_finite_number(v) for v in raw[idx * 4 + 1 : idx * 4 + 3])
    ]
    row = raw
    if invalid_columns:
        for idx in invalid_columns:
            expressions[idx] = _finite_sql(expressions[idx])
        row = aggregates(expressions)

    pass1: list[tuple[str, str, int, float | None, float | None, float | None]] = []
    var_exprs: list[str] = []
    var_params: list[float] = []
    var_indices: list[int] = []
    for idx, (name, coltype) in enumerate(metrics):
        present, minimum, maximum, mean = row[idx * 4 : (idx + 1) * 4]
        mean = mean if _is_finite_number(mean) else None
        pass1.append((name, coltype, present, minimum, maximum, mean))
        if present > 1 and mean is not None:
            expr = expressions[idx]
            var_exprs.append(f"SUM(({expr} - ?) * ({expr} - ?))")
            var_params.extend((mean, mean))
            var_indices.append(idx)

    stds: dict[int, float] = {}
    if var_exprs:
        sq_row = conn.execute(
            "SELECT " + ", ".join(var_exprs) + " FROM samples AS s" + where,
            [*var_params, *params],
        ).fetchone()
        for idx, sum_sq in zip(var_indices, sq_row):
            _, _, present, minimum, maximum, _ = pass1[idx]
            if minimum == maximum:
                stds[idx] = 0.0
            elif _is_finite_number(sum_sq) and sum_sq >= sys.float_info.min:
                stds[idx] = math.sqrt(sum_sq) / math.sqrt(present - 1)

    result = []
    for idx, (name, coltype, present, minimum, maximum, mean) in enumerate(pass1):
        std = stds.get(idx)
        if present > 1 and std is None:
            magnitude = float(max(abs(minimum), abs(maximum)))
            mean, std = _scaled_numeric_stats(conn, expressions[idx], where, params, present, magnitude)
        result.append({
            "column": name,
            "type": coltype,
            "present": present,
            "invalid": raw[idx * 4] - present,
            "missing": total_samples - present,
            "coverage_pct": _percentage(present, total_samples),
            "min": minimum,
            "max": maximum,
            "mean": mean,
            "std": std,
            "is_constant": present > 0 and minimum == maximum,
        })
    return result


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Calcule les rangs moyens (gestion exacte des ex-aequo) pour Spearman."""
    n = len(values)
    order = sorted(range(n), key=values.__getitem__)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = (i + j - 1) / 2.0 + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def _pearson_from_sums(sxy: float | None, sxx: float | None, syy: float | None) -> float | None:
    if not (_is_finite_number(sxy) and _is_finite_number(sxx) and _is_finite_number(syy)):
        return None
    if sxx <= 0.0 or syy <= 0.0:
        return None
    product = sxx * syy
    if 0 < product < math.inf:
        coefficient = sxy / math.sqrt(product)
    else:
        coefficient = (sxy / math.sqrt(sxx)) / math.sqrt(syy)
    return max(-1.0, min(1.0, coefficient))


def _pearson_lists(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Corrélation de Pearson en mémoire sur deux séquences finies de même taille."""
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) * (x - mx) for x in xs)
    syy = sum((y - my) * (y - my) for y in ys)
    return _pearson_from_sums(sxy, sxx, syy)


@dataclass(slots=True)
class _OnlineCovariance:
    """Moments centrés mis à jour en une passe avec la méthode de Welford."""

    pairs: int = 0
    mean_x: float = 0.0
    mean_y: float = 0.0
    sxy: float = 0.0
    sxx: float = 0.0
    syy: float = 0.0

    def add(self, x: float, y: float) -> None:
        self.pairs += 1
        dx = x - self.mean_x
        dy = y - self.mean_y
        self.mean_x += dx / self.pairs
        self.mean_y += dy / self.pairs
        self.sxy += dx * (y - self.mean_y)
        self.sxx += dx * (x - self.mean_x)
        self.syy += dy * (y - self.mean_y)

    def correlation(self) -> float | None:
        return _pearson_from_sums(self.sxy, self.sxx, self.syy)


def _spearman_lists(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Corrélation de rang de Spearman (Pearson sur les rangs moyens)."""
    if len(xs) < 2:
        return None
    return _pearson_lists(_average_ranks(xs), _average_ranks(ys))


def _fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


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


def _score_coverage(samples: int, scored: int, anomalous: int) -> dict:
    return {
        "samples": samples,
        "scored_samples": scored,
        "unscored_samples": samples - scored,
        "anomalous_samples": anomalous,
        "alert_rate": anomalous / scored if scored else None,
    }


def _sample_confusion(counts: Counter[tuple[int, int | None]]) -> dict:
    tp, fp, fn, tn = counts[1, 1], counts[0, 1], counts[1, 0], counts[0, 0]
    unscored_positives, unscored_negatives = counts[1, None], counts[0, None]
    return {
        "unscored_positives": unscored_positives,
        **_f1_metrics(tp, fp, fn + unscored_positives, tn + unscored_negatives),
        "scored_only": _f1_metrics(tp, fp, fn, tn),
    }


def _episode_metrics(
    conn: sqlite3.Connection,
    *,
    eval_label: str,
    negative_label: str | None,
    target_where: str,
    target_params: Sequence,
    order_column: str,
    positive_runs: Sequence[tuple[str, int, int]],
    detected_episodes: int,
    evaluated_episodes: int,
) -> dict:
    """Compte les fenêtres annotées couvertes par des mesures effectives de la cible."""
    scoped = has_label_boot_id(conn)
    gt_scope = (target_where + " AND ") if target_where else " WHERE "
    gt_query = (
        "SELECT gt.id FROM labels AS gt WHERE gt.label = ?"
        f" AND EXISTS (SELECT 1 FROM samples AS s{gt_scope}{label_applies_sql('gt', boot_scoped=scoped)}"
    )
    gt_params = [eval_label, *target_params]
    if negative_label is not None:
        clause, params = _label_exists_clause(negative_label, boot_scoped=scoped)
        gt_query += " AND NOT " + clause
        gt_params.extend(params)
    gt_windows = sum(1 for _ in conn.execute(gt_query + ")", gt_params))
    run_scope = f" AND s.boot_id = ? AND s.{quote_identifier(order_column)} BETWEEN ? AND ?)"
    matched_gt: set[int] = set()
    for run in positive_runs:
        matched_gt.update(row[0] for row in conn.execute(gt_query + run_scope, [*gt_params, *run]))
    matched_episodes = len(positive_runs)
    precision = matched_episodes / evaluated_episodes if evaluated_episodes else None
    recall = len(matched_gt) / gt_windows if gt_windows else None
    f1 = 0.0 if evaluated_episodes or gt_windows else None
    if precision and recall:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "gt_windows": gt_windows,
        "detected_episodes": detected_episodes,
        "evaluated_episodes": evaluated_episodes,
        "matched_gt_windows": len(matched_gt),
        "matched_episodes": matched_episodes,
        "episode_precision": precision,
        "episode_recall": recall,
        "episode_f1": f1,
    }


def _attach_episode_events(conn: sqlite3.Connection, episodes: Sequence[dict], margin_ms: int) -> None:
    if not episodes:
        return
    columns = {row[1] for row in conn.execute("PRAGMA table_info(events)")}
    boot_filter = " AND (boot_id = ? OR boot_id IS NULL)" if "boot_id" in columns else ""
    fields = ("ts", "source", "kind", "severity", "message")
    for episode in episodes:
        episode["events"] = []
        if not columns:
            continue
        params = list(expand_timestamp_bounds(episode["ts_start"], episode["ts_end"], margin_ms))
        if boot_filter:
            params.append(episode["boot_id"])
        cursor = conn.execute(
            f"SELECT {', '.join(fields)} FROM events WHERE ts BETWEEN ? AND ?{boot_filter} ORDER BY ts, id",
            params,
        )
        episode["events"] = [dict(zip(fields, row)) for row in cursor]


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
