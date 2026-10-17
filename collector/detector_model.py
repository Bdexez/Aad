"""Persistance, inspection et métriques d'évaluation du détecteur AAD.

Extrait de `collector/detector.py` pour garder chaque module concis et lisible ;
toutes les symboles publics restent ré-exportés par `collector.detector`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
import pathlib

from .analysis_core import _numeric_metrics
from .database import read_snapshot, sample_filter_sql, validate_time_range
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
        or not isinstance(center, (int, float)) or not math.isfinite(center)
        or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0
        or method not in ("mad", "std")
        or not isinstance(present, int) or present < 0
        or (intercept is not None and (not isinstance(intercept, (int, float)) or not math.isfinite(intercept)))
        or not isinstance(slope, (int, float)) or not math.isfinite(slope)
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
    stream = target.open("x", encoding="utf-8")
    try:
        with stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return target


def load_baseline_model(
    path: str | pathlib.Path,
) -> tuple[dict, list[FeatureBaseline], dict[str, list[FeatureBaseline]]]:
    """Charge et valide un modèle de référence JSON."""
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("version") != 1:
        raise ValueError("modèle de référence invalide ou version non supportée")
    items = raw.get("features")
    if not isinstance(items, list) or not items:
        raise ValueError("le modèle ne contient aucune métrique")
    features = [_deserialize_feature(item) for item in items]
    grouped: dict[str, list[FeatureBaseline]] = {}
    raw_grouped = raw.get("grouped_features")
    if isinstance(raw_grouped, dict):
        for k, v in raw_grouped.items():
            if not isinstance(k, str) or not isinstance(v, list):
                raise ValueError("grouped_features invalide dans le modèle")
            grouped[k] = [_deserialize_feature(item) for item in v]
    meta = raw.get("baseline") if isinstance(raw.get("baseline"), dict) else {}
    return meta, features, grouped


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
        "control_for": control_for,
        "control_for_present": control_ok,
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


def diff_models(model_a: str | pathlib.Path, model_b: str | pathlib.Path) -> dict:
    """Compare deux modèles de référence sauvegardés (ex. avant vs après entretien).

    Calcule pour chaque métrique commune la dérive du centre (`delta_center`,
    `z_shift = (center_b - center_a) / scale_a`) et le ratio d'échelle
    (`scale_ratio = scale_b / scale_a`), triés par `|z_shift|` décroissant.
    """
    meta_a, feats_a, _ = load_baseline_model(model_a)
    meta_b, feats_b, _ = load_baseline_model(model_b)
    map_a = {f.column: f for f in feats_a}
    map_b = {f.column: f for f in feats_b}
    shared = sorted(set(map_a) & set(map_b))
    added = sorted(set(map_b) - set(map_a))
    removed = sorted(set(map_a) - set(map_b))

    diffs: list[dict] = []
    for col in shared:
        fa, fb = map_a[col], map_b[col]
        delta = fb.center - fa.center
        z_shift = delta / fa.scale if fa.scale > 0.0 else None
        scale_ratio = fb.scale / fa.scale if fa.scale > 0.0 else None
        diffs.append({
            "column": col,
            "center_a": fa.center,
            "scale_a": fa.scale,
            "center_b": fb.center,
            "scale_b": fb.scale,
            "delta_center": delta,
            "z_shift": z_shift,
            "scale_ratio": scale_ratio,
        })
    diffs.sort(
        key=lambda d: (d["z_shift"] is None, -(abs(d["z_shift"]) if d["z_shift"] is not None else 0.0), d["column"])
    )
    return {
        "model_a": str(model_a),
        "model_b": str(model_b),
        "baseline_a": meta_a,
        "baseline_b": meta_b,
        "added_features": added,
        "removed_features": removed,
        "metrics": diffs,
    }


def _directional_mag(z: float, direction: str) -> float:
    if direction == "high":
        return z if z > 0.0 else 0.0
    if direction == "low":
        return -z if z < 0.0 else 0.0
    return abs(z)


def _f1_metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = None
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
    }


def _roc_pr_auc(scored: Sequence[tuple[float, bool]]) -> tuple[float | None, float | None]:
    """Calcule ROC-AUC (avec rangs moyens sur ex-aequo) et PR-AUC (Average Precision)."""
    n_pos = sum(1 for _, pos in scored if pos)
    n_neg = len(scored) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None, None

    asc = sorted(scored, key=lambda item: item[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(asc)
    while i < n:
        j = i + 1
        while j < n and asc[j][0] == asc[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        pos_in_tie = sum(1 for k in range(i, j) if asc[k][1])
        rank_sum_pos += pos_in_tie * avg_rank
        i = j
    roc_auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    desc = sorted(scored, key=lambda item: -item[0])
    tp_cum = 0
    ap_sum = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and desc[j][0] == desc[i][0]:
            j += 1
        pos_in_tie = sum(1 for k in range(i, j) if desc[k][1])
        if pos_in_tie:
            tp_cum += pos_in_tie
            precision_at_j = tp_cum / j
            ap_sum += precision_at_j * pos_in_tie
        i = j
    pr_auc = ap_sum / n_pos
    return max(0.0, min(1.0, roc_auc)), max(0.0, min(1.0, pr_auc))


def _evaluate_scores_at_threshold(
    scored: Sequence[tuple[str, float | None, bool]],
    threshold: float,
    min_samples: int,
) -> dict:
    tp = fp = fn = tn = 0
    episodes = 0
    run_boot: str | None = None
    run_len = 0
    run_pos = 0

    def flush() -> None:
        nonlocal tp, fp, fn, tn, episodes, run_boot, run_len, run_pos
        if run_len == 0:
            return
        if run_len >= min_samples:
            episodes += 1
            tp += run_pos
            fp += run_len - run_pos
        else:
            fn += run_pos
            tn += run_len - run_pos
        run_boot = None
        run_len = 0
        run_pos = 0

    for boot, max_abs, is_pos in scored:
        if run_len > 0 and boot != run_boot:
            flush()
        if max_abs is not None and max_abs >= threshold:
            run_boot = boot
            run_len += 1
            if is_pos:
                run_pos += 1
        else:
            flush()
            if is_pos:
                fn += 1
            else:
                tn += 1
    flush()
    return {"threshold": threshold, "episodes": episodes, **_f1_metrics(tp, fp, fn, tn)}
