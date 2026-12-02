"""Persistance, inspection et métriques d'évaluation du détecteur AAD.

Extrait de `collector/detector.py` pour garder chaque module concis et lisible ;
toutes les symboles publics restent ré-exportés par `collector.detector`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import pathlib

from .analysis_core import _f1_metrics, _finite_condition, _is_finite_number, _numeric_metrics, _roc_pr_auc
from .database import read_snapshot, sample_filter_sql, validate_time_range
from .export import _output, _read_json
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


def load_baseline_model(
    path: str | pathlib.Path,
) -> tuple[dict, list[FeatureBaseline], dict[str, list[FeatureBaseline]]]:
    """Charge et valide un modèle de référence JSON."""
    raw = _read_json(path)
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
