"""Rapport de complétude du dataset, sans modifier ni migrer la base."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import pathlib
import sqlite3

from .database import (
    SnapshotSource, has_event_boot_id, has_label_boot_id, label_applies_sql, read_snapshot, resolve_boot_id, resolve_last_minutes,
    sample_filter_sql, validate_time_range,
)
from .storage import quote_identifier


def _percentage(part: int, total: int) -> float | None:
    return part / total * 100 if total else None


def dataset_report(
    db: SnapshotSource,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
) -> dict:
    """Compte les valeurs présentes, les annotations et les événements.

    Les agrégations restent dans SQLite : aucune série de mesures n'est
    chargée en mémoire Python. La complétude ne préjuge pas de la validité
    physique d'une mesure, et aucune vérité terrain n'est inférée.
    Les bornes temporelles sont inclusives/exclusives, comme pour l'export.
    `boot_id` limite les mesures et les événements de provenance connue.
    Les annotations globales et événements historiques sont bornés par le temps.
    """
    validate_time_range(since, until)
    time_filters = []
    label_filters = []
    time_params: list[int] = []
    for value, condition, label_condition in (
        (since, "ts >= ?", "(ts_end IS NULL OR ts_end > ?)"),
        (until, "ts < ?", "ts_start < ?"),
    ):
        if value is not None:
            time_filters.append(condition)
            label_filters.append(label_condition)
            time_params.append(value)
    sample_where, sample_params = sample_filter_sql(boot_id=boot_id, since=since, until=until)
    # Une fenêtre vide ne peut pas intersecter la période demandée. Sans
    # filtre, le rapport conserve le décompte de tous les labels enregistrés.
    label_where = (" WHERE (ts_end IS NULL OR ts_start < ts_end) AND "
                   + " AND ".join(label_filters)) if label_filters else ""
    with read_snapshot(db) as conn:
        scoped_labels = has_label_boot_id(conn)
        fields = conn.execute("PRAGMA table_info(samples)").fetchall()
        if not {"ts", "boot_id"} <= {field[1] for field in fields}:
            raise ValueError("la base ne contient pas de table samples compatible")
        metrics = [field for field in fields if field[1] not in ("sample_id", "ts", "boot_id")]
        count, first, last, labelled = conn.execute(
            "SELECT COUNT(*), MIN(s.ts), MAX(s.ts), COALESCE(SUM(EXISTS("
            f" SELECT 1 FROM labels AS l WHERE {label_applies_sql(boot_scoped=scoped_labels)})), 0)"
            " FROM samples AS s" + sample_where,
            sample_params,
        ).fetchone()
        counts = ()
        if metrics:
            counts = conn.execute(
                "SELECT " + ", ".join(f"COUNT({quote_identifier(field[1])})" for field in metrics)
                + " FROM samples" + sample_where,
                sample_params,
            ).fetchone()
        boots = conn.execute(
            "SELECT boot_id, COUNT(*), MIN(ts), MAX(ts), COUNT(*) - COUNT(DISTINCT ts)"
            " FROM samples" + sample_where + " GROUP BY boot_id ORDER BY boot_id",
            sample_params,
        ).fetchall()
        label_params: list[int | str] = list(time_params)
        if boot_id is not None and scoped_labels:
            label_where += (" AND " if label_where else " WHERE ") + "(boot_id = ? OR boot_id IS NULL)"
            label_params.append(boot_id)
        total_labels, open_labels = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(ts_end IS NULL), 0) FROM labels" + label_where,
            label_params,
        ).fetchone()
        event_params: list[int | str] = list(time_params)
        if boot_id is not None and has_event_boot_id(conn):
            time_filters.append("(boot_id = ? OR boot_id IS NULL)")
            event_params.append(boot_id)
        event_where = " WHERE " + " AND ".join(time_filters) if time_filters else ""
        events = conn.execute(
            "SELECT source, kind, severity, COUNT(*) FROM events" + event_where
            + " GROUP BY source, kind, severity ORDER BY source, kind, severity",
            event_params,
        ).fetchall()
        return {
            "boot_id": boot_id,
            "window": {"since": since, "until": until},
            "samples": {"count": count, "first_ts": first, "last_ts": last,
                        "labelled": labelled, "labelled_pct": _percentage(labelled, count)},
            "boots": [{"boot_id": boot, "samples": n, "first_ts": start,
                       "last_ts": end, "duplicate_timestamps": duplicates}
                      for boot, n, start, end, duplicates in boots],
            "metrics": [{"column": field[1], "type": field[2], "present": present,
                         "missing": count - present, "coverage_pct": _percentage(present, count)}
                        for field, present in zip(metrics, counts)],
            "labels": {"total": total_labels, "open": open_labels},
            "events": [{"source": source, "kind": kind, "severity": severity, "count": n}
                       for source, kind, severity, n in events],
        }


def main(argv: Sequence[str] | None = None, *, prog: str | None = None) -> None:
    parser = argparse.ArgumentParser(prog=prog, description="État et complétude du dataset AAD")
    parser.add_argument("--db", default="data/metrics.db", help="base SQLite existante")
    parser.add_argument("--json", action="store_true", help="rapport JSON pour les scripts")
    parser.add_argument("--boot", dest="boot_id", help="limiter les mesures à un boot_id")
    parser.add_argument("--latest-boot", action="store_true", help="limiter au boot le plus récent")
    parser.add_argument("--since", type=int, help="epoch ms inclusif")
    parser.add_argument("--until", type=int, help="epoch ms exclusif")
    parser.add_argument("--last-minutes", type=float, help="limiter aux N dernières minutes")
    args = parser.parse_args(argv)
    try:
        boot_id = resolve_boot_id(args.db, boot_id=args.boot_id, latest_boot=args.latest_boot)
        since, until = resolve_last_minutes(args.last_minutes, args.since, args.until)
        report = dataset_report(args.db, boot_id=boot_id, since=since, until=until)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    samples = report["samples"]
    if boot_id is not None:
        print(f"Boot : {boot_id}")
    if since is not None or until is not None:
        start = "sans borne" if since is None else str(since)
        end = "sans borne" if until is None else str(until)
        print(f"Fenêtre (epoch ms, fin exclue) : {start} → {end}")
    print(f"Mesures : {samples['count']} · boots : {len(report['boots'])}")
    print(f"Période (epoch ms) : {samples['first_ts']} → {samples['last_ts']}")
    coverage = samples["labelled_pct"]
    formatted = "indéfinie" if coverage is None else f"{coverage:.1f} %"
    print(f"Mesures annotées : {samples['labelled']}/{samples['count']} ({formatted})")
    print(f"Fenêtres : {report['labels']['total']} · ouvertes : {report['labels']['open']}")
    for boot in report["boots"]:
        print(f"  boot {boot['boot_id']} : {boot['samples']} mesures, "
              f"{boot['duplicate_timestamps']} horodatage(s) répété(s)")
    for metric in report["metrics"]:
        coverage = metric["coverage_pct"]
        formatted = "indéfinie" if coverage is None else f"{coverage:.1f} %"
        print(f"  {metric['column']} : {formatted} présente(s), {metric['missing']} manquante(s)")
    print(f"Événements : {sum(event['count'] for event in report['events'])}")
    for event in report["events"]:
        print(f"  {event['source']}/{event['kind']} ({event['severity']}) : {event['count']}")


if __name__ == "__main__":
    main()
