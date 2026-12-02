"""Export CSV/JSONL des mesures, annotations et événements, sans modifier la base."""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import csv
import json
import math
import pathlib
import sqlite3
import sys
from typing import TextIO

from .analysis_core import _finite_sql, _numeric_metrics
from .database import (
    has_label_boot_id, label_applies_sql, label_record, read_snapshot, resolve_boot_id, resolve_last_minutes, sample_filter_sql,
    validate_epoch_ms, validate_time_range,
)
from .storage import quote_identifier


def _json_row(columns: Sequence[str], row: tuple) -> dict:
    return {
        column: None if isinstance(value, float) and not math.isfinite(value) else value
        for column, value in zip(columns, row)
    }


def _read_json(path: str | pathlib.Path) -> object:
    def reject_constant(token: str) -> None:
        raise ValueError(f"constante JSON invalide: {token}")

    def finite_float(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("nombre JSON hors de la plage flottante")
        return value

    return json.loads(
        pathlib.Path(path).read_text(encoding="utf-8"), parse_constant=reject_constant, parse_float=finite_float,
    )


def _iter_samples(
    conn: sqlite3.Connection,
    *,
    boot_id: str | None,
    since: int | None,
    until: int | None,
    columns: Sequence[str] | None,
    exclude_columns: Sequence[str] | None,
    reserved_label_column: str,
) -> tuple[list[str], Iterator[tuple[tuple, list[dict]]]]:
    if columns is not None and exclude_columns is not None:
        raise ValueError("--columns et --exclude-columns sont mutuellement exclusifs")
    fields = conn.execute("PRAGMA table_info(samples)").fetchall()
    available = [field[1] for field in fields]
    if columns is None:
        excluded = set(exclude_columns or ())
        selected = [c for c in available if c not in excluded]
    else:
        selected = list(columns)
    if not selected:
        raise ValueError("aucune colonne de mesures à exporter")
    unknown = set(selected) - set(available)
    if unknown:
        raise ValueError(f"colonnes inconnues: {', '.join(sorted(unknown))}")
    if len(set(selected)) != len(selected) or reserved_label_column in selected:
        raise ValueError(f"colonnes dupliquées ou nom réservé: {reserved_label_column}")
    primary = [field[1] for field in fields if field[5]]
    if len(primary) != 1:
        raise ValueError("la table samples doit avoir une clé primaire unique")
    key = f"s.{quote_identifier(primary[0])}"
    projection = ", ".join(f"s.{quote_identifier(field)}" for field in selected)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    scoped_labels = has_label_boot_id(conn)
    label_boot = "l.boot_id" if scoped_labels else "NULL"
    cursor = conn.execute(
        f"SELECT {key}, {projection}, l.id, l.ts_start, l.ts_end, l.label, l.notes, {label_boot}"
        " FROM samples AS s LEFT JOIN labels AS l"
        f" ON {label_applies_sql(boot_scoped=scoped_labels)}"
        + where + f" ORDER BY s.ts, {key}, l.id",
        params,
    )

    def stream() -> Iterator[tuple[tuple, list[dict]]]:
        previous = None
        values: tuple = ()
        labels: list[dict] = []
        width = 1 + len(selected)
        for row in cursor:
            if row[0] != previous:
                if previous is not None:
                    yield values, labels
                previous = row[0]
                values = row[1:width]
                labels = []
            if row[width] is not None:
                labels.append(label_record(row[width:]))
        if previous is not None:
            yield values, labels

    return selected, stream()


def export_csv(
    db: str | pathlib.Path,
    target: TextIO,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    columns: Sequence[str] | None = None,
    exclude_columns: Sequence[str] | None = None,
) -> int:
    """Écrit une ligne par mesure, en flux, depuis un snapshot SQLite cohérent.

    Les fenêtres sont [début, fin[. labels_json conserve toutes les annotations
    qui se chevauchent, leurs notes et leurs bornes ; [] n'invente aucun label.
    Les anciennes bases sont lisibles sans déclencher leur migration.
    """
    validate_time_range(since, until)
    with read_snapshot(db) as conn:
        selected, rows = _iter_samples(
            conn, boot_id=boot_id, since=since, until=until,
            columns=columns, exclude_columns=exclude_columns, reserved_label_column="labels_json",
        )
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow([*selected, "labels_json"])
        count = 0
        for values, labels in rows:
            writer.writerow([*values, json.dumps(labels, ensure_ascii=False, separators=(",", ":"))])
            count += 1
        return count


def export_jsonl(
    db: str | pathlib.Path,
    target: TextIO,
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    columns: Sequence[str] | None = None,
    exclude_columns: Sequence[str] | None = None,
) -> int:
    """Écrit un objet JSON par mesure (JSON Lines), préservant les types natifs."""
    validate_time_range(since, until)
    with read_snapshot(db) as conn:
        selected, rows = _iter_samples(
            conn, boot_id=boot_id, since=since, until=until,
            columns=columns, exclude_columns=exclude_columns, reserved_label_column="labels",
        )
        count = 0
        for values, labels in rows:
            record = _json_row(selected, values)
            record["labels"] = labels
            target.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            count += 1
        return count


def export_downsampled(
    db: str | pathlib.Path,
    target: TextIO,
    *,
    bucket_ms: int,
    fmt: str = "csv",
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    columns: Sequence[str] | None = None,
    exclude_columns: Sequence[str] | None = None,
) -> int:
    """Exporte les moyennes des métriques numériques par fenêtre fixe `bucket_ms`.

    L'agrégation reste dans SQLite (`GROUP BY boot_id, bucket_ts`) afin de
    réduire 14 jours à 1 Hz en un fichier léger sans charger la table en RAM.
    """
    if columns is not None and exclude_columns is not None:
        raise ValueError("--columns et --exclude-columns sont mutuellement exclusifs")
    if type(bucket_ms) is not int or bucket_ms <= 0:
        raise ValueError("--bucket-ms doit être un entier > 0")
    validate_epoch_ms(bucket_ms, "--bucket-ms")
    if fmt not in ("csv", "jsonl"):
        raise ValueError(f"format non supporté: {fmt!r}")
    validate_time_range(since, until)
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    with read_snapshot(db) as conn:
        metrics, _ = _numeric_metrics(conn)
        numeric = [name for name, _ in metrics]
        if columns is None:
            excluded = set(exclude_columns or ())
            selected = [c for c in numeric if c not in excluded]
        else:
            selected = list(columns)
            if not selected:
                raise ValueError("aucune colonne numérique à agréger")
            unknown = set(selected) - set(numeric)
            if unknown:
                raise ValueError(f"colonnes numériques inconnues: {', '.join(sorted(unknown))}")
            if len(set(selected)) != len(selected):
                raise ValueError("colonnes dupliquées")
        collisions = {"bucket_ts", "sample_count"} & set(selected)
        if collisions:
            raise ValueError(f"noms réservés à l'agrégation: {', '.join(sorted(collisions))}")
        header = ["bucket_ts", "boot_id", "sample_count", *selected]
        aggs = ", ".join(f"AVG({_finite_sql('s.' + quote_identifier(col))})" for col in selected)
        select_aggs = f", {aggs}" if aggs else ""
        # L'indice est toujours représentable dans SQLite, même si sa borne basse ne l'est pas.
        bucket_expr = "(s.ts / ?) - (s.ts < 0 AND s.ts % ? != 0)"
        sql = (
            f"SELECT {bucket_expr}, s.boot_id, COUNT(*){select_aggs}"
            f" FROM samples AS s{where}"
            " GROUP BY s.boot_id, 1"
            " ORDER BY 1, s.boot_id"
        )
        cursor = conn.execute(sql, [bucket_ms, bucket_ms, *params])
        count = 0
        writer = csv.writer(target, lineterminator="\n") if fmt == "csv" else None
        if writer is not None:
            writer.writerow(header)
        for index, *values in cursor:
            row = (index * bucket_ms, *values)
            if writer is not None:
                writer.writerow(row)
            else:
                target.write(
                    json.dumps(_json_row(header, row), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                    + "\n"
                )
            count += 1
        return count


def export_events(
    db: str | pathlib.Path,
    target: TextIO,
    *,
    fmt: str = "csv",
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    source: str | None = None,
    kind: str | None = None,
    severity: str | None = None,
) -> int:
    """Exporte la table `events` en CSV ou JSONL depuis un snapshot lecture seule."""
    if fmt not in ("csv", "jsonl"):
        raise ValueError(f"format non supporté: {fmt!r}")
    validate_time_range(since, until)
    with read_snapshot(db) as conn:
        fields = [field[1] for field in conn.execute("PRAGMA table_info(events)").fetchall()]
        if not {"ts", "source", "kind"} <= set(fields):
            raise ValueError("la base ne contient pas de table events compatible")
        if boot_id is not None and "boot_id" not in fields:
            raise ValueError("cette base ne contient pas de provenance de boot pour les événements")
        filters = []
        params: list[str | int] = []
        for value, condition in (
            (boot_id, "boot_id = ?"),
            (since, "ts >= ?"),
            (until, "ts < ?"),
            (source, "source = ?"),
            (kind, "kind = ?"),
            (severity, "severity = ?"),
        ):
            if value is not None:
                filters.append(condition)
                params.append(value)
        where = " WHERE " + " AND ".join(filters) if filters else ""
        order = "ORDER BY ts, id" if "id" in fields else "ORDER BY ts"
        projection = ", ".join(quote_identifier(field) for field in fields)
        cursor = conn.execute(f"SELECT {projection} FROM events{where} {order}", params)
        count = 0
        if fmt == "csv":
            writer = csv.writer(target, lineterminator="\n")
            writer.writerow(fields)
            for row in cursor:
                writer.writerow(row)
                count += 1
        else:
            for row in cursor:
                target.write(
                    json.dumps(_json_row(fields, row), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                    + "\n"
                )
                count += 1
        return count


def _validate_output_paths(*paths: str | pathlib.Path | None) -> None:
    seen: set[pathlib.Path] = set()
    for path in paths:
        if path is None:
            continue
        destination = pathlib.Path(path)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"la destination existe déjà: {destination}")
        resolved = destination.resolve()
        if resolved in seen:
            raise ValueError(f"plusieurs sorties désignent le même fichier: {destination}")
        seen.add(resolved)


@contextmanager
def _output(destination: str | pathlib.Path):
    if destination == "-":
        yield sys.stdout
        return
    path = pathlib.Path(destination)
    stream = path.open("x", encoding="utf-8", newline="")
    try:
        with stream:
            yield stream
    except BaseException:
        # Seul le fichier créé par cet appel est supprimé en cas d'échec.
        # Un export partiel ne doit pas passer pour un dataset complet.
        path.unlink(missing_ok=True)
        raise


def main(argv: Sequence[str] | None = None, *, prog: str | None = None) -> None:
    parser = argparse.ArgumentParser(prog=prog, description="Exporter les mesures, labels ou événements")
    parser.add_argument("--db", default="data/metrics.db", help="base SQLite existante, ouverte en lecture seule")
    parser.add_argument("--output", default="-", help="nouveau fichier de sortie, ou - pour stdout (défaut)")
    parser.add_argument("--format", choices=("csv", "jsonl"), default="csv", help="format de sortie (défaut : csv)")
    parser.add_argument("--events", action="store_true", help="exporter la table events au lieu de samples")
    parser.add_argument("--boot", dest="boot_id", help="limiter les mesures ou événements à un boot_id")
    parser.add_argument("--latest-boot", action="store_true", help="limiter au boot le plus récent")
    parser.add_argument("--since", type=int, help="epoch ms inclusif")
    parser.add_argument("--until", type=int, help="epoch ms exclusif")
    parser.add_argument("--last-minutes", type=float, help="limiter aux N dernières minutes")
    parser.add_argument("--columns", nargs="+", help="colonnes de mesures à exporter, dans l'ordre choisi")
    parser.add_argument("--exclude-columns", nargs="+", help="colonnes de mesures à exclure de l'export")
    parser.add_argument("--bucket-ms", type=int, help="ré-échantillonner par fenêtres de N ms (moyenne SQLite)")
    parser.add_argument("--source", help="filtrer les événements par source (avec --events)")
    parser.add_argument("--kind", help="filtrer les événements par genre (avec --events)")
    parser.add_argument("--severity", help="filtrer les événements par gravité (avec --events)")
    args = parser.parse_args(argv)
    if args.events and any(value is not None for value in (args.columns, args.exclude_columns, args.bucket_ms)):
        parser.error("--columns, --exclude-columns et --bucket-ms ne s'appliquent pas à --events")
    if not args.events and any(v is not None for v in (args.source, args.kind, args.severity)):
        parser.error("--source, --kind et --severity nécessitent --events")
    try:
        boot_id = resolve_boot_id(args.db, boot_id=args.boot_id, latest_boot=args.latest_boot)
        since, until = resolve_last_minutes(args.last_minutes, args.since, args.until)
        with _output(args.output) as target:
            if args.events:
                count = export_events(
                    args.db, target, fmt=args.format, boot_id=boot_id, since=since, until=until,
                    source=args.source, kind=args.kind, severity=args.severity,
                )
            elif args.bucket_ms is not None:
                count = export_downsampled(
                    args.db, target, bucket_ms=args.bucket_ms, fmt=args.format,
                    boot_id=boot_id, since=since, until=until,
                    columns=args.columns, exclude_columns=args.exclude_columns,
                )
            elif args.format == "jsonl":
                count = export_jsonl(
                    args.db, target, boot_id=boot_id, since=since,
                    until=until, columns=args.columns, exclude_columns=args.exclude_columns,
                )
            else:
                count = export_csv(
                    args.db, target, boot_id=boot_id, since=since,
                    until=until, columns=args.columns, exclude_columns=args.exclude_columns,
                )
            target.flush()
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(f"export impossible: {exc}")
    if args.events:
        print(f"{count} événement(s) exporté(s)", file=sys.stderr)
    elif args.bucket_ms is not None:
        print(f"{count} fenêtre(s) exportée(s)", file=sys.stderr)
    else:
        print(f"{count} mesure(s) exportée(s)", file=sys.stderr)


if __name__ == "__main__":
    main()
