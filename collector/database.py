"""Accès aux bases existantes et aides SQL pour les outils de lecture, sans migration."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
import errno
import math
import pathlib
import shutil
import sqlite3
import tempfile
import time


SnapshotSource = str | pathlib.Path | sqlite3.Connection
_SQLITE_INT_MIN = -(1 << 63)
_SQLITE_INT_MAX = (1 << 63) - 1


def validate_epoch_ms(value: int | None, option: str) -> None:
    if value is not None and not _SQLITE_INT_MIN <= value <= _SQLITE_INT_MAX:
        raise ValueError(f"{option} dépasse la plage des horodatages SQLite")


def validate_time_range(since: int | None, until: int | None) -> None:
    """Valide une fenêtre semi-ouverte [since, until) en epoch ms."""
    validate_epoch_ms(since, "--since")
    validate_epoch_ms(until, "--until")
    if since is not None and until is not None and until <= since:
        raise ValueError("--until doit être supérieur à --since")


def exclusive_timestamp_end(last_ts: int) -> int | None:
    """Convertit un dernier horodatage inclusif en borne supérieure exclusive."""
    return last_ts + 1 if last_ts < _SQLITE_INT_MAX else None


def expand_timestamp_bounds(start: int, end: int, margin: int) -> tuple[int, int]:
    """Étend des bornes inclusives dans la plage des entiers SQLite."""
    return max(_SQLITE_INT_MIN, start - margin), min(_SQLITE_INT_MAX, end + margin)


def resolve_last_minutes(
    last_minutes: float | None,
    since: int | None,
    until: int | None,
    *,
    now_ms_fn: Callable[[], int] | None = None,
) -> tuple[int | None, int | None]:
    """Convertit `--last-minutes N` en `(since, None)`, en excluant `--since`/`--until`."""
    if last_minutes is None:
        return since, until
    if since is not None or until is not None:
        raise ValueError("--last-minutes ne se combine pas avec --since ou --until")
    if not math.isfinite(last_minutes) or last_minutes <= 0:
        raise ValueError("--last-minutes doit être un nombre fini > 0")
    now = int(time.time() * 1000) if now_ms_fn is None else now_ms_fn()
    duration_ms = last_minutes * 60_000
    if not math.isfinite(duration_ms):
        raise ValueError("--last-minutes dépasse la plage des horodatages SQLite")
    cutoff = now - int(duration_ms)
    validate_epoch_ms(cutoff, "--last-minutes")
    return cutoff, None


def resolve_boot_id(
    db: SnapshotSource,
    *,
    boot_id: str | None = None,
    latest_boot: bool = False,
) -> str | None:
    """Résout `--latest-boot` vers le boot le plus récent (ou valide l'exclusivité avec `--boot`)."""
    if not latest_boot:
        return boot_id
    if boot_id is not None:
        raise ValueError("--latest-boot ne se combine pas avec --boot")
    with read_snapshot(db) as conn:
        row = conn.execute(
            "SELECT boot_id FROM samples WHERE ts = (SELECT MAX(ts) FROM samples)"
            " ORDER BY boot_id DESC LIMIT 1"
        ).fetchone()
        if row is not None:
            return str(row[0])
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'boots'").fetchone():
            row = conn.execute(
                "SELECT boot_id FROM boots ORDER BY ts_first DESC, boot_id DESC LIMIT 1"
            ).fetchone()
            if row is not None:
                return str(row[0])
    raise ValueError("aucun boot enregistré dans la base")


def sample_filter_sql(
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    alias: str = "",
) -> tuple[str, list[str | int]]:
    """Construit la clause WHERE et ses paramètres pour filtrer `samples`."""
    prefix = f"{alias}." if alias else ""
    filters: list[str] = []
    params: list[str | int] = []
    if boot_id is not None:
        filters.append(f"{prefix}boot_id = ?")
        params.append(boot_id)
    if since is not None:
        filters.append(f"{prefix}ts >= ?")
        params.append(since)
    if until is not None:
        filters.append(f"{prefix}ts < ?")
        params.append(until)
    where = " WHERE " + " AND ".join(filters) if filters else ""
    return where, params


def label_applies_sql(
    label_alias: str = "l", row_alias: str = "s", *, boot_scoped: bool = False, row_has_boot: bool = True,
) -> str:
    """Prédicat d'appartenance à une annotation semi-ouverte, par boot si renseigné."""
    start = f"{label_alias}.ts_start"
    end = f"{label_alias}.ts_end"
    ts = f"{row_alias}.ts"
    condition = f"{start} <= {ts} AND ({end} IS NULL OR {ts} < {end})"
    if boot_scoped:
        boot = f"{label_alias}.boot_id"
        if row_has_boot:
            condition += f" AND ({boot} IS NULL OR {boot} = {row_alias}.boot_id)"
        else:
            condition += f" AND {boot} IS NULL"
    return condition


def _label_exists_clause(label: str, *, boot_scoped: bool = False) -> tuple[str, list[str]]:
    return (
        f"EXISTS (SELECT 1 FROM labels AS l WHERE l.label = ? AND {label_applies_sql(boot_scoped=boot_scoped)})",
        [label],
    )


def _normalize_label(label: str | None, option: str) -> str | None:
    if label is None:
        return None
    stripped = label.strip()
    if not stripped:
        raise ValueError(f"{option} ne peut pas être vide")
    return stripped


def _evaluation_labels(positive: str | None, negative: str | None) -> tuple[str | None, str | None]:
    positive = _normalize_label(positive, "--eval-label")
    negative = _normalize_label(negative, "--negative-label")
    if negative is not None and (positive is None or positive == negative):
        raise ValueError("--negative-label nécessite un --eval-label différent")
    return positive, negative


def _excluded_labels(labels: Sequence[str]) -> tuple[str, ...]:
    normalized = tuple(dict.fromkeys(label.strip() for label in labels))
    if "" in normalized:
        raise ValueError("--exclude-label ne peut pas être vide")
    return normalized


def _scoped_where(
    *,
    boot_id: str | None = None,
    since: int | None = None,
    until: int | None = None,
    label: str | None = None,
    boot_scoped: bool = False,
    exclude_boot: str | None = None,
    exclude_labels: Sequence[str] = (),
) -> tuple[str, list[str | int]]:
    where, params = sample_filter_sql(boot_id=boot_id, since=since, until=until, alias="s")
    if exclude_boot is not None:
        where += (" AND " if where else " WHERE ") + "s.boot_id != ?"
        params.append(exclude_boot)
    if label is not None:
        clause, l_params = _label_exists_clause(label, boot_scoped=boot_scoped)
        where = (where + " AND " + clause) if where else (" WHERE " + clause)
        params.extend(l_params)
    if exclude_labels:
        placeholders = ", ".join("?" for _ in exclude_labels)
        match = label_applies_sql(boot_scoped=boot_scoped)
        clause = f"NOT EXISTS (SELECT 1 FROM labels AS l WHERE l.label IN ({placeholders}) AND {match})"
        where += (" AND " if where else " WHERE ") + clause
        params.extend(exclude_labels)
    return where, params


def has_event_boot_id(conn: sqlite3.Connection) -> bool:
    return any(row[1] == "boot_id" for row in conn.execute("PRAGMA table_info(events)"))


def has_label_boot_id(conn: sqlite3.Connection) -> bool:
    return any(row[1] == "boot_id" for row in conn.execute("PRAGMA table_info(labels)"))


def label_rows(
    conn: sqlite3.Connection,
    *,
    include_closed: bool = False,
    label: str | None = None,
    include_boot: bool = False,
    boot_id: str | None = None,
) -> list[tuple]:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(labels)")}
    if not columns or (boot_id is not None and "boot_id" not in columns):
        return []
    filters = []
    params = []
    if not include_closed:
        filters.append("ts_end IS NULL")
    if label is not None:
        filters.append("label = ?")
        params.append(label)
    if boot_id is not None:
        filters.append("boot_id = ?")
        params.append(boot_id)
    where = " WHERE " + " AND ".join(filters) if filters else ""
    projection = "id, ts_start, ts_end, label, notes"
    if include_boot:
        projection += ", boot_id" if "boot_id" in columns else ", NULL"
    return conn.execute(f"SELECT {projection} FROM labels{where} ORDER BY ts_start, id", params).fetchall()


def label_record(row: tuple, *, include_id: bool = True) -> dict:
    label_id, start, end, label, notes, boot = row
    result = {"label": label, "notes": notes, "ts_start": start, "ts_end": end}
    if include_id:
        result["id"] = label_id
    if boot is not None:
        result["boot_id"] = boot
    return result


def starts_sample_segment(
    previous: tuple[str, int] | None, boot: str, ts: int, max_gap_ms: int | None = None,
) -> bool:
    if previous is None or boot != previous[0]:
        return True
    elapsed = ts - previous[1]
    return elapsed < 0 or (max_gap_ms is not None and elapsed > max_gap_ms)


@contextmanager
def stage_database(destination: pathlib.Path) -> Iterator[pathlib.Path]:
    """Prépare un nouveau fichier SQLite avant de le publier sans écrasement."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"la destination existe déjà: {destination}")
    with tempfile.TemporaryDirectory(prefix=".aad-", dir=destination.parent) as directory:
        staged = pathlib.Path(directory) / "database.sqlite"
        yield staged
        try:
            destination.hardlink_to(staged)
        except OSError as exc:
            if exc.errno not in (errno.EOPNOTSUPP, errno.EPERM, errno.ENOSYS, errno.EXDEV):
                raise
            # Certains systèmes de fichiers amovibles ne disposent pas de liens physiques.
            with staged.open("rb") as source:
                stream = destination.open("xb")
                try:
                    with stream:
                        shutil.copyfileobj(source, stream)
                except BaseException:
                    destination.unlink(missing_ok=True)
                    raise


@contextmanager
def read_snapshot(path: SnapshotSource, *, timeout: float = 5.0) -> Iterator[sqlite3.Connection]:
    """Ouvre un snapshot ou emprunte un snapshot actif appartenant à l'appelant."""
    if isinstance(path, sqlite3.Connection):
        if not path.in_transaction or not path.execute("PRAGMA query_only").fetchone()[0]:
            raise ValueError("la connexion doit appartenir à un snapshot actif en lecture seule")
        yield path
        return
    uri = pathlib.Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, isolation_level=None, timeout=timeout)) as conn:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("BEGIN")
        yield conn
