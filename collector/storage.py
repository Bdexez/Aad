"""Persistance SQLite.

Pourquoi SQLite et pas PostgreSQL : un seul writer, local, pas de réseau,
pas de concurrence. SQLite en WAL encaisse 1 Hz sans transpirer et le fichier
unique se copie/versionne trivialement. Postgres ici serait de la complexité
gratuite — et savoir le justifier vaut mieux que de l'utiliser par réflexe.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
import pathlib
import re
import sqlite3

from .database import validate_epoch_ms

log = logging.getLogger(__name__)

#: Les noms de colonnes viennent de labels sysfs (`temp1_label`, zones RAPL,
#: index de coeurs). Ils traversent forcément une f-string pour arriver dans un
#: ALTER TABLE — SQLite ne sait pas paramétrer un identifiant. On valide donc
#: en amont : c'est la seule barrière entre un label matériel exotique et une
#: DDL malformée.
IDENTIFIER_RE = re.compile(r"[a-z_][a-z0-9_]{0,62}")

COLUMN_TYPES = frozenset({"REAL", "INTEGER", "TEXT"})
_EVENT_DEDUP_INDEX = "CREATE UNIQUE INDEX IF NOT EXISTS idx_events_dedup ON events(dedup) WHERE dedup IS NOT NULL"
_EVENT_BOOT_INDEX = "CREATE INDEX IF NOT EXISTS idx_events_boot ON events(boot_id, ts)"
_LABEL_BOOT_INDEX = "CREATE INDEX IF NOT EXISTS idx_labels_boot ON labels(boot_id, ts_start, ts_end)"


def check_identifier(name: str) -> str:
    if not IDENTIFIER_RE.fullmatch(name):
        raise ValueError(f"nom de colonne invalide: {name!r}")
    return name


def quote_identifier(name: str) -> str:
    """Échappe aussi les identifiants d'une base existante, sans les renommer."""
    return '"' + name.replace('"', '""') + '"'


def column_affinity(declaration: str | None) -> str:
    """Retourne l'affinité SQLite d'un type déclaré, y compris les types historiques."""
    name = (declaration or "").upper()
    if "INT" in name:
        return "INTEGER"
    if any(fragment in name for fragment in ("CHAR", "CLOB", "TEXT")):
        return "TEXT"
    if not name or "BLOB" in name:
        return "BLOB"
    if any(fragment in name for fragment in ("REAL", "FLOA", "DOUB")):
        return "REAL"
    return "NUMERIC"


def _label_boot_id(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("boot_id doit être un identifiant non vide ou None")
    return value.strip()


class Storage:
    def __init__(self, path: str | pathlib.Path, schema: str | pathlib.Path):
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(path, isolation_level=None)
        try:
            # Le schéma courant crée des index sur les nouvelles colonnes :
            # une base existante doit être migrée AVANT de l'exécuter.
            self._migrate()
            self.conn.executescript(pathlib.Path(schema).read_text())
            # Un ancien fichier de schéma peut aussi créer une base neuve.
            self._migrate()
            self._columns: set[str] = self._existing_columns()
        except BaseException:
            self.conn.close()
            raise

    def _migrate(self) -> None:
        """Rattrape les bases créées par une version antérieure du schéma.

        CREATE TABLE IF NOT EXISTS ne touche pas une table existante : sans ça,
        une base de 14 jours ouverte par une version plus récente perdrait la
        déduplication des events sans le dire.
        """
        self._migrate_samples()
        self._migrate_metadata("events", ("dedup", "boot_id"), (_EVENT_DEDUP_INDEX, _EVENT_BOOT_INDEX))
        self._migrate_metadata("labels", ("boot_id",), (_LABEL_BOOT_INDEX,))

    def _migrate_metadata(self, table: str, names: tuple[str, ...], indexes: tuple[str, ...]) -> None:
        quoted_table = quote_identifier(table)
        inspect = f"PRAGMA table_info({quoted_table})"
        columns = {r[1] for r in self.conn.execute(inspect)}
        if not columns:
            return
        if all(name in columns for name in names):
            for index in indexes:
                self.conn.execute(index)
            return

        self.conn.execute("BEGIN IMMEDIATE")
        try:
            columns = {r[1] for r in self.conn.execute(inspect)}
            added = [name for name in names if name not in columns]
            for name in added:
                self.conn.execute(f"ALTER TABLE {quoted_table} ADD COLUMN {quote_identifier(name)} TEXT")
            for index in indexes:
                self.conn.execute(index)
            self.conn.execute("COMMIT")
        except BaseException:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            raise
        for name in added:
            log.info("migration: %s.%s ajoutée", table, name)

    def _migrate_samples(self) -> None:
        """Sépare l'identité d'un sample de l'horloge murale, atomiquement.

        Les anciens ts étaient des clés primaires : deux lectures dans la
        même milliseconde, ou un retour de l'horloge, écrasaient une mesure.
        SQLite impose de reconstruire la table pour changer cette contrainte.
        """
        columns = self.conn.execute("PRAGMA table_info(samples)").fetchall()
        if not any(col[1] == "ts" and col[5] for col in columns):
            return
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            # Un autre démarrage a pu migrer la base pendant l'attente du
            # verrou : ne jamais reconstruire depuis des métadonnées périmées.
            columns = self.conn.execute("PRAGMA table_info(samples)").fetchall()
            if not any(col[1] == "ts" and col[5] for col in columns):
                self.conn.execute("COMMIT")
                return
            if any(col[1] == "sample_id" for col in columns):
                raise ValueError("migration impossible: sample_id existe déjà comme métrique")
            definitions = ["sample_id INTEGER PRIMARY KEY"]
            for _, name, coltype, required, default, _ in columns:
                definition = quote_identifier(name)
                if coltype:
                    definition += f" {quote_identifier(coltype)}"
                if required or name == "ts":
                    definition += " NOT NULL"
                if default is not None:
                    definition += f" DEFAULT ({default})"
                definitions.append(definition)
            names = ", ".join(quote_identifier(col[1]) for col in columns)
            objects = self.conn.execute(
                "SELECT sql FROM sqlite_master WHERE tbl_name = 'samples'"
                " AND type IN ('index', 'trigger') AND sql IS NOT NULL"
            ).fetchall()
            self.conn.execute(f"CREATE TABLE _bad_samples_migration ({', '.join(definitions)})")
            self.conn.execute(
                f"INSERT INTO _bad_samples_migration ({names}) SELECT {names} FROM samples"
            )
            self.conn.execute("DROP TABLE samples")
            self.conn.execute("ALTER TABLE _bad_samples_migration RENAME TO samples")
            for (sql,) in objects:
                self.conn.execute(sql)
            self.conn.execute("COMMIT")
        except BaseException:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            raise
        log.info("migration: samples.sample_id remplace ts comme clé primaire")

    def _existing_columns(self) -> set[str]:
        rows = self.conn.execute("PRAGMA table_info(samples)").fetchall()
        return {r[1] for r in rows}

    def ensure_columns(self, fields: list[str], types: dict[str, str] | None = None) -> None:
        """Ajoute les colonnes manquantes. ALTER TABLE ADD COLUMN est O(1) en SQLite.

        Permet d'ajouter un reader (it87 par exemple) sans casser la base
        existante : les anciennes lignes auront simplement NULL.
        """
        types = types or {}
        for field in fields:
            check_identifier(field)
            if field in self._columns:
                continue
            coltype = types.get(field, "REAL")
            if coltype not in COLUMN_TYPES:
                raise ValueError(f"type de colonne invalide: {coltype!r}")
            try:
                self.conn.execute(f'ALTER TABLE samples ADD COLUMN "{field}" {coltype}')
            except sqlite3.OperationalError:
                # Une autre connexion peut avoir ajouté le capteur depuis l'ouverture.
                self._columns = self._existing_columns()
                if field not in self._columns:
                    raise
            else:
                self._columns.add(field)
                log.info("colonne ajoutée: %s %s", field, coltype)

    def register_boot(self, boot_id: str, ts: int, kernel: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO boots (boot_id, ts_first, kernel) VALUES (?, ?, ?)",
            (boot_id, ts, kernel),
        )

    def insert_samples(self, rows: list[dict]) -> int:
        """Insert par batch. Un commit par seconde userait le SSD pour rien.

        Retourne le nombre de lignes écrites. Les clés inconnues de `samples`
        sont écartées : mieux vaut perdre une métrique qu'un batch entier sur
        une `sqlite3.OperationalError: no such column`.
        """
        if not rows:
            return 0
        cols = sorted(({k for row in rows for k in row} & self._columns) - {"sample_id"})
        if not cols:
            return 0
        dropped = {k for row in rows for k in row} - set(cols)
        if dropped:
            log.warning("colonnes inconnues ignorées: %s", ", ".join(sorted(dropped)))

        return self._insert_sample_rows(cols, [[row.get(c) for c in cols] for row in rows])

    def _insert_sample_rows(self, columns: Sequence[str], rows: Sequence[Sequence[object]]) -> int:
        """Écrit des lignes déjà alignées avec les colonnes de destination."""
        quoted = ",".join(quote_identifier(c) for c in columns)
        placeholders = ",".join("?" * len(columns))
        sql = f"INSERT INTO samples ({quoted}) VALUES ({placeholders})"
        self.conn.execute("BEGIN")
        try:
            self.conn.executemany(sql, rows)
            self.conn.execute("COMMIT")
        except BaseException:
            # Ctrl+C doit aussi libérer la transaction : l'arrêt du collector
            # retente ensuite le batch resté en RAM, sans insertions partielles.
            # Certaines erreurs SQLite annulent déjà la transaction entière.
            # Un second ROLLBACK masquerait alors l'erreur d'origine.
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            raise
        return len(rows)

    def add_event(
        self,
        ts: int,
        source: str,
        kind: str,
        severity: str = "",
        message: str = "",
        dedup: str | None = None,
        *,
        boot_id: str | None = None,
    ) -> bool:
        """Enregistre un événement discret. Retourne False si c'est un doublon.

        `dedup` est une clé stable fournie par la source (numéro de séquence
        kmsg, curseur journald). Elle rend le rejeu du tampon noyau idempotent :
        redémarrer le collector trois fois ne crée pas trois fois la même MCE.
        """
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO events (ts, source, kind, severity, message, dedup, boot_id)"
            " VALUES (?,?,?,?,?,?,?)",
            (ts, source, kind, severity, message[:4000], dedup, boot_id),
        )
        if cur.rowcount == 0 and dedup is not None and boot_id is not None:
            self.conn.execute(
                "UPDATE events SET boot_id = ? WHERE dedup = ? AND boot_id IS NULL",
                (boot_id, dedup),
            )
        return cur.rowcount > 0

    def add_events(self, rows: Sequence[tuple], *, boot_id: str | None = None) -> None:
        """Rejoue un lot d'événements dans une seule transaction."""
        self.conn.execute("BEGIN")
        try:
            for row in rows:
                self.add_event(*row, boot_id=boot_id)
            self.conn.execute("COMMIT")
        except BaseException:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            raise

    def recent_events(self, limit: int = 20) -> list[tuple]:
        return self.conn.execute(
            "SELECT ts, source, kind, severity, message FROM events"
            " ORDER BY ts DESC LIMIT ?",
            (limit,),
        ).fetchall()

    def count_events_by_kind(self) -> list[tuple[str, str, int]]:
        return self.conn.execute(
            "SELECT source, kind, COUNT(*) FROM events GROUP BY source, kind"
            " ORDER BY COUNT(*) DESC"
        ).fetchall()

    # -- labels : l'annotation manuelle des expériences ---------------------

    def start_label(self, ts: int, label: str, notes: str = "", *, boot_id: str | None = None) -> int:
        validate_epoch_ms(ts, "ts_start")
        label = label.strip()
        if not label:
            raise ValueError("le label ne peut pas être vide")
        cur = self.conn.execute(
            "INSERT INTO labels (ts_start, label, notes, boot_id) VALUES (?, ?, ?, ?)",
            (ts, label, notes, _label_boot_id(boot_id)),
        )
        return int(cur.lastrowid)

    def end_label(self, ts: int, label_id: int | None = None) -> int:
        """Ferme un label ouvert (ou tous les labels ouverts si id absent)."""
        validate_epoch_ms(ts, "ts_end")
        if label_id is not None and label_id <= 0:
            raise ValueError("l'identifiant du label doit être > 0")
        where = "ts_end IS NULL"
        params: tuple = ()
        if label_id is not None:
            where += " AND id = ?"
            params = (label_id,)
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            invalid = self.conn.execute(
                f"SELECT id FROM labels WHERE {where} AND ts_start > ? LIMIT 1",
                (*params, ts),
            ).fetchone()
            if invalid is not None:
                raise ValueError(f"la fin précède le début du label #{invalid[0]}")
            cur = self.conn.execute(
                f"UPDATE labels SET ts_end = ? WHERE {where}", (ts, *params)
            )
            self.conn.execute("COMMIT")
            return cur.rowcount
        except BaseException:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            raise

    def list_labels(
        self, include_closed: bool = False, *, label: str | None = None, include_boot: bool = False,
    ) -> list[tuple]:
        filters: list[str] = []
        params: list[str] = []
        if not include_closed:
            filters.append("ts_end IS NULL")
        if label is not None:
            filters.append("label = ?")
            params.append(label)
        where = " WHERE " + " AND ".join(filters) if filters else ""
        boot = ", boot_id" if include_boot else ""
        return self.conn.execute(
            f"SELECT id, ts_start, ts_end, label, notes{boot} FROM labels" + where
            + " ORDER BY ts_start, id",
            params,
        ).fetchall()

    def open_labels(self) -> list[sqlite3.Row]:
        cur = self.conn.execute(
            "SELECT id, ts_start, label, notes FROM labels WHERE ts_end IS NULL"
            " ORDER BY ts_start"
        )
        return cur.fetchall()

    def update_label_notes(self, label_id: int, notes: str) -> bool:
        if label_id <= 0:
            raise ValueError("l'identifiant du label doit être > 0")
        cur = self.conn.execute(
            "UPDATE labels SET notes = ? WHERE id = ?",
            (notes, label_id),
        )
        return cur.rowcount > 0

    def delete_label(self, label_id: int) -> bool:
        if label_id <= 0:
            raise ValueError("l'identifiant du label doit être > 0")
        cur = self.conn.execute("DELETE FROM labels WHERE id = ?", (label_id,))
        return cur.rowcount > 0

    def import_labels(self, entries: list[dict]) -> tuple[int, int]:
        """Importe une liste de fenêtres de labels de façon atomique et idempotente.

        Ignore les doublons exacts sur `(ts_start, ts_end, label, boot_id)`. Retourne
        `(insérés, ignorés)`.
        """
        validated: list[tuple[int, int | None, str, str, str | None]] = []
        for idx, item in enumerate(entries):
            if not isinstance(item, dict):
                raise ValueError(f"entrée #{idx} invalide: objet JSON attendu")
            ts_start = item.get("ts_start")
            ts_end = item.get("ts_end")
            raw_label = item.get("label")
            notes = item.get("notes", "")
            if type(ts_start) is not int:
                raise ValueError(f"entrée #{idx}: ts_start entier requis")
            if ts_end is not None and (type(ts_end) is not int or ts_end < ts_start):
                raise ValueError(f"entrée #{idx}: ts_end doit être None ou entier >= ts_start")
            validate_epoch_ms(ts_start, f"entrée #{idx}: ts_start")
            validate_epoch_ms(ts_end, f"entrée #{idx}: ts_end")
            if not isinstance(raw_label, str) or not raw_label.strip():
                raise ValueError(f"entrée #{idx}: label vide ou invalide")
            if notes is None:
                notes = ""
            if not isinstance(notes, str):
                raise ValueError(f"entrée #{idx}: notes doit être une chaîne")
            try:
                boot_id = _label_boot_id(item.get("boot_id"))
            except ValueError as exc:
                raise ValueError(f"entrée #{idx}: {exc}") from exc
            validated.append((ts_start, ts_end, raw_label.strip(), notes, boot_id))

        inserted = 0
        skipped = 0
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            existing = set(self.conn.execute("SELECT ts_start, ts_end, label, boot_id FROM labels"))
            for ts_start, ts_end, label, notes, boot_id in validated:
                key = (ts_start, ts_end, label, boot_id)
                if key in existing:
                    skipped += 1
                    continue
                self.conn.execute(
                    "INSERT INTO labels (ts_start, ts_end, label, notes, boot_id) VALUES (?, ?, ?, ?, ?)",
                    (ts_start, ts_end, label, notes, boot_id),
                )
                existing.add(key)
                inserted += 1
            self.conn.execute("COMMIT")
        except BaseException:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            raise
        return inserted, skipped

    def count_samples(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0])

    def __enter__(self) -> Storage:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        try:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass
        self.conn.close()
