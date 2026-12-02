from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import pathlib
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from collector import merge as merge_module
from collector.backup import verify_database
from collector.main import SCHEMA
from collector.merge import merge_databases
from collector.storage import Storage


class MergeDatabasesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.db1 = self.root / "part1.db"
        self.db2 = self.root / "part2.db"

        with Storage(self.db1, SCHEMA) as s1:
            s1.register_boot("b1", 1000, "6.12")
            s1.ensure_columns(["temp_c", "note"], {"note": "TEXT"})
            s1.insert_samples([{"ts": 1000, "boot_id": "b1", "temp_c": 45.0, "note": "a"}])
            s1.add_event(1000, "kmsg", "mce", "error", "err", "b1:1")
            w = s1.start_label(1000, "normal", "ref")
            s1.end_label(2000, w)

        with Storage(self.db2, SCHEMA) as s2:
            s2.register_boot("b1", 1000, "6.12")
            s2.register_boot("b2", 5000, "6.12")
            s2.ensure_columns(["temp_c", "fan_rpm"])
            s2.insert_samples([{"ts": 5000, "boot_id": "b2", "temp_c": 60.0, "fan_rpm": 1200.0}])
            # Même dedup -> ignoré ; nouvel événement -> inséré
            s2.add_event(1000, "kmsg", "mce", "error", "err", "b1:1", boot_id="b1")
            s2.add_event(5000, "kmsg", "thermal_trip", "critical", "hot", "b2:1", boot_id="b2")
            # Même label -> ignoré
            w = s2.start_label(1000, "normal", "ref")
            s2.end_label(2000, w)

    def test_merges_heterogeneous_schemas_and_deduplicates_boots_events_and_labels(self):
        dest = self.root / "merged.db"
        res = merge_databases([self.db1, self.db2], dest)
        self.assertEqual(res["samples"], 2)
        self.assertEqual(res["boots"], 2)
        self.assertEqual(res["events_inserted"], 2)
        self.assertEqual(res["events_skipped"], 1)
        self.assertEqual(res["labels_inserted"], 1)
        self.assertEqual(res["labels_skipped"], 1)
        self.assertEqual(res["columns"], ["fan_rpm", "note", "temp_c"])
        self.assertTrue(verify_database(dest)["ok"])
        with sqlite3.connect(dest) as conn:
            self.assertEqual(conn.execute("SELECT boot_id FROM events ORDER BY ts").fetchall(), [("b1",), ("b2",)])
        conn.close()

    def test_rejects_type_conflicts_and_existing_destination(self):
        conflict = self.root / "conflict.db"
        with Storage(conflict, SCHEMA) as sc:
            sc.ensure_columns(["temp_c"], {"temp_c": "TEXT"})
        dest = self.root / "out.db"
        with self.assertRaisesRegex(ValueError, "conflit de type"):
            merge_databases([self.db1, conflict], dest)
        self.assertFalse(dest.exists())

        dest.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            merge_databases([self.db1, self.db2], dest)

    def test_schema_and_rows_come_from_the_same_snapshot_when_source_changes(self):
        ensure_columns = Storage.ensure_columns

        def add_sensor_during_merge(target, fields, types):
            ensure_columns(active, ["new_sensor"])
            active.insert_samples([{"ts": 6000, "boot_id": "b2", "new_sensor": 70.0}])
            ensure_columns(target, fields, types)

        with Storage(self.db2, SCHEMA) as active, patch.object(Storage, "ensure_columns", add_sensor_during_merge):
            result = merge_databases([self.db1, self.db2], self.root / "merged.db")
        self.assertEqual(result["samples"], 2)
        self.assertEqual(result["columns"], ["fan_rpm", "note", "temp_c"])
        self.assertEqual(verify_database(self.db2)["counts"]["samples"], 2)

    def test_refuses_the_same_source_under_multiple_paths(self):
        alias = self.root / "alias.db"
        alias.symlink_to(self.db1)
        dest = self.root / "merged.db"
        with self.assertRaisesRegex(ValueError, "plusieurs fois"):
            merge_databases([self.db1, alias], dest)
        self.assertFalse(dest.exists())

    def test_merge_keeps_a_destination_created_before_publication(self):
        dest = self.root / "merged.db"
        insert = Storage._insert_sample_rows

        def append_with_competing_output(target, columns, rows):
            if not dest.exists():
                dest.write_bytes(b"competing output")
            return insert(target, columns, rows)

        with patch.object(Storage, "_insert_sample_rows", append_with_competing_output):
            with self.assertRaises(FileExistsError):
                merge_databases([self.db1, self.db2], dest)
        self.assertEqual(dest.read_bytes(), b"competing output")
        self.assertEqual(list(self.root.glob(".aad-*")), [])

    def test_keeps_the_earliest_boot_start_when_sources_are_supplied_out_of_order(self):
        with Storage(self.db2, SCHEMA) as storage:
            storage.conn.execute("UPDATE boots SET ts_first=3000 WHERE boot_id='b1'")
        dest = self.root / "merged.db"
        result = merge_databases([self.db2, self.db1], dest)
        self.assertEqual(result["boots"], 2)
        with sqlite3.connect(dest) as conn:
            self.assertEqual(conn.execute("SELECT ts_first FROM boots WHERE boot_id='b1'").fetchone()[0], 1000)
        conn.close()

    def test_merge_preserves_distinct_label_scopes_at_the_same_timestamp(self):
        for path, boot in [(self.db1, "b1"), (self.db2, "b2")]:
            with Storage(path, SCHEMA) as storage:
                storage.end_label(2000, storage.start_label(1000, "scoped", boot_id=boot))
        dest = self.root / "merged.db"
        result = merge_databases([self.db1, self.db2], dest)
        self.assertEqual((result["labels_inserted"], result["labels_skipped"]), (3, 1))
        with sqlite3.connect(dest) as conn:
            self.assertEqual(conn.execute("SELECT boot_id FROM labels WHERE label='scoped' ORDER BY boot_id").fetchall(),
                             [("b1",), ("b2",)])
        conn.close()

    def test_cli_json_and_validation(self):
        dest = self.root / "cli_merged.db"
        with redirect_stdout(io.StringIO()) as out:
            merge_module.main(["--output", str(dest), "--json", str(self.db1), str(self.db2)])
        self.assertEqual(json.loads(out.getvalue())["samples"], 2)

        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            merge_module.main(["--output", str(self.root / "x.db"), str(self.db1)])
        self.assertEqual(exc.exception.code, 2)

    def test_merges_legacy_ts_primary_key_database_without_migrating_source(self):
        legacy = self.root / "legacy.db"
        with sqlite3.connect(legacy) as conn:
            conn.executescript(
                "CREATE TABLE samples (ts INTEGER PRIMARY KEY, boot_id TEXT NOT NULL,"
                " temp_c DOUBLE PRECISION, note VARCHAR(30));"
                "CREATE TABLE boots (boot_id TEXT PRIMARY KEY, ts_first INTEGER NOT NULL, kernel TEXT, notes TEXT);"
                "CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL,"
                " source TEXT NOT NULL, kind TEXT NOT NULL, severity TEXT, message TEXT);"
                "CREATE TABLE labels (id INTEGER PRIMARY KEY AUTOINCREMENT, ts_start INTEGER NOT NULL,"
                " ts_end INTEGER, label TEXT NOT NULL, notes TEXT);"
                "INSERT INTO boots VALUES ('legacy-boot', 500, '6.6', NULL);"
                "INSERT INTO samples VALUES (500, 'legacy-boot', 38.5, 'legacy');"
                "INSERT INTO events (ts, source, kind, severity, message) VALUES (500, 'kmsg', 'mce', 'error', 'old');"
            )
        conn.close()
        before = legacy.read_bytes()
        dest = self.root / "merged_legacy.db"
        res = merge_databases([legacy, self.db1], dest)
        self.assertEqual(res["samples"], 2)
        self.assertEqual(res["events_inserted"], 2)
        self.assertEqual(legacy.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
