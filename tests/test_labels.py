from __future__ import annotations

from contextlib import closing, redirect_stderr, redirect_stdout
import io
import json
import pathlib
import sqlite3
import tempfile
import unittest
from unittest import mock

from collector import label as label_module
from collector.main import SCHEMA
from collector.storage import Storage


class LabelsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = pathlib.Path(self.tmp.name) / "metrics.db"
        self.storage = Storage(self.db, SCHEMA)
        self.addCleanup(self.storage.close)

    def cli(self, *args, db=None):
        with mock.patch("sys.argv", ["label", "--db", str(db or self.db), *args]), \
             redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
            label_module.main()
        return stdout.getvalue(), stderr.getvalue()

    def test_blank_labels_are_rejected_and_surrounding_space_is_removed(self):
        for value in ("", " \t\n "):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.storage.start_label(100, value)
        self.storage.start_label(100, " normal ")
        self.assertEqual(self.storage.open_labels()[0][2], "normal")

    def test_end_all_is_atomic_when_one_window_starts_after_the_end(self):
        self.storage.start_label(100, "normal")
        self.storage.start_label(200, "gaming")
        with self.assertRaisesRegex(ValueError, "fin précède"):
            self.storage.end_label(150)
        self.assertEqual(len(self.storage.open_labels()), 2)
        self.assertFalse(self.storage.conn.in_transaction)
        self.assertEqual(self.storage.end_label(300), 2)

    def test_cli_can_end_only_the_annotations_for_the_latest_boot(self):
        self.storage.insert_samples([{"ts": 90, "boot_id": "older"}, {"ts": 150, "boot_id": "latest"}])
        latest = self.storage.start_label(100, "normal", boot_id="latest")
        older = self.storage.start_label(300, "fault", boot_id="older")
        general = self.storage.start_label(100, "ambient")
        with mock.patch.object(label_module, "now_ms", return_value=200):
            output, _ = self.cli("end", "--latest-boot")
        self.assertIn("1 label(s) fermé(s)", output)
        rows = {row[0]: row for row in self.storage.list_labels(include_closed=True, include_boot=True)}
        self.assertEqual(rows[latest][2], 200)
        self.assertIsNone(rows[older][2])
        self.assertIsNone(rows[general][2])
        self.assertEqual(self.storage.end_label(400, older, boot_id="latest"), 0)

    def test_ending_a_selected_window_does_not_check_unrelated_windows(self):
        first = self.storage.start_label(100, "normal")
        second = self.storage.start_label(200, "gaming")
        self.assertEqual(self.storage.end_label(150, first), 1)
        self.assertEqual(self.storage.open_labels()[0][0], second)

    def test_invalid_label_id_cannot_close_all_windows(self):
        self.storage.start_label(100, "normal")
        for label_id in (0, -1):
            with self.subTest(label_id=label_id), self.assertRaises(ValueError):
                self.storage.end_label(200, label_id)
        self.assertEqual(len(self.storage.open_labels()), 1)

    def test_history_includes_notes_and_both_boundaries(self):
        first = self.storage.start_label(100, "normal", "baseline")
        second = self.storage.start_label(200, "gaming")
        self.storage.end_label(200, first)
        self.assertEqual(self.storage.list_labels(), [(second, 200, None, "gaming", "")])
        self.assertEqual(self.storage.list_labels(include_closed=True), [
            (first, 100, 200, "normal", "baseline"), (second, 200, None, "gaming", ""),
        ])

    def test_cli_can_show_closed_labels_without_hiding_open_ones(self):
        first = self.storage.start_label(100, "airflow_blocked", "intake")
        self.storage.end_label(200, first)
        self.storage.start_label(300, "gaming")
        output, _ = self.cli("list")
        self.assertNotIn("airflow_blocked", output)
        output, _ = self.cli("list", "--all")
        self.assertIn("airflow_blocked", output)
        self.assertIn("intake", output)
        self.assertIn("gaming", output)
        self.assertIn("en cours", output)

    def test_cli_does_not_create_a_missing_database_when_listing_or_ending(self):
        missing = self.db.parent / "typo.db"
        for command in ("list", "end"):
            with self.subTest(command=command), self.assertRaises(SystemExit) as error:
                self.cli(command, db=missing)
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(missing.exists())

    def test_cli_rejects_blank_labels_before_creating_a_database(self):
        missing = self.db.parent / "blank.db"
        with self.assertRaises(SystemExit) as error:
            self.cli("start", " \t ", db=missing)
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(missing.exists())

    def test_cli_reports_invalid_end_without_closing_the_window(self):
        self.storage.start_label(100, "normal")
        with mock.patch.object(label_module, "now_ms", return_value=50):
            with self.assertRaises(SystemExit) as error:
                self.cli("end")
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(len(self.storage.open_labels()), 1)

    def test_cli_list_supports_argv_json_and_label_filter(self):
        first = self.storage.start_label(100, "airflow_blocked", "intake")
        self.storage.end_label(200, first)
        self.storage.start_label(300, "gaming", "run")
        with redirect_stdout(io.StringIO()) as out:
            label_module.main(["--db", str(self.db), "list", "--all", "--label", "airflow_blocked", "--json"])
        payload = json.loads(out.getvalue())
        self.assertEqual(payload, [{
            "id": first, "ts_start": 100, "ts_end": 200, "label": "airflow_blocked", "notes": "intake",
        }])

    def test_cli_note_and_delete_update_and_remove_labels_safely(self):
        first = self.storage.start_label(100, "normal", "old")
        with redirect_stdout(io.StringIO()) as out:
            label_module.main(["--db", str(self.db), "note", str(first), "-n", "updated"])
        self.assertIn("mises à jour", out.getvalue())
        self.assertEqual(self.storage.list_labels(include_closed=True)[0][4], "updated")

        with redirect_stdout(io.StringIO()) as out:
            label_module.main(["--db", str(self.db), "delete", str(first)])
        self.assertIn("supprimé", out.getvalue())
        self.assertEqual(self.storage.list_labels(include_closed=True), [])

        for cmd in (("note", "999", "-n", "x"), ("delete", "999"), ("delete", "0")):
            with self.subTest(cmd=cmd), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                label_module.main(["--db", str(self.db), *cmd])
            self.assertEqual(err.exception.code, 2)

    def test_import_rejects_unrepresentable_timestamps_without_inserting_partial_labels(self):
        path = self.db.with_suffix(".json")
        path.write_text(json.dumps([
            {"ts_start": 10, "label": "valid"}, {"ts_start": 1 << 63, "label": "invalid"},
        ]))
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exc:
            label_module.main(["--db", str(self.db), "import", str(path)])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("ts_start", err.getvalue())
        self.assertEqual(self.storage.list_labels(include_closed=True), [])
        self.assertEqual(label_module.human((1 << 63) - 1), f"{(1 << 63) - 1} ms")

    def test_invalid_boot_scope_does_not_create_a_database(self):
        missing = self.db.with_name("missing.db")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            label_module.main(["--db", str(missing), "start", "normal", "--boot", " "])
        self.assertEqual(exc.exception.code, 2)
        self.assertFalse(missing.exists())

    def test_invalid_import_leaves_a_new_database_unpublished(self):
        missing = self.db.with_name("missing.db")
        entries = self.db.with_suffix(".json")
        entries.write_text(json.dumps([
            {"ts_start": 100, "label": "normal", "boot_id": "valid"},
            {"ts_start": 100, "label": "normal", "boot_id": 0},
        ]))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            label_module.main(["--db", str(missing), "import", str(entries)])
        self.assertEqual(exc.exception.code, 2)
        self.assertFalse(missing.exists())

    def test_cli_selects_and_round_trips_annotation_boot_scopes(self):
        self.storage.insert_samples([{"ts": 100, "boot_id": "latest"}])
        with mock.patch.object(label_module, "now_ms", return_value=100), redirect_stdout(io.StringIO()):
            label_module.main(["--db", str(self.db), "start", "normal", "--boot", "older"])
            label_module.main(["--db", str(self.db), "start", "normal", "--latest-boot"])
        with redirect_stdout(io.StringIO()) as out:
            label_module.main(["--db", str(self.db), "list", "--json"])
        self.assertEqual([row["boot_id"] for row in json.loads(out.getvalue())], ["older", "latest"])

        exported = self.db.with_suffix(".json")
        with redirect_stdout(io.StringIO()):
            label_module.main(["--db", str(self.db), "export", "--output", str(exported)])
            copied = self.db.with_name("copied.db")
            label_module.main(["--db", str(copied), "import", str(exported)])
        with Storage(copied, SCHEMA) as storage:
            self.assertEqual([row[-1] for row in storage.list_labels(include_boot=True)], ["older", "latest"])

    def test_label_list_and_export_leave_legacy_database_unchanged(self):
        legacy = self.db.with_name("legacy.db")
        with closing(sqlite3.connect(legacy)) as conn:
            conn.executescript(
                "CREATE TABLE labels (id INTEGER PRIMARY KEY, ts_start INTEGER, ts_end INTEGER, label TEXT, notes TEXT);"
                "INSERT INTO labels VALUES (1, 1000, NULL, 'normal', 'legacy');"
                "INSERT INTO labels VALUES (2, 2000, 3000, 'fault', 'closed');"
            )
        original = legacy.read_bytes()
        listing, _ = self.cli("list", "--json", db=legacy)
        exported, _ = self.cli("export", db=legacy)
        self.assertEqual(json.loads(listing), [
            {"id": 1, "ts_start": 1000, "ts_end": None, "label": "normal", "notes": "legacy"},
        ])
        self.assertEqual([row["label"] for row in json.loads(exported)], ["normal", "fault"])
        self.assertEqual(legacy.read_bytes(), original)

    def test_list_and_export_can_select_annotations_for_one_boot_and_label(self):
        self.storage.insert_samples([{"ts": 100, "boot_id": "older"}, {"ts": 200, "boot_id": "latest"}])
        for label, boot in [("fault", "older"), ("normal", "latest"), ("fault", "latest"), ("fault", None)]:
            self.storage.start_label(100, label, boot_id=boot)

        listing, _ = self.cli("list", "--boot", "older", "--json")
        self.assertEqual([(row["boot_id"], row["label"]) for row in json.loads(listing)], [("older", "fault")])
        exported, _ = self.cli("export", "--latest-boot", "--label", "fault")
        self.assertEqual([(row["boot_id"], row["label"]) for row in json.loads(exported)], [("latest", "fault")])

    def test_export_and_idempotent_import_roundtrip(self):
        first = self.storage.start_label(100, "normal", "baseline")
        self.storage.end_label(200, first)
        self.storage.start_label(300, "airflow_blocked", "en cours")

        exported = self.db.with_name("labels.json")
        label_module.main(["--db", str(self.db), "export", "--output", str(exported)])
        self.assertEqual(len(json.loads(exported.read_text(encoding="utf-8"))), 2)

        other_db = self.db.with_name("other.db")
        with redirect_stdout(io.StringIO()) as out:
            label_module.main(["--db", str(other_db), "import", str(exported)])
        self.assertIn("2 label(s) importé(s), 0 doublon(s)", out.getvalue())

        # Ré-import idempotent
        with redirect_stdout(io.StringIO()) as out:
            label_module.main(["--db", str(other_db), "import", str(exported)])
        self.assertIn("0 label(s) importé(s), 2 doublon(s)", out.getvalue())
