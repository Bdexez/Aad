from __future__ import annotations

import csv
import io
import json
import pathlib
import sqlite3
import tempfile
import unittest
from unittest import mock

from collector.export import export_csv, export_downsampled, export_events, export_jsonl
from collector.main import SCHEMA
from collector.storage import Storage


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = pathlib.Path(self.tmp.name) / "metrics.db"
        self.storage = Storage(self.db, SCHEMA)
        self.addCleanup(self.storage.close)
        self.storage.ensure_columns(["temperature", "note"], {"note": "TEXT"})

    def export(self, **options):
        output = io.StringIO()
        count = export_csv(self.db, output, **options)
        rows = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(count, len(rows))
        for row in rows:
            row["labels_json"] = json.loads(row["labels_json"])
        return rows

    def test_export_preserves_unicode_quotes_nulls_and_duplicate_timestamps(self):
        note = 'été, "chaud"\nventilation'
        self.storage.insert_samples([
            {"ts": 100, "boot_id": "a", "temperature": 42.5, "note": note},
            {"ts": 100, "boot_id": "a", "temperature": None},
        ])
        rows = self.export()
        self.assertEqual(len(rows), 2)
        self.assertNotEqual(rows[0]["sample_id"], rows[1]["sample_id"])
        self.assertEqual(rows[0]["note"], note)
        self.assertEqual(rows[1]["temperature"], "")
        self.assertEqual(rows[0]["labels_json"], [])

    def test_overlapping_labels_keep_one_row_per_sample_and_half_open_boundaries(self):
        self.storage.insert_samples([{"ts": ts, "boot_id": "a"} for ts in (99, 100, 150, 200)])
        first = self.storage.start_label(100, "airflow_blocked", "grille obstruée")
        self.storage.end_label(200, first)
        second = self.storage.start_label(150, "stress_ng", "load")
        rows = self.export()
        self.assertEqual([[item["id"] for item in row["labels_json"]] for row in rows],
                         [[], [first], [first, second], [second]])
        self.assertEqual(rows[1]["labels_json"], [{
            "id": first, "label": "airflow_blocked", "notes": "grille obstruée",
            "ts_start": 100, "ts_end": 200,
        }])

    def test_filters_boot_time_range_and_selected_column_order(self):
        self.storage.insert_samples([
            {"ts": 100, "boot_id": "a"}, {"ts": 150, "boot_id": "a"},
            {"ts": 150, "boot_id": "b"}, {"ts": 200, "boot_id": "a"},
        ])
        rows = self.export(boot_id="a", since=100, until=200, columns=["boot_id", "ts"])
        self.assertEqual(list(rows[0]), ["boot_id", "ts", "labels_json"])
        self.assertEqual([row["ts"] for row in rows], ["100", "150"])

    def test_invalid_columns_and_ranges_produce_no_partial_output(self):
        for options in ({"columns": ["missing"]}, {"columns": ["ts; DROP TABLE samples"]},
                        {"columns": []}, {"columns": ["ts", "ts"]},
                        {"since": 100, "until": 100}, {"since": 200, "until": 100}):
            with self.subTest(options=options):
                output = io.StringIO()
                with self.assertRaises(ValueError):
                    export_csv(self.db, output, **options)
                self.assertEqual(output.getvalue(), "")

    def test_missing_database_is_not_created(self):
        missing = self.db.parent / "missing.db"
        with self.assertRaises(sqlite3.OperationalError):
            export_csv(missing, io.StringIO())
        self.assertFalse(missing.exists())

    def test_legacy_database_is_read_without_migrating_it(self):
        legacy = self.db.parent / "legacy.db"
        with sqlite3.connect(legacy) as conn:
            conn.executescript(
                "CREATE TABLE samples (ts INTEGER PRIMARY KEY, boot_id TEXT NOT NULL);"
                "CREATE TABLE labels (id INTEGER PRIMARY KEY, ts_start INTEGER,"
                " ts_end INTEGER, label TEXT, notes TEXT);"
                "INSERT INTO samples VALUES (100, 'boot');"
            )
        conn.close()
        before = legacy.read_bytes()
        output = io.StringIO()
        self.assertEqual(export_csv(legacy, output), 1)
        self.assertEqual(legacy.read_bytes(), before)
        self.assertEqual(next(csv.DictReader(io.StringIO(output.getvalue())))["boot_id"], "boot")

    def test_sqlite_uri_metacharacters_in_the_filename_are_escaped(self):
        self.storage.insert_samples([{"ts": 1, "boot_id": "a"}])
        self.storage.close()
        special = self.db.with_name("metrics?mode=rw#test.db")
        self.db.rename(special)
        self.assertEqual(export_csv(special, io.StringIO()), 1)

    def test_concurrent_label_changes_do_not_change_the_export_snapshot(self):
        self.storage.insert_samples([{"ts": ts, "boot_id": "a"} for ts in (100, 200)])
        storage = self.storage

        class ConcurrentOutput(io.StringIO):
            changed = False

            def write(self, value):
                if not self.changed:
                    self.changed = True
                    storage.start_label(0, "added_during_export")
                return super().write(value)

        output = ConcurrentOutput()
        self.assertEqual(export_csv(self.db, output), 2)
        rows = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual([json.loads(row["labels_json"]) for row in rows], [[], []])
        self.assertEqual(len(self.storage.open_labels()), 1)

    def test_output_failure_closes_the_read_connection(self):
        connection = sqlite3.connect(self.db, isolation_level=None)
        output = mock.Mock()
        output.write.side_effect = OSError("destination full")
        with mock.patch("collector.export.sqlite3.connect", return_value=connection):
            with self.assertRaisesRegex(OSError, "destination full"):
                export_csv(self.db, output)
        with self.assertRaises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")

    def test_empty_export_still_has_a_header(self):
        output = io.StringIO()
        self.assertEqual(export_csv(self.db, output), 0)
        self.assertIn("sample_id,ts,boot_id,temperature,note,labels_json\n", output.getvalue())

    def test_export_jsonl_preserves_native_types_nulls_and_labels(self):
        self.storage.insert_samples([
            {"ts": 100, "boot_id": "a", "temperature": 42.5, "note": "ok"},
            {"ts": 200, "boot_id": "a", "temperature": None, "note": None},
        ])
        w = self.storage.start_label(100, "normal", "baseline")
        self.storage.end_label(150, w)
        output = io.StringIO()
        self.assertEqual(export_jsonl(self.db, output), 2)
        records = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(records[0]["temperature"], 42.5)
        self.assertEqual(records[0]["labels"][0]["label"], "normal")
        self.assertIsNone(records[1]["temperature"])
        self.assertEqual(records[1]["labels"], [])

    def test_jsonl_uses_null_for_nonfinite_measurements(self):
        self.storage.insert_samples([{"ts": 100, "boot_id": "a", "temperature": float("inf"), "note": "legacy"}])
        target = io.StringIO()
        export_jsonl(self.db, target)
        row = json.loads(target.getvalue())
        self.assertIsNone(row["temperature"])
        self.assertEqual(row["note"], "legacy")

    def test_export_events_supports_csv_jsonl_and_filters(self):
        self.storage.add_event(100, "kmsg", "gpu_reset", "critical", "hang", "b:1")
        self.storage.add_event(200, "collector", "start", "info", "period=1.0s")
        self.storage.add_event(300, "kmsg", "mce", "error", "corrected", "b:2")

        csv_out = io.StringIO()
        self.assertEqual(export_events(self.db, csv_out, fmt="csv", source="kmsg"), 2)
        rows = list(csv.DictReader(io.StringIO(csv_out.getvalue())))
        self.assertEqual([r["kind"] for r in rows], ["gpu_reset", "mce"])

        jsonl_out = io.StringIO()
        self.assertEqual(
            export_events(self.db, jsonl_out, fmt="jsonl", since=100, until=300, severity="critical"),
            1,
        )
        records = [json.loads(line) for line in jsonl_out.getvalue().splitlines()]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["kind"], "gpu_reset")
        self.assertEqual(records[0]["ts"], 100)

    def test_export_downsampled_aggregates_numeric_columns_per_bucket_and_boot(self):
        self.storage.insert_samples([
            {"ts": 1000, "boot_id": "a", "temperature": 40.0, "note": "x"},
            {"ts": 1500, "boot_id": "a", "temperature": 50.0, "note": "y"},
            {"ts": 2200, "boot_id": "a", "temperature": 70.0},
            {"ts": 1200, "boot_id": "b", "temperature": 30.0},
        ])
        out = io.StringIO()
        self.assertEqual(export_downsampled(self.db, out, bucket_ms=1000, fmt="jsonl"), 3)
        records = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(records, [
            {"bucket_ts": 1000, "boot_id": "a", "sample_count": 2, "temperature": 45.0},
            {"bucket_ts": 1000, "boot_id": "b", "sample_count": 1, "temperature": 30.0},
            {"bucket_ts": 2000, "boot_id": "a", "sample_count": 1, "temperature": 70.0},
        ])
        with self.assertRaises(ValueError):
            export_downsampled(self.db, io.StringIO(), bucket_ms=0)
        with self.assertRaises(ValueError):
            export_downsampled(self.db, io.StringIO(), bucket_ms=1000, columns=["note"])

    def test_downsample_uses_computed_buckets_when_source_has_a_reserved_name(self):
        self.storage.ensure_columns(["bucket_ts"])
        self.storage.insert_samples([
            {"ts": 1100, "boot_id": "a", "bucket_ts": 9000, "temperature": 40.0},
            {"ts": 1900, "boot_id": "a", "bucket_ts": 2000, "temperature": 50.0},
        ])
        target = io.StringIO()
        with self.assertRaisesRegex(ValueError, "bucket_ts"):
            export_downsampled(self.db, target, bucket_ms=1000)
        self.assertEqual(target.getvalue(), "")
        count = export_downsampled(self.db, target, bucket_ms=1000, fmt="jsonl", columns=["temperature"])
        self.assertEqual(count, 1)
        self.assertEqual(json.loads(target.getvalue()), {
            "bucket_ts": 1000, "boot_id": "a", "sample_count": 2, "temperature": 45.0,
        })

    def test_downsample_keeps_exact_integer_buckets_near_sqlite_timestamp_limits(self):
        earliest = -(1 << 63)
        latest = (1 << 63) - 1
        timestamps = [earliest, earliest + 1, earliest + 2, -3, -1, 0, latest]
        self.storage.insert_samples([{"ts": ts, "boot_id": "a", "temperature": 42.0} for ts in timestamps])
        target = io.StringIO()
        export_downsampled(self.db, target, bucket_ms=3, fmt="jsonl")
        rows = [json.loads(line) for line in target.getvalue().splitlines()]
        expect = {}
        for ts in timestamps:
            bucket = ts // 3 * 3
            expect[bucket] = expect.get(bucket, 0) + 1
        self.assertEqual([(row["bucket_ts"], row["sample_count"]) for row in rows], sorted(expect.items()))
        self.assertTrue(all(type(row["bucket_ts"]) is int for row in rows))

    def test_downsample_averages_only_finite_numeric_measurements(self):
        self.storage.insert_samples([
            {"ts": 1100, "boot_id": "a", "temperature": 40.0},
            {"ts": 1200, "boot_id": "a", "temperature": "broken"},
            {"ts": 1300, "boot_id": "a", "temperature": float("inf")},
        ])
        target = io.StringIO()
        export_downsampled(self.db, target, bucket_ms=1000, fmt="jsonl")
        self.assertEqual(json.loads(target.getvalue())["temperature"], 40.0)
        self.assertEqual(json.loads(target.getvalue())["sample_count"], 3)

    def test_exclude_columns_works_in_csv_and_jsonl_and_rejects_conflict(self):
        self.storage.insert_samples([{"ts": 100, "boot_id": "a", "temperature": 42.5, "note": "ok"}])
        out = io.StringIO()
        export_jsonl(self.db, out, exclude_columns=["note"])
        rec = json.loads(out.getvalue().splitlines()[0])
        self.assertIn("temperature", rec)
        self.assertNotIn("note", rec)
        with self.assertRaises(ValueError):
            export_csv(self.db, io.StringIO(), columns=["ts"], exclude_columns=["note"])
