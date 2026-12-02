from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from collector import html_report as html_module
from collector.html_report import render_html_report, write_html_report
from collector.main import SCHEMA
from collector.storage import Storage


class HtmlReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = pathlib.Path(self.tmp.name) / "metrics.db"
        self.storage = Storage(self.db, SCHEMA)
        self.addCleanup(self.storage.close)
        self.storage.ensure_columns(["temp_c", "stuck"])

    def test_renders_self_contained_html_with_svg_sparklines_and_escapes_title(self):
        self.storage.insert_samples([
            {"ts": 1000, "boot_id": "a", "temp_c": 42.0, "stuck": 1.0},
            {"ts": 2000, "boot_id": "a", "temp_c": 55.0, "stuck": 1.0},
            {"ts": 3000, "boot_id": "a", "temp_c": 48.0, "stuck": 1.0},
        ])
        self.storage.add_event(2000, "kmsg", "thermal_trip", "critical", "hot")
        doc = render_html_report(self.db, title="<script>alert(1)</script>")
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", doc)
        self.assertNotIn("<script>", doc)
        self.assertIn("<polyline", doc)
        self.assertIn("temp_c", doc)
        self.assertIn("constante", doc)
        self.assertIn("thermal_trip", doc)

    def test_write_and_cli_refuse_to_overwrite_existing_file(self):
        self.storage.insert_samples([{"ts": 1000, "boot_id": "a", "temp_c": 40.0}])
        out_path = self.db.with_suffix(".html")
        with redirect_stdout(io.StringIO()) as out:
            html_module.main(["--db", str(self.db), "--output", str(out_path)])
        self.assertTrue(out_path.exists())
        self.assertIn(str(out_path), out.getvalue())

        with self.assertRaises(FileExistsError):
            write_html_report(self.db, out_path)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            html_module.main(["--db", str(self.db), "--output", str(out_path)])
        self.assertEqual(exc.exception.code, 2)

    def test_report_sections_agree_while_collection_writes(self):
        self.storage.insert_samples([
            {"ts": 1000, "boot_id": "a", "temp_c": 40.0},
            {"ts": 2000, "boot_id": "a", "temp_c": 45.0},
        ])
        analyze = html_module.analyze_dataset

        def append_then_analyze(db, **scope):
            self.storage.insert_samples([{"ts": 3000, "boot_id": "a", "temp_c": 50.0}])
            return analyze(db, **scope)

        with patch.object(html_module, "analyze_dataset", append_then_analyze):
            doc = render_html_report(self.db)
        self.assertIn("<code>temp_c</code></td><td>2 / 2</td>", doc)
        self.assertEqual(self.storage.count_samples(), 3)

    def test_embeds_detected_episodes_when_baseline_label_is_provided(self):
        rows = [
            {"ts": 1000 * (i + 1), "boot_id": "a", "temp_c": 49.0 + (i % 3)} for i in range(6)
        ] + [
            {"ts": 10000 + 1000 * i, "boot_id": "a", "temp_c": 90.0} for i in range(4)
        ]
        self.storage.insert_samples(rows)
        norm = self.storage.start_label(1000, "normal")
        self.storage.end_label(7000, norm)
        doc = render_html_report(self.db, baseline_label="normal", since=8000, threshold=4.0, min_samples=3)
        self.assertIn("Épisodes anormaux détectés (1)", doc)
        self.assertIn("temp_c (z=", doc)

    def test_renders_physical_bounds_violations_table_when_present(self):
        self.storage.ensure_columns(["cpu_util"])
        self.storage.insert_samples([{"ts": 1000, "boot_id": "a", "cpu_util": 1.8}])
        doc = render_html_report(self.db)
        self.assertIn("Violations de bornes physiques (1)", doc)
        self.assertIn("cpu_util", doc)

    def test_report_handles_invalid_numeric_readings_in_statistics_and_sparklines(self):
        self.storage.insert_samples([
            {"ts": 1000, "boot_id": "a", "temp_c": 40.0},
            {"ts": 2000, "boot_id": "a", "temp_c": 50.0},
            {"ts": 3000, "boot_id": "a", "temp_c": "broken"},
            {"ts": 4000, "boot_id": "a", "temp_c": float("inf")},
        ])
        doc = render_html_report(self.db)
        self.assertIn("<td>2 / 4 (2 invalide(s))</td>", doc)
        self.assertIn("<polyline", doc)

    def test_sparklines_keep_finite_coordinates_across_extreme_readings(self):
        self.storage.insert_samples([
            {"ts": ts, "boot_id": "a", "temp_c": value}
            for ts, value in [(1, -1.7e308), (2, 0), (3, 1.7e308)]
        ])
        doc = render_html_report(self.db)
        self.assertIn('points="2.0,26.0 80.0,14.0 158.0,2.0"', doc)

    def test_sparklines_bound_points_for_irregular_and_duplicate_timestamps(self):
        self.storage.insert_samples([
            {"ts": ts, "boot_id": "a", "temp_c": value}
            for value, ts in enumerate(range(101, 106))
        ] + [
            {"ts": 110, "boot_id": "b", "temp_c": value}
            for value in range(5)
        ])
        options = dict(since=None, until=None, max_points=3)
        first = html_module._fetch_sparklines(self.db, boot_id="a", **options)
        duplicates = html_module._fetch_sparklines(self.db, boot_id="b", **options)
        self.assertEqual(first["temp_c"], [0.5, 2.5, 4.0])
        self.assertEqual(duplicates["temp_c"], [2.0])


    def test_renders_quality_alerts_for_single_boot_labels(self):
        self.storage.insert_samples([
            {"ts": 1000, "boot_id": "boot-1", "temp_c": 40.0},
            {"ts": 5000, "boot_id": "boot-2", "temp_c": 85.0},
        ])
        wid = self.storage.start_label(4500, "only_boot2")
        self.storage.end_label(6000, wid)
        doc = render_html_report(self.db)
        self.assertIn("Alertes qualité", doc)
        self.assertIn("only_boot2", doc)


if __name__ == "__main__":
    unittest.main()
