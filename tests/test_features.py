from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import pathlib
import statistics
import tempfile
import unittest

from collector import features as features_module
from collector.features import decode_throttle_mask, export_features
from collector.main import SCHEMA
from collector.storage import Storage


class FeatureEngineeringTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = pathlib.Path(self.tmp.name) / "metrics.db"
        self.storage = Storage(self.db, SCHEMA)
        self.addCleanup(self.storage.close)
        self.storage.ensure_columns(["temp_c", "gpu_throttle_mask", "note"], {"note": "TEXT"})

    def test_decode_throttle_mask_handles_flags_and_nulls(self):
        decoded = decode_throttle_mask(0x04 | 0x40)  # power_cap + hw_thermal
        self.assertEqual(decoded["gpu_throttle_power_cap"], 1)
        self.assertEqual(decoded["gpu_throttle_hw_thermal"], 1)
        self.assertEqual(decoded["gpu_throttle_idle"], 0)
        self.assertTrue(all(v is None for v in decode_throttle_mask(None).values()))
        self.assertTrue(all(v is None for v in decode_throttle_mask(4.5).values()))

    def test_deltas_and_rolling_reset_across_boots_without_imputing_nulls(self):
        self.storage.insert_samples([
            {"ts": 1000, "boot_id": "a", "temp_c": 40.0, "gpu_throttle_mask": 0.0},
            {"ts": 3000, "boot_id": "a", "temp_c": 50.0, "gpu_throttle_mask": 0x40},
            {"ts": 4000, "boot_id": "a", "temp_c": None, "gpu_throttle_mask": None},
            {"ts": 1000, "boot_id": "b", "temp_c": 30.0, "gpu_throttle_mask": 0x01},
        ])
        out = io.StringIO()
        count = export_features(
            self.db, out, fmt="jsonl", rolling=2, deltas=True, decode_throttle=True,
        )
        self.assertEqual(count, 4)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        # Tick 0 (boot a): pas de delta ni de std glissant
        self.assertIsNone(rows[0]["temp_c_delta"])
        self.assertEqual(rows[0]["temp_c_roll2_mean"], 40.0)
        self.assertIsNone(rows[0]["temp_c_roll2_std"])
        self.assertEqual(rows[0]["gpu_throttle_hw_thermal"], 0)
        # Tick 1 (boot a): +10°C en 2s => rate=5.0 °C/s
        self.assertAlmostEqual(rows[1]["temp_c_delta"], 10.0)
        self.assertAlmostEqual(rows[1]["temp_c_rate_s"], 5.0)
        self.assertAlmostEqual(rows[1]["temp_c_roll2_mean"], 45.0)
        self.assertEqual(rows[1]["gpu_throttle_hw_thermal"], 1)
        # Tick 2 (boot a): temp_c=None -> delta=None, mask=None -> flag=None
        self.assertIsNone(rows[2]["temp_c_delta"])
        self.assertIsNone(rows[2]["gpu_throttle_hw_thermal"])
        # Tick 3 (boot b): état réinitialisé au changement de boot
        self.assertIsNone(rows[3]["temp_c_delta"])
        self.assertEqual(rows[3]["temp_c_roll2_mean"], 30.0)
        self.assertEqual(rows[3]["gpu_throttle_idle"], 1)

    def test_temporal_features_follow_acquisition_order_and_reset_on_clock_regression(self):
        observations = [(1000, 40.0), (3000, 50.0), (2000, 70.0), (4000, 75.0)]
        self.storage.insert_samples([{"ts": ts, "boot_id": "a", "temp_c": value} for ts, value in observations])
        output = io.StringIO()
        export_features(self.db, output, fmt="jsonl", columns=["temp_c"], deltas=True, rolling=2)
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([row["ts"] for row in rows], [1000, 3000, 2000, 4000])
        self.assertIsNone(rows[2]["temp_c_delta"])
        self.assertEqual(rows[2]["temp_c_roll2_mean"], 70.0)
        self.assertEqual(rows[3]["temp_c_rate_s"], 2.5)

    def test_feature_export_breaks_temporal_windows_after_a_sampling_gap(self):
        readings = [(1000, 40.0), (3000, 50.0), (5501, 70.0), (6501, 75.0)]
        self.storage.insert_samples([{"ts": ts, "boot_id": "a", "temp_c": value} for ts, value in readings])
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            features_module.main([
                "--db", str(self.db), "--columns", "temp_c", "--format", "jsonl",
                "--deltas", "--rolling", "2", "--max-gap-ms", "2000",
            ])
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([row["temp_c_delta"] for row in rows], [None, 10.0, None, 5.0])
        self.assertEqual([row["temp_c_roll2_mean"] for row in rows], [40.0, 45.0, 70.0, 72.5])
        self.assertIsNone(rows[2]["temp_c_roll2_std"])
        self.assertEqual(rows[3]["temp_c_rate_s"], 5.0)

    def test_cli_exports_csv_and_rejects_invalid_rolling_window(self):
        self.storage.insert_samples([
            {"ts": 1000, "boot_id": "a", "temp_c": 40.0},
            {"ts": 2000, "boot_id": "a", "temp_c": 45.0},
        ])
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            features_module.main(["--db", str(self.db), "--columns", "temp_c", "--deltas", "--rolling", "2"])
        self.assertIn("temp_c_delta,temp_c_rate_s,temp_c_roll2_mean,temp_c_roll2_std,labels_json", out.getvalue())
        self.assertIn("2 mesure(s)", err.getvalue())

        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            features_module.main(["--db", str(self.db), "--rolling", "1"])
        self.assertEqual(exc.exception.code, 2)

    def test_rolling_statistics_match_sample_std_across_evictions_and_missing_values(self):
        history = [None] * 5 + [1_000_000_000 + i % 7 for i in range(50)] + [None] * 5
        history[15] = None
        for size in (2, 5, 16):
            rolling = features_module._RollingStats(size)
            for index, value in enumerate(history):
                mean, stdev = rolling.append(value)
                present = [v for v in history[max(0, index - size + 1):index + 1] if v is not None]
                if present:
                    self.assertAlmostEqual(mean, statistics.mean(present), places=5)
                else:
                    self.assertIsNone(mean)
                if len(present) > 1:
                    self.assertAlmostEqual(stdev, statistics.stdev(present), places=5)
                else:
                    self.assertIsNone(stdev)

    def test_chronological_split_ratios_assign_ordered_train_val_test(self):
        self.storage.insert_samples([
            {"ts": 1000 * (i + 1), "boot_id": "a", "temp_c": 40.0 + i} for i in range(10)
        ])
        out = io.StringIO()
        self.assertEqual(
            export_features(self.db, out, fmt="jsonl", columns=["temp_c"], split_ratios=(0.6, 0.2, 0.2)),
            10,
        )
        splits = [json.loads(line)["split"] for line in out.getvalue().splitlines()]
        self.assertEqual(splits, ["train"] * 6 + ["val"] * 2 + ["test"] * 2)
        with self.assertRaises(ValueError):
            export_features(self.db, io.StringIO(), split_ratios=(0.0, 0.0, 0.0))

        isolated = io.StringIO()
        export_features(
            self.db, isolated, fmt="jsonl", columns=["temp_c"], deltas=True, rolling=2,
            split_ratios=(0.6, 0.2, 0.2), reset_on_split=True,
        )
        rows = [json.loads(line) for line in isolated.getvalue().splitlines()]
        self.assertEqual([row["split"] for row in rows], splits)
        self.assertEqual([index for index, row in enumerate(rows) if row["temp_c_delta"] is None], [0, 6, 8])
        self.assertEqual([rows[index]["temp_c_roll2_mean"] for index in (0, 6, 8)], [40.0, 46.0, 48.0])
        with self.assertRaisesRegex(ValueError, "--reset-on-split nécessite --split-ratios"):
            export_features(self.db, io.StringIO(), reset_on_split=True)

    def test_exclude_columns_drops_selected_metrics_and_rejects_columns_conflict(self):
        self.storage.insert_samples([{"ts": 1000, "boot_id": "a", "temp_c": 42.0, "gpu_throttle_mask": 0.0}])
        out = io.StringIO()
        export_features(self.db, out, fmt="jsonl", exclude_columns=["gpu_throttle_mask"])
        rec = json.loads(out.getvalue().splitlines()[0])
        self.assertIn("temp_c", rec)
        self.assertNotIn("gpu_throttle_mask", rec)
        with self.assertRaises(ValueError):
            export_features(self.db, io.StringIO(), columns=["temp_c"], exclude_columns=["gpu_throttle_mask"])

    def test_splits_follow_timestamps_across_boots_and_keep_ties_together(self):
        self.storage.insert_samples([
            {"ts": 1000, "boot_id": "z", "temp_c": 40.0},
            {"ts": 2000, "boot_id": "z", "temp_c": 41.0},
            {"ts": 2000, "boot_id": "a", "temp_c": 45.0},
            {"ts": 3000, "boot_id": "a", "temp_c": 46.0},
        ])
        out = io.StringIO()
        export_features(self.db, out, fmt="jsonl", columns=["temp_c"], split_ratios=(2, 1, 1))
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([(r["boot_id"], r["ts"], r["split"]) for r in rows], [
            ("a", 2000, "val"), ("a", 3000, "test"), ("z", 1000, "train"), ("z", 2000, "val"),
        ])

    def test_boot_splits_keep_interleaved_measurements_in_their_boot_partition(self):
        observations = [(100, "z"), (110, "a"), (120, "b"), (130, "a"), (140, "b"), (150, "z")]
        self.storage.insert_samples([{"ts": ts, "boot_id": boot, "temp_c": 40.0} for ts, boot in observations])
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            features_module.main([
                "--db", str(self.db), "--format", "jsonl", "--split-by", "boot", "--split-ratios", "0.7", "0.15", "0.15",
            ])
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual({(row["boot_id"], row["split"]) for row in rows}, {("z", "train"), ("a", "val"), ("b", "test")})

    def test_feature_export_rejects_ambiguous_column_names_before_writing(self):
        self.storage.ensure_columns(["temp_c_delta", "labels"])
        for fmt, kwargs, expected in (
            ("csv", {"deltas": True, "columns": ["temp_c", "temp_c_delta"]}, "temp_c_delta"),
            ("jsonl", {"columns": ["temp_c", "labels"]}, "labels"),
        ):
            with self.subTest(fmt=fmt):
                target = io.StringIO()
                with self.assertRaisesRegex(ValueError, expected):
                    export_features(self.db, target, fmt=fmt, **kwargs)
                self.assertEqual(target.getvalue(), "")

    def test_feature_export_keeps_invalid_legacy_values_missing(self):
        self.storage.insert_samples([
            {"ts": 1000, "boot_id": "a", "temp_c": "broken"},
            {"ts": 2000, "boot_id": "a", "temp_c": float("inf")},
            {"ts": 3000, "boot_id": "a", "temp_c": 40.0},
        ])
        target = io.StringIO()
        export_features(self.db, target, fmt="jsonl", columns=["temp_c"], deltas=True, rolling=2)
        rows = [json.loads(line) for line in target.getvalue().splitlines()]
        self.assertEqual([row["temp_c"] for row in rows], [None, None, 40.0])
        self.assertEqual([row["temp_c_delta"] for row in rows], [None, None, None])
        self.assertEqual([row["temp_c_roll2_mean"] for row in rows], [None, None, 40.0])


    def test_per_boot_zscore_normalizes_each_boot_independently(self):
        self.storage.insert_samples([
            {"ts": 1000, "boot_id": "a", "temp_c": 40.0},
            {"ts": 2000, "boot_id": "a", "temp_c": 50.0},
            {"ts": 3000, "boot_id": "a", "temp_c": 60.0},
            {"ts": 1000, "boot_id": "b", "temp_c": 80.0},
            {"ts": 2000, "boot_id": "b", "temp_c": 90.0},
            {"ts": 3000, "boot_id": "b", "temp_c": 100.0},
        ])
        out = io.StringIO()
        export_features(self.db, out, fmt="jsonl", columns=["temp_c"], per_boot_zscore=True)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        # 50°C dans boot a et 90°C dans boot b sont tous deux exactement à z = 0.0
        self.assertAlmostEqual(rows[1]["temp_c_z_boot"], 0.0)
        self.assertAlmostEqual(rows[4]["temp_c_z_boot"], 0.0)
        self.assertAlmostEqual(rows[0]["temp_c_z_boot"], -1.0)
        self.assertAlmostEqual(rows[5]["temp_c_z_boot"], 1.0)

    def test_ema_alpha_smooths_per_boot_and_preserves_nulls(self):
        self.storage.insert_samples([
            {"ts": 1000, "boot_id": "a", "temp_c": 40.0},
            {"ts": 2000, "boot_id": "a", "temp_c": 60.0},
            {"ts": 3000, "boot_id": "a", "temp_c": None},
            {"ts": 1000, "boot_id": "b", "temp_c": 30.0},
        ])
        out = io.StringIO()
        export_features(self.db, out, fmt="jsonl", columns=["temp_c"], ema_alpha=0.5)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertAlmostEqual(rows[0]["temp_c_ema"], 40.0)
        self.assertAlmostEqual(rows[1]["temp_c_ema"], 50.0)
        self.assertIsNone(rows[2]["temp_c_ema"])
        self.assertAlmostEqual(rows[3]["temp_c_ema"], 30.0)
        with self.assertRaises(ValueError):
            export_features(self.db, io.StringIO(), ema_alpha=0.0)


if __name__ == "__main__":
    unittest.main()
