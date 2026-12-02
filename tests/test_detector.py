from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
import math
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from collector import detector as detector_module
from collector.detector import benchmark_configs, check_model_compatibility, detect_anomalies, tune_threshold
from collector.main import SCHEMA
from collector.storage import Storage


class BaselineDetectorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = pathlib.Path(self.tmp.name) / "metrics.db"
        self.storage = Storage(self.db, SCHEMA)
        self.addCleanup(self.storage.close)
        self.storage.ensure_columns(["temp_c", "fan_rpm", "stuck", "note"], {"note": "TEXT"})

    def seed_experiment(self):
        # 10 mesures normales autour de 50°C / 1200 RPM
        rows = []
        temps = [48.0, 49.0, 50.0, 51.0, 52.0, 49.0, 50.0, 51.0, 48.0, 52.0]
        fans = [1180.0, 1190.0, 1200.0, 1210.0, 1220.0, 1195.0, 1205.0, 1200.0, 1185.0, 1215.0]
        for i, (t, f) in enumerate(zip(temps, fans)):
            rows.append({"ts": 1000 * (i + 1), "boot_id": "a", "temp_c": t, "fan_rpm": f, "stuck": 5.0})
        # 1 pic isolé de 1 tick (doit être filtré par min_samples=3)
        rows.append({"ts": 11000, "boot_id": "a", "temp_c": 90.0, "fan_rpm": 1200.0, "stuck": 5.0})
        # 2 ticks normaux
        rows.append({"ts": 12000, "boot_id": "a", "temp_c": 50.0, "fan_rpm": 1200.0, "stuck": 5.0})
        rows.append({"ts": 13000, "boot_id": "a", "temp_c": 51.0, "fan_rpm": 1200.0, "stuck": 5.0})
        # Épisode d'anomalie thermique de 4 ticks (flux d'air obstrué)
        for i, t in enumerate((82.0, 85.0, 88.0, 86.0)):
            rows.append({"ts": 14000 + i * 1000, "boot_id": "a", "temp_c": t, "fan_rpm": 1200.0, "stuck": 5.0})
        self.storage.insert_samples(rows)

        norm = self.storage.start_label(1000, "normal")
        self.storage.end_label(11000, norm)
        anom = self.storage.start_label(14000, "airflow_blocked")
        self.storage.end_label(18000, anom)

    def test_detects_episode_explains_top_contributor_and_evaluates_f1(self):
        self.seed_experiment()
        res = detect_anomalies(
            self.db,
            baseline_label="normal",
            since=11000,
            eval_label="airflow_blocked",
            threshold=4.0,
            min_samples=3,
        )
        self.assertEqual(res["baseline"]["samples"], 10)
        self.assertEqual(res["baseline"]["features_used"], 2)
        self.assertEqual(res["baseline"]["features_skipped"], ["stuck"])
        self.assertEqual(res["columns"], ["temp_c", "fan_rpm"])
        self.assertEqual(res["scored_mask_sha256"], sha256(bytes([1] * 7)).hexdigest())
        self.assertEqual(len(res["episodes"]), 1)

        ep = res["episodes"][0]
        self.assertEqual(ep["boot_id"], "a")
        self.assertEqual(ep["ts_start"], 14000)
        self.assertEqual(ep["ts_end"], 17000)
        self.assertEqual(ep["sample_count"], 4)
        self.assertEqual(ep["top_contributors"][0]["column"], "temp_c")
        self.assertGreater(ep["top_contributors"][0]["peak_z"], 10.0)
        self.assertEqual(ep["top_contributors"][0]["observed_at_peak"], 88.0)

        ev = res["evaluation"]
        self.assertEqual((ev["tp"], ev["fp"], ev["fn"], ev["tn"]), (4, 0, 0, 3))
        self.assertAlmostEqual(ev["precision"], 1.0)
        self.assertAlmostEqual(ev["recall"], 1.0)
        self.assertAlmostEqual(ev["f1"], 1.0)

    def test_episodes_attach_correlated_events_within_margin(self):
        self.seed_experiment()
        self.storage.add_event(1000, "kmsg", "unrelated", "info", "too early")
        self.storage.add_event(15500, "kmsg", "gpu_reset", "error", boot_id="other-boot")
        self.storage.add_event(15500, "kmsg", "thermal_trip", "critical", "core temp high")
        self.storage.add_event(16000, "kmsg", "mce", "error", boot_id="a")
        res = detect_anomalies(
            self.db, baseline_label="normal", since=11000, threshold=4.0, min_samples=3, event_margin_ms=2000,
        )
        events = res["episodes"][0]["events"]
        self.assertEqual([(e["ts"], e["kind"]) for e in events], [(15500, "thermal_trip"), (16000, "mce")])

    def test_scoring_reports_coverage_and_episode_filtered_metrics_by_boot(self):
        self.seed_experiment()
        self.storage.insert_samples([
            {"ts": 20000, "boot_id": "b", "temp_c": 90.0},
            {"ts": 21000, "boot_id": "b"},
        ])
        args = [
            "--db", str(self.db), "--baseline-label", "normal", "--since", "11000",
            "--eval-label", "airflow_blocked", "--by-boot",
        ]
        with redirect_stdout(io.StringIO()) as out:
            detector_module.main([*args, "--json"])
        first, second = json.loads(out.getvalue())["boots"]
        self.assertEqual((first["boot_id"], first["anomalous_samples"], first["evaluation"]["tp"]), ("a", 4, 4))
        self.assertEqual((second["boot_id"], second["scored_samples"], second["anomalous_samples"]), ("b", 1, 0))
        self.assertEqual((second["evaluation"]["tn"], second["evaluation"]["scored_only"]["tn"]), (2, 1))
        with redirect_stdout(io.StringIO()) as out:
            detector_module.main(args)
        self.assertIn("boot=b couverture=1/2 alertes=0", out.getvalue())

    def test_event_margin_stays_within_sqlite_timestamp_bounds(self):
        self.seed_experiment()
        limit = (1 << 63) - 1
        self.storage.insert_samples([{"ts": limit - 1, "boot_id": "a", "temp_c": 85.0, "fan_rpm": 1200.0}])
        self.storage.add_event(limit, "kmsg", "thermal_trip", "critical", "core temp high", boot_id="a")
        res = detect_anomalies(
            self.db, baseline_label="normal", since=limit - 1, threshold=4.0, min_samples=1, event_margin_ms=5000,
        )
        episode, = res["episodes"]
        event, = episode["events"]
        self.assertEqual((event["ts"], event["kind"]), (limit, "thermal_trip"))

    def test_baseline_and_z_scores_support_extreme_finite_sensor_values(self):
        self.storage.insert_samples([
            {"ts": 1, "boot_id": "a", "temp_c": 1e308, "fan_rpm": 0.0, "stuck": -9.1e307},
            {"ts": 2, "boot_id": "a", "temp_c": 1.5e308, "fan_rpm": 0.0, "stuck": 9.1e307},
            {"ts": 3, "boot_id": "a", "temp_c": 1.5e308, "fan_rpm": 1e-200},
            {"ts": 4, "boot_id": "a", "temp_c": -1e308, "fan_rpm": 1e-200, "stuck": 0.0},
        ])
        self.storage.end_label(4, self.storage.start_label(1, "normal"))
        result = detect_anomalies(self.db, baseline_label="normal", since=4, min_samples=1, threshold=4)
        self.assertEqual(result["baseline"]["features_used"], 3)
        episode, = result["episodes"]
        contributor = episode["top_contributors"][0]
        self.assertEqual(contributor["column"], "temp_c")
        self.assertLess(contributor["peak_z"], -8)
        self.assertTrue(math.isfinite(contributor["peak_z"]))

    def test_episode_recall_counts_only_annotations_with_target_samples(self):
        self.seed_experiment()
        self.storage.insert_samples([
            {"ts": 19500, "boot_id": "other", "temp_c": 85.0},
            {"ts": 21500, "boot_id": "a", "temp_c": 85.0},
            {"ts": 25500, "boot_id": "a", "temp_c": 85.0},
        ])
        for start, end in [(18500, 19000), (19000, 20000), (21000, 22000), (25000, 26000)]:
            self.storage.end_label(end, self.storage.start_label(start, "airflow_blocked"))
        self.storage.end_label(20500, self.storage.start_label(11000, "validation"))

        result = detect_anomalies(
            self.db, baseline_label="normal", boot_id="a", since=11000, until=24000,
            target_label="validation", eval_label="airflow_blocked",
        )

        self.assertEqual(result["evaluation"]["gt_windows"], 1)
        self.assertEqual(result["evaluation"]["matched_gt_windows"], 1)
        self.assertEqual(result["evaluation"]["episode_recall"], 1.0)

    def test_episode_matching_requires_positive_samples_in_the_detected_run(self):
        self.seed_experiment()
        self.storage.insert_samples([
            {"ts": 20000, "boot_id": "a", "temp_c": 85.0},
            {"ts": 22000, "boot_id": "a", "temp_c": 85.0},
            {"ts": 21000, "boot_id": "b", "temp_c": 50.0},
        ])
        self.storage.end_label(21500, self.storage.start_label(20500, "held_out_fault"))
        result = detect_anomalies(
            self.db, baseline_label="normal", since=20000, columns=["temp_c"], min_samples=2,
            eval_label="held_out_fault",
        )
        metrics = result["evaluation"]
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (0, 2, 1))
        self.assertEqual(metrics["false_positive_rate"], 1.0)
        self.assertEqual((metrics["detected_episodes"], metrics["gt_windows"]), (1, 1))
        self.assertEqual((metrics["matched_episodes"], metrics["matched_gt_windows"]), (0, 0))
        self.assertEqual(metrics["episode_f1"], 0.0)

    def test_scoped_evaluation_labels_do_not_mark_other_boots(self):
        self.seed_experiment()
        self.storage.conn.execute("UPDATE labels SET boot_id='a' WHERE label='airflow_blocked'")
        self.storage.insert_samples([{"ts": 14000, "boot_id": "b", "temp_c": 85.0}])
        metrics = detect_anomalies(
            self.db, baseline_label="normal", boot_id="b", min_samples=1, eval_label="airflow_blocked",
        )["evaluation"]
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["gt_windows"]), (0, 1, 0))

    def test_explicit_negative_label_excludes_unknown_and_conflicting_episodes(self):
        self.seed_experiment()
        self.storage.insert_samples([
            {"ts": 20000 + i * 1000, "boot_id": "a", "temp_c": value}
            for i, value in enumerate([85.0, 50.0, 85.0, 50.0, 85.0])
        ])
        for start, label in [(20000, "fault"), (21000, "confirmed_normal"),
                             (24000, "fault"), (24000, "confirmed_normal")]:
            self.storage.end_label(start + 1000, self.storage.start_label(start, label))
        evaluation = detect_anomalies(
            self.db, baseline_label="normal", since=20000, columns=["temp_c"], min_samples=1,
            eval_label="fault", negative_label="confirmed_normal",
        )["evaluation"]
        self.assertEqual((evaluation["tp"], evaluation["fp"], evaluation["fn"], evaluation["tn"]), (1, 0, 0, 1))
        self.assertEqual((evaluation["unlabelled_samples"], evaluation["conflicting_samples"]), (2, 1))
        self.assertEqual((evaluation["detected_episodes"], evaluation["evaluated_episodes"], evaluation["gt_windows"]), (3, 1, 1))
        self.assertEqual(evaluation["episode_f1"], 1.0)
        args = [
            "--db", str(self.db), "--baseline-label", "normal", "--since", "20000",
            "--columns", "temp_c", "--min-samples", "1", "--eval-label", "fault",
            "--negative-label", "confirmed_normal", "--thresholds", "4", "--json",
        ]
        with redirect_stdout(io.StringIO()) as out:
            detector_module.main([*args, "--tune-threshold"])
        tuning = json.loads(out.getvalue())
        self.assertEqual((tuning["best"]["tp"], tuning["best"]["fp"], tuning["best"]["evaluated_episodes"]), (1, 0, 1))
        self.assertEqual((tuning["unlabelled_samples"], tuning["conflicting_samples"]), (2, 1))
        with redirect_stdout(io.StringIO()) as out:
            detector_module.main([*args, "--benchmark"])
        self.assertTrue(all(run["best_f1"] == 1.0 for run in json.loads(out.getvalue())["runs"]))

    def test_f1_is_zero_for_missed_anomalies_and_undefined_without_positives(self):
        self.seed_experiment()
        result = detect_anomalies(
            self.db, baseline_label="normal", since=11000, eval_label="airflow_blocked", threshold=100,
        )["evaluation"]
        self.assertEqual(result["fn"], 4)
        self.assertEqual(result["f1"], 0.0)
        self.assertEqual(result["episode_f1"], 0.0)

        result = detect_anomalies(
            self.db, baseline_label="normal", until=11000, eval_label="airflow_blocked", threshold=100,
        )["evaluation"]
        self.assertIsNone(result["f1"])
        self.assertIsNone(result["episode_f1"])

    def test_rms_and_smoothing_stay_finite_for_large_numeric_readings(self):
        self.seed_experiment()
        self.storage.insert_samples([
            {"ts": 20000 + i * 1000, "boot_id": "a", "temp_c": 1e308} for i in range(4)
        ])
        result = detect_anomalies(
            self.db, baseline_label="normal", since=20000, columns=["temp_c"], score_mode="rms", smooth=4,
        )
        episode = result["episodes"][0]
        self.assertEqual(episode["sample_count"], 4)
        self.assertTrue(math.isfinite(episode["peak_score"]))
        self.assertTrue(math.isfinite(episode["mean_rms_z"]))
        self.assertGreater(episode["peak_score"], 1e307)

    def test_detector_ignores_invalid_numeric_values_in_reference_and_target(self):
        self.seed_experiment()
        self.storage.insert_samples([
            {"ts": 9500, "boot_id": "a", "temp_c": "broken"},
            {"ts": 10000, "boot_id": "a", "temp_c": float("inf")},
            {"ts": 18000, "boot_id": "a", "temp_c": "broken"},
            {"ts": 19000, "boot_id": "a", "temp_c": 85.0},
        ])
        self.storage.end_label(20000, self.storage.start_label(18000, "airflow_blocked"))
        options = dict(baseline_label="normal", since=18000, columns=["temp_c"], min_samples=1, eval_label="airflow_blocked")
        result = detect_anomalies(self.db, **options)
        self.assertEqual([(ep["ts_start"], ep["sample_count"]) for ep in result["episodes"]], [(19000, 1)])
        self.assertEqual((result["target"]["scored_samples"], result["target"]["unscored_samples"]), (1, 1))
        self.assertEqual(result["evaluation"]["unscored_positives"], 1)
        self.assertEqual(result["evaluation"]["f1"], 2 / 3)
        self.assertEqual(result["evaluation"]["scored_only"]["f1"], 1.0)
        tuned = tune_threshold(self.db, **options, thresholds=[4.0])
        self.assertEqual((tuned["best"]["tp"], tuned["best"]["fn"]), (1, 1))
        self.assertEqual((tuned["scored_samples"], tuned["unscored_positives"]), (1, 1))

    def test_boot_boundary_splits_episodes_and_std_fallback_works_when_mad_is_zero(self):
        # 5 zéros et 1 valeur à 1.0 -> median=0, mad=0, std>0 (repli sur std).
        self.storage.insert_samples([
            {"ts": 1000, "boot_id": "a", "temp_c": 0.0},
            {"ts": 2000, "boot_id": "a", "temp_c": 0.0},
            {"ts": 3000, "boot_id": "a", "temp_c": 0.0},
            {"ts": 4000, "boot_id": "a", "temp_c": 0.0},
            {"ts": 5000, "boot_id": "a", "temp_c": 1.0},
            # 2 pics sur boot a et 2 pics sur boot b -> séparés en 2 épisodes distincts.
            {"ts": 6000, "boot_id": "a", "temp_c": 10.0},
            {"ts": 7000, "boot_id": "a", "temp_c": 10.0},
            {"ts": 8000, "boot_id": "b", "temp_c": 10.0},
            {"ts": 9000, "boot_id": "b", "temp_c": 10.0},
        ])
        res = detect_anomalies(
            self.db,
            baseline_since=1000,
            baseline_until=6000,
            since=6000,
            threshold=3.0,
            min_samples=2,
        )
        self.assertEqual([ep["boot_id"] for ep in res["episodes"]], ["a", "b"])

    def test_validation_and_cli_modes(self):
        self.seed_experiment()
        with self.assertRaises(ValueError):
            detect_anomalies(self.db, baseline_label="unknown")
        with self.assertRaises(ValueError):
            detect_anomalies(self.db, baseline_label="normal", threshold=0.0)
        with self.assertRaises(ValueError):
            detect_anomalies(self.db, baseline_label="normal", columns=["note"])

        with redirect_stdout(io.StringIO()) as out:
            detector_module.main([
                "--db", str(self.db), "--baseline-label", "normal",
                "--since", "11000", "--eval-label", "airflow_blocked",
            ])
        self.assertIn("Épisodes  : 1", out.getvalue())
        self.assertIn("f1=1.000", out.getvalue())

        with redirect_stdout(io.StringIO()) as out:
            detector_module.main([
                "--db", str(self.db), "--baseline-label", "normal",
                "--target-label", "airflow_blocked", "--json",
            ])
        payload = json.loads(out.getvalue())
        self.assertEqual(len(payload["episodes"]), 1)

        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exc:
            detector_module.main(["--db", str(self.db)])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("référence", err.getvalue())

        invalid_modes = (
            ["--export-curve", str(self.db.with_suffix(".csv"))],
            ["--thresholds", "3.0"],
            ["--tune-threshold", "--eval-label", "airflow_blocked", "--export-labels", "unused.json"],
        )
        for flags in invalid_modes:
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                detector_module.main(["--db", str(self.db), "--baseline-label", "normal", *flags])
            self.assertEqual(exc.exception.code, 2)

    def test_scoring_and_calibration_split_at_large_gaps_and_clock_regressions(self):
        self.seed_experiment()
        self.storage.insert_samples([
            {"ts": ts, "boot_id": "a", "temp_c": 85.0}
            for ts in [20000, 21000, 25000, 26000, 24000, 24500]
        ])
        self.storage.end_label(27000, self.storage.start_label(20000, "airflow_blocked"))
        kwargs = dict(baseline_label="normal", since=20000, eval_label="airflow_blocked", smooth=3)
        default = detect_anomalies(self.db, **kwargs)
        self.assertEqual([(ep["ts_start"], ep["ts_end"]) for ep in default["episodes"]], [(20000, 26000)])

        actual = detect_anomalies(self.db, **kwargs, max_gap_ms=2000, min_samples=2)
        self.assertEqual([(ep["ts_start"], ep["ts_end"]) for ep in actual["episodes"]], [
            (20000, 21000), (25000, 26000), (24000, 24500),
        ])
        tuned = tune_threshold(self.db, **kwargs, thresholds=[4.0], max_gap_ms=2000, min_samples=2)
        self.assertEqual(tuned["best"]["episodes"], len(actual["episodes"]))
        self.assertEqual(tuned["best"]["tp"], actual["evaluation"]["tp"])

    def test_scoring_and_calibration_clear_smoothing_after_an_unscored_tick(self):
        self.seed_experiment()
        self.storage.insert_samples([
            {"ts": 20000, "boot_id": "a", "temp_c": 85.0},
            {"ts": 21000, "boot_id": "a", "temp_c": None},
            {"ts": 22000, "boot_id": "a", "temp_c": 50.0},
        ])
        self.storage.end_label(21000, self.storage.start_label(20000, "airflow_blocked"))
        kwargs = dict(
            baseline_label="normal", since=20000, eval_label="airflow_blocked",
            columns=["temp_c"], smooth=3, min_samples=1,
        )
        actual = detect_anomalies(self.db, **kwargs)
        self.assertEqual([ep["ts_start"] for ep in actual["episodes"]], [20000])
        tuned = tune_threshold(self.db, **kwargs, thresholds=[4.0])
        self.assertEqual(tuned["best"]["fp"], 0)

    def test_save_and_load_baseline_model_roundtrip_and_no_overwrite(self):
        self.seed_experiment()
        model_path = self.db.with_name("baseline.json")
        first = detect_anomalies(
            self.db, baseline_label="normal", since=11000, save_model=model_path,
        )
        self.assertTrue(model_path.exists())
        # Refus d'écraser un modèle existant
        with self.assertRaises(FileExistsError):
            detect_anomalies(self.db, baseline_label="normal", since=11000, save_model=model_path)

        second = detect_anomalies(
            self.db, load_model=model_path, since=11000, eval_label="airflow_blocked",
        )
        self.assertEqual(len(second["episodes"]), len(first["episodes"]))
        self.assertAlmostEqual(second["evaluation"]["f1"], 1.0)
        self.assertEqual(second["baseline"]["loaded_from"], str(model_path))

    def test_rejects_malformed_statistical_models_before_scoring(self):
        self.seed_experiment()
        model = self.db.with_suffix(".json")
        detect_anomalies(self.db, baseline_label="normal", save_model=model)
        raw = json.loads(model.read_text())
        cases = (
            ({**raw, "baseline": {"group_by": []}}, "group_by"),
            ({**raw, "features": raw["features"] * 2}, "dupliquées"),
            ({**raw, "features": [{**raw["features"][0], "center": 10**400}]}, "métrique"),
        )
        for data, error in cases:
            with self.subTest(error=error):
                model.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, error):
                    detector_module.load_baseline_model(model)

    def test_control_for_scores_residuals_so_hot_under_load_is_normal_and_hot_at_idle_is_anomalous(self):
        # Relation normale : temp_c ≈ 40 + 40 * cpu_util ± 1°C
        self.storage.ensure_columns(["cpu_util"])
        baseline_rows = []
        loads = [0.0, 0.25, 0.5, 0.75, 1.0, 0.1, 0.4, 0.6, 0.9, 0.2]
        noise = [-0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5]
        for i, (u, eps) in enumerate(zip(loads, noise)):
            baseline_rows.append({
                "ts": 1000 * (i + 1), "boot_id": "a", "cpu_util": u, "temp_c": 40.0 + 40.0 * u + eps,
            })
        # Cible : 3 ticks chauds MAIS sous forte charge (normal !) puis 3 ticks chauds AU REPOS (anomalie !)
        target_rows = [
            {"ts": 20000, "boot_id": "a", "cpu_util": 1.0, "temp_c": 80.5},
            {"ts": 21000, "boot_id": "a", "cpu_util": 1.0, "temp_c": 79.5},
            {"ts": 22000, "boot_id": "a", "cpu_util": 1.0, "temp_c": 80.0},
            {"ts": 23000, "boot_id": "a", "cpu_util": 0.05, "temp_c": 72.0},
            {"ts": 24000, "boot_id": "a", "cpu_util": 0.05, "temp_c": 74.0},
            {"ts": 25000, "boot_id": "a", "cpu_util": 0.05, "temp_c": 73.0},
        ]
        self.storage.insert_samples(baseline_rows + target_rows)
        norm = self.storage.start_label(1000, "normal")
        self.storage.end_label(15000, norm)
        idle_hot = self.storage.start_label(23000, "cooling_fail")
        self.storage.end_label(26000, idle_hot)

        model_path = self.db.with_name("cond_model.json")
        res = detect_anomalies(
            self.db,
            baseline_label="normal",
            since=20000,
            columns=["temp_c"],
            control_for="cpu_util",
            eval_label="cooling_fail",
            threshold=4.0,
            min_samples=3,
            save_model=model_path,
        )
        self.assertEqual(len(res["episodes"]), 1)
        self.assertEqual(res["episodes"][0]["ts_start"], 23000)
        self.assertAlmostEqual(res["evaluation"]["f1"], 1.0)
        # Rechargement du modèle conditionnel
        reloaded = detect_anomalies(
            self.db, load_model=model_path, since=20000, eval_label="cooling_fail",
            threshold=4.0, min_samples=3,
        )
        self.assertAlmostEqual(reloaded["evaluation"]["f1"], 1.0)

    def test_calibration_respects_an_explicit_false_positive_ceiling(self):
        self.seed_experiment()
        options = dict(baseline_label="normal", since=11000, eval_label="airflow_blocked", min_samples=1)
        result = tune_threshold(self.db, **options, thresholds=[4, 50], max_false_positive_rate=0.0)
        self.assertAlmostEqual(result["grid"][0]["false_positive_rate"], 1 / 3)
        self.assertEqual((result["feasible_thresholds"], result["best"]["threshold"]), (1, 50))
        self.assertIsNone(tune_threshold(self.db, **options, thresholds=[4], max_false_positive_rate=0.0)["best"])

        with redirect_stdout(io.StringIO()) as out:
            detector_module.main([
                "--db", str(self.db), "--baseline-label", "normal", "--since", "11000",
                "--eval-label", "airflow_blocked", "--min-samples", "1", "--tune-threshold",
                "--thresholds", "4", "--max-fpr", "0",
            ])
        self.assertIn("aucun seuil admissible", out.getvalue())
        self.assertIsNone(benchmark_configs(self.db, **options, thresholds=[4], max_false_positive_rate=0)["best"])

    def test_tune_threshold_selects_optimal_f1_threshold(self):
        self.seed_experiment()
        tuned = tune_threshold(
            self.db,
            baseline_label=" normal ",
            eval_label=" airflow_blocked ",
            since=11000,
            thresholds=[1.0, 4.0, 50.0],
            min_samples=3,
        )
        self.assertEqual(tuned["best"]["threshold"], 4.0)
        self.assertEqual(tuned["eval_label"], "airflow_blocked")
        self.assertAlmostEqual(tuned["best"]["f1"], 1.0)

        with redirect_stdout(io.StringIO()) as out:
            detector_module.main([
                "--db", str(self.db), "--baseline-label", "normal",
                "--since", "11000", "--eval-label", "airflow_blocked",
                "--tune-threshold", "--thresholds", "2.0", "4.0",
            ])
        self.assertIn("meilleur seuil", out.getvalue())

        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            detector_module.main(["--db", str(self.db), "--baseline-label", "normal", "--tune-threshold"])
        self.assertEqual(exc.exception.code, 2)

    def test_tuning_and_benchmark_honor_cli_column_exclusions(self):
        self.seed_experiment()
        args = [
            "--db", str(self.db), "--baseline-label", "normal", "--since", "11000",
            "--eval-label", "airflow_blocked", "--exclude-columns", "temp_c", "--json",
        ]
        with redirect_stdout(io.StringIO()) as out:
            detector_module.main([*args, "--tune-threshold"])
        self.assertEqual(json.loads(out.getvalue())["best"]["fn"], 4)

        with redirect_stdout(io.StringIO()) as out:
            detector_module.main([*args, "--benchmark"])
        self.assertTrue(all(run["best_recall"] == 0.0 for run in json.loads(out.getvalue())["runs"]))

    def test_normal_calibration_uses_disjoint_samples_and_excludes_quantile_ties(self):
        self.seed_experiment()
        self.storage.insert_samples([
            {"ts": 20000 + i * 1000, "boot_id": "a", "temp_c": value}
            for i, value in enumerate([50.0, 51.0, 51.0, 52.0])
        ])
        self.storage.end_label(24000, self.storage.start_label(20000, "normal"))
        common = dict(baseline_label="normal", target_label="normal", since=20000, columns=["temp_c"])
        with self.assertRaisesRegex(ValueError, "partagent des mesures"):
            tune_threshold(self.db, **common, calibration_quantile=0.75)

        with redirect_stdout(io.StringIO()) as out:
            detector_module.main([
                "--db", str(self.db), "--baseline-label", "normal", "--baseline-until", "11000",
                "--target-label", "normal", "--since", "20000", "--columns", "temp_c",
                "--calibrate-quantile", "0.75", "--json",
            ])
        calibrated = json.loads(out.getvalue())
        self.assertEqual(calibrated["scored_samples"], 4)
        self.assertEqual((calibrated["calibration_alerts"], calibrated["calibration_alert_rate"]), (1, 0.25))
        self.assertEqual(calibrated["threshold"], math.nextafter(calibrated["quantile_score"], math.inf))
        result = detect_anomalies(
            self.db, **common, baseline_until=11000, threshold=calibrated["threshold"], min_samples=1,
        )
        self.assertEqual(result["target"]["anomalous_samples"], 1)
        above_max = tune_threshold(self.db, **common, baseline_until=11000, calibration_quantile=1.0)
        self.assertGreater(above_max["threshold"], calibrated["threshold"])
        self.assertEqual(above_max["calibration_alerts"], 0)

        for start in (1000, 23000):
            self.storage.end_label(start + 1000, self.storage.start_label(start, "maintenance"))
        excluded = tune_threshold(
            self.db, **common, baseline_until=11000, calibration_quantile=0.75, exclude_labels=["maintenance"],
        )
        self.assertEqual(excluded["samples"], 3)
        result = detect_anomalies(
            self.db, **common, baseline_until=11000, exclude_labels=["maintenance"],
        )
        self.assertEqual((result["baseline"]["samples"], result["target"]["samples"]), (9, 4))

    def test_group_by_fits_separate_regime_baselines_and_persists_in_model(self):
        self.storage.ensure_columns(["is_gaming"])
        # Référence : repos (is_gaming=0) ≈ 45°C ± 1, jeu (is_gaming=1) ≈ 75°C ± 1
        rows = [
            {"ts": 1000, "boot_id": "a", "is_gaming": 0.0, "temp_c": 44.0},
            {"ts": 2000, "boot_id": "a", "is_gaming": 0.0, "temp_c": 45.0},
            {"ts": 3000, "boot_id": "a", "is_gaming": 0.0, "temp_c": 46.0},
            {"ts": 4000, "boot_id": "a", "is_gaming": 0.0, "temp_c": 45.0},
            {"ts": 5000, "boot_id": "a", "is_gaming": 1.0, "temp_c": 74.0},
            {"ts": 6000, "boot_id": "a", "is_gaming": 1.0, "temp_c": 75.0},
            {"ts": 7000, "boot_id": "a", "is_gaming": 1.0, "temp_c": 76.0},
            {"ts": 8000, "boot_id": "a", "is_gaming": 1.0, "temp_c": 75.0},
            # Cible : 3 ticks à 75°C EN JEU (normal) puis 3 ticks à 75°C AU REPOS (anomalie)
            {"ts": 10000, "boot_id": "a", "is_gaming": 1.0, "temp_c": 75.5},
            {"ts": 11000, "boot_id": "a", "is_gaming": 1.0, "temp_c": 74.5},
            {"ts": 12000, "boot_id": "a", "is_gaming": 1.0, "temp_c": 75.0},
            {"ts": 13000, "boot_id": "a", "is_gaming": 0.0, "temp_c": 75.0},
            {"ts": 14000, "boot_id": "a", "is_gaming": 0.0, "temp_c": 76.0},
            {"ts": 15000, "boot_id": "a", "is_gaming": 0.0, "temp_c": 74.0},
        ]
        self.storage.insert_samples(rows)
        norm = self.storage.start_label(1000, "normal")
        self.storage.end_label(9000, norm)
        anom = self.storage.start_label(13000, "idle_hot")
        self.storage.end_label(16000, anom)

        model_path = self.db.with_name("regime_model.json")
        res = detect_anomalies(
            self.db, baseline_label="normal", since=10000, columns=["temp_c"],
            group_by="is_gaming", eval_label="idle_hot", threshold=4.0, min_samples=3,
            save_model=model_path,
        )
        self.assertEqual(len(res["episodes"]), 1)
        self.assertEqual(res["episodes"][0]["ts_start"], 13000)
        self.assertAlmostEqual(res["evaluation"]["f1"], 1.0)

        reloaded = detect_anomalies(
            self.db, load_model=model_path, since=10000, eval_label="idle_hot",
            threshold=4.0, min_samples=3,
        )
        self.assertAlmostEqual(reloaded["evaluation"]["f1"], 1.0)
        self.assertAlmostEqual(reloaded["evaluation"]["episode_f1"], 1.0)
        self.assertEqual(reloaded["evaluation"]["matched_gt_windows"], 1)

        tuned = tune_threshold(
            self.db, load_model=model_path, since=10000, eval_label="idle_hot",
            thresholds=[2.0, 4.0, 40.0], min_samples=3,
        )
        self.assertEqual(tuned["best"]["threshold"], 4.0)
        self.assertAlmostEqual(tuned["best"]["f1"], 1.0)

        out_file = self.db.with_name("episodes.json")
        detector_module.main([
            "--db", str(self.db), "--load-model", str(model_path),
            "--since", "10000", "--json", "--output", str(out_file),
        ])
        self.assertEqual(len(json.loads(out_file.read_text(encoding="utf-8"))["episodes"]), 1)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            detector_module.main([
                "--db", str(self.db), "--load-model", str(model_path),
                "--since", "10000", "--json", "--output", str(out_file),
            ])
        self.assertEqual(exc.exception.code, 2)

    def test_rms_score_mode_filters_single_sensor_glitch_and_catches_multivariate_shift(self):
        # 2 capteurs : temp_c (~50 ± 1) et fan_rpm (~1200 ± 10)
        self.seed_experiment()
        # Ajouter un épisode de 3 ticks où seul temp_c dévie de +5 sigma (max=5, rms=5/sqrt(2)≈3.53)
        # puis 3 ticks où les DEUX capteurs dévient de +5 sigma (max=5, rms=5.0).
        self.storage.insert_samples([
            {"ts": 20000, "boot_id": "b", "temp_c": 57.5, "fan_rpm": 1200.0},
            {"ts": 21000, "boot_id": "b", "temp_c": 57.5, "fan_rpm": 1200.0},
            {"ts": 22000, "boot_id": "b", "temp_c": 57.5, "fan_rpm": 1200.0},
            {"ts": 23000, "boot_id": "b", "temp_c": 57.5, "fan_rpm": 1275.0},
            {"ts": 24000, "boot_id": "b", "temp_c": 57.5, "fan_rpm": 1275.0},
            {"ts": 25000, "boot_id": "b", "temp_c": 57.5, "fan_rpm": 1275.0},
        ])
        res_rms = detect_anomalies(
            self.db, baseline_label="normal", boot_id="b",
            score_mode="rms", threshold=4.2, min_samples=3,
        )
        self.assertEqual(res_rms["score_mode"], "rms")
        self.assertEqual(len(res_rms["episodes"]), 1)
        self.assertEqual(res_rms["episodes"][0]["ts_start"], 23000)

        with self.assertRaises(ValueError):
            detect_anomalies(self.db, baseline_label="normal", score_mode="invalid")

    def test_export_scores_writes_per_sample_csv_and_refuses_overwrite(self):
        import csv

        self.seed_experiment()
        self.storage.insert_samples([{"ts": 17000, "boot_id": "a", "temp_c": 85.0, "fan_rpm": 1050.0}])
        scores_csv = self.db.with_name("scores.csv")
        detect_anomalies(
            self.db, baseline_label="normal", since=11000,
            threshold=4.0, min_samples=3, export_scores=scores_csv, include_residuals=True, direction="high",
        )
        with scores_csv.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows[-1]["top_sensor"], "temp_c")
        self.assertEqual(rows[-1]["exceeds_threshold"], "1")
        self.assertEqual([r["ts"] for r in rows[-2:]], ["17000", "17000"])
        self.assertEqual([r["sample_id"] for r in rows[-2:]], ["17", "18"])
        self.assertGreater(float(rows[-1]["residual_temp_c"]), 0)
        self.assertLess(float(rows[-1]["residual_fan_rpm"]), 0)
        with self.assertRaises(FileExistsError):
            detect_anomalies(self.db, baseline_label="normal", since=11000, export_scores=scores_csv)

    def test_roc_and_pr_auc_handle_perfect_tied_and_single_class_cases(self):
        from collector.detector import _roc_pr_auc

        self.assertEqual(_roc_pr_auc([(1.0, False), (2.0, False), (5.0, True), (6.0, True)]), (1.0, 1.0))
        roc_tied, _ = _roc_pr_auc([(3.0, False), (3.0, True)])
        self.assertAlmostEqual(roc_tied, 0.5)
        self.assertEqual(_roc_pr_auc([(1.0, False), (2.0, False)]), (None, None))

        self.seed_experiment()
        res = detect_anomalies(
            self.db, baseline_label="normal", since=11000, eval_label="airflow_blocked",
        )
        self.assertIsNotNone(res["evaluation"]["roc_auc"])
        self.assertIsNotNone(res["evaluation"]["pr_auc"])
        # 1 pic négatif isolé (90°C) devance les 4 positifs (82..88°C) -> AP exacte = (1/2+2/3+3/4+4/5)/4
        self.assertAlmostEqual(res["evaluation"]["pr_auc"], (0.5 + 2 / 3 + 0.75 + 0.8) / 4)

    def test_partial_score_export_is_removed_if_header_cannot_be_written(self):
        self.seed_experiment()
        output = self.db.with_suffix(".csv")
        with patch.object(detector_module.csv, "writer") as writer:
            writer.return_value.writerow.side_effect = OSError("destination full")
            with self.assertRaisesRegex(OSError, "destination full"):
                detect_anomalies(self.db, baseline_label="normal", export_scores=output)
        self.assertFalse(output.exists())

    def test_conflicting_output_paths_are_rejected_before_writing_artifacts(self):
        self.seed_experiment()
        path = self.db.with_suffix(".json")
        with self.assertRaisesRegex(ValueError, "même fichier"):
            detect_anomalies(self.db, baseline_label="normal", save_model=path, export_labels=path)
        self.assertFalse(path.exists())

    def test_benchmark_configs_ranks_strategies_by_auc_and_f1(self):
        self.seed_experiment()
        bench = benchmark_configs(
            self.db, baseline_label="normal", since=11000,
            eval_label="airflow_blocked", thresholds=[2.0, 4.0], min_samples=3,
        )
        self.assertEqual(len(bench["runs"]), 2)
        self.assertIsNotNone(bench["best"])
        with redirect_stdout(io.StringIO()) as out:
            detector_module.main([
                "--db", str(self.db), "--baseline-label", "normal",
                "--since", "11000", "--eval-label", "airflow_blocked",
                "--benchmark", "--thresholds", "2.0", "4.0",
            ])
        self.assertIn("Benchmark (airflow_blocked", out.getvalue())

    def test_benchmark_uses_the_same_target_snapshot_for_every_configuration(self):
        self.seed_experiment()
        mutated = False

        def append_after_first_config(db, **options):
            nonlocal mutated
            result = tune_threshold(db, **options)
            if not mutated:
                self.storage.insert_samples([{"ts": 18000, "boot_id": "a", "temp_c": 50.0}])
                mutated = True
            return result

        with patch.object(detector_module, "tune_threshold", append_after_first_config):
            result = benchmark_configs(self.db, baseline_label="normal", since=11000, eval_label="airflow_blocked")
        self.assertTrue(mutated)
        self.assertEqual([run["scored_samples"] for run in result["runs"]], [7, 7])

    def test_check_model_compatibility_reports_missing_features_and_unseen_groups(self):
        self.seed_experiment()
        model_path = self.db.with_name("check_model.json")
        detect_anomalies(self.db, baseline_label="normal", since=11000, save_model=model_path)
        compat = check_model_compatibility(self.db, model_path)
        self.assertTrue(compat["compatible"])
        self.assertEqual(compat["missing_features"], [])
        scoped = check_model_compatibility(self.db, model_path, since=14000)
        self.assertEqual(scoped["target_samples"], 4)
        self.assertEqual(scoped["feature_observations"], {"temp_c": 4, "fan_rpm": 4})
        empty = check_model_compatibility(self.db, model_path, since=18000)
        self.assertEqual(set(empty["features_without_observations"]), {"temp_c", "fan_rpm"})

        other_db = self.db.with_name("other_empty.db")
        with Storage(other_db, SCHEMA) as other:
            other.ensure_columns(["unrelated"])
        incompat = check_model_compatibility(other_db, model_path)
        self.assertFalse(incompat["compatible"])
        self.assertEqual(set(incompat["missing_features"]), {"temp_c", "fan_rpm"})

        with redirect_stdout(io.StringIO()) as out:
            detector_module.main(["--load-model", str(model_path), "--inspect-model"])
        self.assertIn("temp_c : center=", out.getvalue())

        res_excl = detect_anomalies(
            self.db, baseline_label="normal", since=11000, exclude_columns=["fan_rpm"],
        )
        self.assertEqual(res_excl["baseline"]["features_used"], 1)

        curve_csv = self.db.with_name("curve.csv")
        tune_threshold(
            self.db, baseline_label="normal", since=11000, eval_label="airflow_blocked",
            thresholds=[2.0, 4.0], min_samples=3, export_curve=curve_csv,
        )
        lines = curve_csv.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("threshold,episodes,tp,fp,fn,tn,tpr,fpr,precision,recall,f1"))

        # Lissage --smooth 3 : un pic isolé est atténué, un épisode soutenu reste détecté
        smoothed = detect_anomalies(
            self.db, baseline_label="normal", since=11000,
            smooth=3, threshold=4.0, min_samples=3,
        )
        self.assertEqual(smoothed["smooth"], 3)
        self.assertEqual(len(smoothed["episodes"]), 1)
        tuned_smooth = tune_threshold(
            self.db, baseline_label="normal", since=11000, eval_label="airflow_blocked",
            smooth=2, thresholds=[2.0, 4.0], min_samples=3,
        )
        self.assertIsNotNone(tuned_smooth["best"]["f1"])
        with self.assertRaises(ValueError):
            detect_anomalies(self.db, baseline_label="normal", smooth=0)

    def test_directional_scoring_and_export_labels_roundtrip_into_storage(self):
        self.seed_experiment()
        # Ajouter un épisode froid (20°C) qui doit être ignoré en --direction high
        self.storage.insert_samples([
            {"ts": 30000, "boot_id": "c", "temp_c": 20.0, "fan_rpm": 1200.0},
            {"ts": 31000, "boot_id": "c", "temp_c": 20.0, "fan_rpm": 1200.0},
            {"ts": 32000, "boot_id": "c", "temp_c": 20.0, "fan_rpm": 1200.0},
        ])
        high_only = detect_anomalies(
            self.db, baseline_label="normal", boot_id="c", direction="high", threshold=4.0, min_samples=3,
        )
        self.assertEqual(high_only["episodes"], [])
        low_only = detect_anomalies(
            self.db, baseline_label="normal", boot_id="c", direction="low", threshold=4.0, min_samples=3,
        )
        self.assertEqual(len(low_only["episodes"]), 1)
        self.assertEqual([c["column"] for c in low_only["episodes"][0]["top_contributors"]], ["temp_c"])

        labels_json = self.db.with_name("candidates.json")
        detect_anomalies(
            self.db, baseline_label="normal", since=11000, direction="high",
            threshold=4.0, min_samples=3, export_labels=labels_json, label_name="review_me",
        )
        entries = json.loads(labels_json.read_text(encoding="utf-8"))
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["label"], "review_me")
        self.assertEqual(entries[0]["boot_id"], "a")
        inserted, skipped = self.storage.import_labels(entries)
        self.assertEqual((inserted, skipped), (1, 0))
        self.assertEqual(self.storage.list_labels(include_closed=True, label="review_me", include_boot=True)[0][-1], "a")
        tuned_high = tune_threshold(
            self.db, baseline_label="normal", since=11000, eval_label="airflow_blocked",
            direction="high", thresholds=[2.0, 4.0], min_samples=3,
        )
        self.assertEqual(tuned_high["best"]["threshold"], 4.0)

    def test_leave_one_boot_out_evaluates_cross_boot_generalization(self):
        # Deux boots indépendants portant chacun du normal et une anomalie
        rows = []
        for b_idx, b_name in enumerate(("boot-1", "boot-2")):
            base_ts = (b_idx + 1) * 100_000
            for i in range(6):
                rows.append({"ts": base_ts + i * 1000, "boot_id": b_name, "temp_c": 49.0 + (i % 3)})
            for i in range(4):
                rows.append({"ts": base_ts + 10_000 + i * 1000, "boot_id": b_name, "temp_c": 90.0})
            n_id = self.storage.start_label(base_ts, "normal")
            self.storage.end_label(base_ts + 6000, n_id)
            a_id = self.storage.start_label(base_ts + 10_000, "overheat")
            self.storage.end_label(base_ts + 14_000, a_id)
        self.storage.insert_samples(rows)

        cv = detector_module.leave_one_boot_out(
            self.db, baseline_label="normal", eval_label="overheat",
            columns=["temp_c"], threshold=4.0, min_samples=3,
        )
        self.assertEqual(cv["folds_evaluated"], 2)
        self.assertAlmostEqual(cv["summary"]["mean_f1"], 1.0)
        self.assertAlmostEqual(cv["summary"]["mean_episode_f1"], 1.0)

        with redirect_stdout(io.StringIO()) as out:
            detector_module.main([
                "--db", str(self.db), "--baseline-label", "normal", "--eval-label", "overheat",
                "--columns", "temp_c", "--leave-one-boot-out", "--markdown",
            ])
        self.assertIn("| Boot | Mesures | Épisodes | F1 |", out.getvalue())

    def test_diff_models_compares_saved_baselines_without_db(self):
        self.storage.insert_samples([
            {"ts": 1000 * i, "boot_id": "b1", "temp_c": 49.0 + (i % 3)} for i in range(1, 7)
        ] + [
            {"ts": 50_000 + 1000 * i, "boot_id": "b2", "temp_c": 64.0 + (i % 3)} for i in range(1, 7)
        ])
        m1 = self.db.with_name("m1.json")
        m2 = self.db.with_name("m2.json")
        detect_anomalies(self.db, baseline_boot="b1", boot_id="b1", columns=["temp_c"], save_model=m1)
        detect_anomalies(self.db, baseline_boot="b2", boot_id="b2", columns=["temp_c"], save_model=m2)

        diff = detector_module.diff_models(m1, m2)
        self.assertEqual(diff["added_features"], [])
        self.assertAlmostEqual(diff["metrics"][0]["delta_center"], 15.0)
        self.assertGreater(diff["metrics"][0]["z_shift"], 5.0)

        with redirect_stdout(io.StringIO()) as out:
            detector_module.main(["--diff-models", str(m1), str(m2)])
        self.assertIn("Comparaison de modèles", out.getvalue())


if __name__ == "__main__":
    unittest.main()
