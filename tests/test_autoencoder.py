from contextlib import redirect_stderr, redirect_stdout
import csv
from importlib.util import find_spec
import io
import json
import os
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from collector import autoencoder as autoencoder_module
from collector.__main__ import main
from collector.autoencoder import compare_models, load_model, recalibrate_detector, save_model, score_detector, train_detector
from collector.detector import detect_anomalies
from collector.main import SCHEMA
from collector.storage import Storage


@unittest.skipUnless(find_spec("numpy"), "extra ml absent")
class NeuralDetectorTest(unittest.TestCase):
    columns = ("temp_c", "fan_rpm", "watts")

    def test_reconstruction_rmse_handles_large_tiny_and_zero_residuals(self):
        import numpy as np

        residuals = np.array([[1e200, -1e200], [1e-200, 0.0], [0.0, 0.0]])
        scores = autoencoder_module._root_mean_square(residuals)
        np.testing.assert_allclose(scores, [1e200, 1e-200 / np.sqrt(2), 0.0], rtol=1e-14, atol=0)

    def test_scoring_skips_a_row_that_overflows_without_dropping_its_batch(self):
        model, _ = self.train()
        model.network.scale[0] = 1e-200
        with Storage(self.db, SCHEMA) as storage:
            storage.insert_samples([self.sample(900, 0.0, temp_shift=1e200), self.sample(901, 0.0)])
        summary = score_detector(self.db, model)
        self.assertEqual((summary["samples"], summary["scored_samples"], summary["numerical_errors"]), (2, 1, 1))
        self.assertTrue(all(count == 0 for count in summary["missing_by_metric"].values()))
        only_overflow = score_detector(self.db, model, until=901)
        self.assertEqual((only_overflow["scored_samples"], only_overflow["numerical_errors"]), (0, 1))
        self.assertIsNone(only_overflow["alert_rate"])
        self.assertEqual(only_overflow["score_rmse"], {"min": None, "mean": None, "max": None})

    def test_scoring_groups_consecutive_anomalies_in_acquisition_order(self):
        model, training = self.train(activation="linear")
        save_model(self.model, model, training)
        anomaly = self.sample(0, 0.0, temp_shift=100)
        with Storage(self.db, SCHEMA) as storage:
            storage.insert_samples([
                anomaly | {"ts": 900},
                {"ts": 901, "boot_id": "boot", "temp_c": 23},
                *[anomaly | {"ts": ts} for ts in range(902, 1417)],
                anomaly | {"ts": 1427},
                anomaly | {"ts": 1426},
                anomaly | {"ts": 1427, "temp_c": 200},
                anomaly | {"ts": 1428, "boot_id": "other"},
            ])
            storage.add_event(1417, "kmsg", "thermal_trip", "critical", boot_id="boot")
            storage.add_event(1417, "kmsg", "gpu_reset", "error", boot_id="other")
            storage.add_event(1418, "kmsg", "fan_warning", "warning")
        with redirect_stdout(io.StringIO()) as out:
            main([
                "autoencoder", "score", "--db", str(self.db), "--model", str(self.model),
                "--min-samples", "2", "--max-gap-ms", "1", "--event-margin-ms", "2", "--by-boot",
            ])
        report = json.loads(out.getvalue())
        self.assertEqual((report["anomalous_samples"], report["episode_samples"]), (520, 517))
        self.assertEqual((report["min_samples"], report["max_gap_ms"]), (2, 1))
        first, second = report["episodes"]
        self.assertEqual((first["boot_id"], first["ts_start"], first["ts_end"], first["sample_count"]),
                         ("boot", 902, 1416, 515))
        self.assertEqual((second["boot_id"], second["ts_start"], second["ts_end"], second["sample_count"]),
                         ("boot", 1426, 1427, 2))
        self.assertEqual(second["top_sensor"], "temp_c")
        self.assertGreater(second["peak_rmse"], first["peak_rmse"])
        self.assertEqual(report["event_margin_ms"], 2)
        self.assertEqual([event["kind"] for event in first["events"]], ["thermal_trip", "fan_warning"])
        self.assertEqual(second["events"], [])
        self.assertEqual(report["boots"], [
            {"boot_id": "boot", "samples": 520, "scored_samples": 519, "unscored_samples": 1,
             "anomalous_samples": 519, "alert_rate": 1.0},
            {"boot_id": "other", "samples": 1, "scored_samples": 1, "unscored_samples": 0,
             "anomalous_samples": 1, "alert_rate": 1.0},
        ])
        self.assertEqual(score_detector(self.db, model)["anomalous_samples"], report["anomalous_samples"])
        with self.assertRaisesRegex(ValueError, "--max-gap-ms"):
            score_detector(self.db, model, max_gap_ms=1)

    def test_scoring_exports_boot_scoped_episode_labels_for_import(self):
        model, training = self.train(activation="linear")
        save_model(self.model, model, training)
        last_ts = (1 << 63) - 1
        with Storage(self.db, SCHEMA) as storage:
            storage.insert_samples([
                *[self.sample(ts, 0.0, temp_shift=100) for ts in range(last_ts - 2, last_ts + 1)],
                self.sample(last_ts, 0.0, temp_shift=100) | {"boot_id": "other"},
            ])
        labels = self.model.with_name("labels.json")
        args = ["autoencoder", "score", "--db", str(self.db), "--model", str(self.model),
                "--export-labels", str(labels), "--label-name", "review"]
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()) as errors:
            main([*args, "--export-scores", str(labels)])
        self.assertIn("même fichier", errors.getvalue())
        self.assertFalse(labels.exists())
        with redirect_stdout(io.StringIO()) as out:
            main(args)
        self.assertEqual(json.loads(out.getvalue())["episode_samples"], 3)
        candidate, = json.loads(labels.read_text())
        self.assertEqual((candidate["boot_id"], candidate["ts_start"], candidate["ts_end"], candidate["label"]),
                         ("boot", last_ts - 2, None, "review"))
        with redirect_stdout(io.StringIO()):
            main(["label", "--db", str(self.db), "import", str(labels)])
        summary = score_detector(self.db, model, eval_label="review")
        self.assertEqual((summary["evaluation"]["tp"], summary["evaluation"]["fp"]), (3, 1))

    def test_scoring_evaluates_episodes_only_where_annotations_cover_target_samples(self):
        model, _ = self.train(activation="linear")
        with Storage(self.db, SCHEMA) as storage:
            storage.insert_samples([
                *[self.sample(ts, 0.0, temp_shift=100) for ts in (900, 901, 910, 911, 920, 921)],
                self.sample(930, 0.0),
                self.sample(941, 0.0, temp_shift=100) | {"boot_id": "other"},
            ])
            for ts, end, label, boot in [
                (900, 901, "fault", "boot"),
                (910, 911, "verified", "boot"),
                (920, 922, "fault", "boot"),
                (920, 922, "verified", "boot"),
                (930, 931, "fault", "boot"),
                (940, 942, "fault", "boot"),
                (941, 942, "verified", "other"),
            ]:
                storage.end_label(end, storage.start_label(ts, label, boot_id=boot))
        report = score_detector(
            self.db, model, min_samples=2, max_gap_ms=1, eval_label="fault", negative_label="verified",
            by_boot=True,
        )
        evaluation = report["evaluation"]
        self.assertEqual((evaluation["gt_windows"], evaluation["matched_gt_windows"]), (2, 1))
        self.assertEqual((evaluation["detected_episodes"], evaluation["evaluated_episodes"]), (3, 2))
        self.assertEqual(evaluation["episode_f1"], 0.5)
        self.assertEqual(evaluation["conflicting_samples"], 2)
        self.assertEqual((evaluation["tp"], evaluation["fp"], evaluation["fn"]), (1, 2, 1))
        gated = evaluation["episode_gated_samples"]
        self.assertEqual((gated["tp"], gated["fp"], gated["fn"]), (1, 1, 1))
        first_boot, second_boot = [boot["evaluation"] for boot in report["boots"]]
        self.assertEqual((first_boot["tp"], first_boot["fp"], first_boot["fn"]), (1, 1, 1))
        self.assertEqual((second_boot["tp"], second_boot["fp"], second_boot["fn"]), (0, 1, 0))
        self.assertEqual(second_boot["episode_gated_samples"]["fp"], 0)
        self.assertEqual(second_boot["episode_gated_samples"]["tn"], 1)

    @staticmethod
    def sample(ts, load, *, temp_shift=0):
        return {
            "ts": ts, "boot_id": "boot", "temp_c": 50 + 10 * load + temp_shift,
            "fan_rpm": 800 + 900 * load, "watts": 80 + 20 * load,
        }

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = pathlib.Path(temp.name)
        self.db = root / "metrics.db"
        self.model = root / "autoencoder.json"
        with Storage(self.db, SCHEMA) as storage:
            storage.ensure_columns(self.columns)
            storage.insert_samples([
                *[self.sample(t, (t % 128 - 64) / 64) for t in range(1, 513)],
                *[self.sample(t, (t % 32 - 16) / 32) for t in range(600, 664)],
                {"ts": 665, "boot_id": "boot", "temp_c": 23},
                self.sample(850, 0.0, temp_shift=100),
            ])
            storage.end_label(700, storage.start_label(1, "normal", boot_id="boot"))
            storage.insert_samples([self.sample(600, 0.0, temp_shift=100) | {"boot_id": "other"}])

    def train(self, **overrides):
        params = dict(columns=self.columns, normal_label="normal", train_until=600, calibration_until=900)
        return train_detector(self.db, **(params | overrides))

    def test_training_uses_distinct_normal_windows_and_round_trips_validated_weights(self):
        import numpy as np

        model, training = self.train(sample_limit=300)
        self.assertEqual(training["training"], {"complete": 512, "incomplete": 0, "used": 300})
        self.assertEqual(training["calibration"], {"complete": 64, "incomplete": 1, "used": 64})
        self.assertEqual((training["calibration_alerts"], training["calibration_alert_rate"]), (0, 0.0))
        self.assertEqual(training["missing_by_metric"]["calibration"], {"temp_c": 0, "fan_rpm": 1, "watts": 1})
        self.assertEqual(training["hidden_size"], 1)
        self.assertLessEqual(training["median_rmse"]["calibration"], model.threshold)
        _, repeated = self.train(sample_limit=300)
        self.assertEqual(repeated["sample_sha256"], training["sample_sha256"])
        self.assertGreater(model.threshold, 0)
        save_model(self.model, model, training)
        with self.assertRaises(FileExistsError):
            save_model(self.model, model, training)
        loaded = load_model(self.model)
        self.assertEqual(loaded.columns, self.columns)
        self.assertEqual(loaded.threshold, model.threshold)
        self.assertEqual(loaded.calibration_until, 900)
        np.testing.assert_array_equal(loaded.network.encoder, model.network.encoder)

        data = json.loads(self.model.read_text())
        self.model.write_text(json.dumps({name: value for name, value in data.items() if name != "activation"}))
        self.assertEqual(load_model(self.model).network.activation, "tanh")
        self.model.write_text(json.dumps({**data, "calibration_until": 1 << 63}))
        with self.assertRaisesRegex(ValueError, "calibration_until"):
            load_model(self.model)
        self.model.write_text(json.dumps({**data, "training": {"invalid": float("inf")}}))
        with self.assertRaisesRegex(ValueError, "constante JSON invalide"):
            load_model(self.model)
        self.model.write_text(json.dumps({**data, "training": {"metric": "oversized"}}).replace('"oversized"', "1e309"))
        with self.assertRaisesRegex(ValueError, "nombre JSON hors"):
            load_model(self.model)
        data["parameters"]["scale"][0] = 0
        self.model.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "paramètres invalides"):
            load_model(self.model)

    def test_requires_an_ordered_nonempty_calibration_window(self):
        with self.assertRaises(ValueError):
            self.train(calibration_until=600)
        with self.assertRaisesRegex(ValueError, "calibration complètes"):
            self.train(train_until=800)

    def test_training_error_identifies_constant_metrics(self):
        with Storage(self.db, SCHEMA) as storage:
            storage.conn.execute("UPDATE samples SET watts=80 WHERE ts < 600")
        with self.assertRaisesRegex(ValueError, r"métriques constantes.*watts"):
            self.train()

    def test_training_report_keeps_large_calibration_median_finite(self):
        boot = "extreme"
        with Storage(self.db, SCHEMA) as storage:
            storage.insert_samples([
                {"ts": ts, "boot_id": boot, "temp_c": x, "fan_rpm": y}
                for ts, x, y in [(1, -1.0, -1.0), (2, 1.0, 1.0), (3, 1.6e308, -1.6e308), (4, 1.6e308, -1.6e308)]
            ])
            storage.end_label(5, storage.start_label(1, "normal", boot_id=boot))
        model, training = self.train(
            activation="linear", columns=("temp_c", "fan_rpm"), boot_id=boot, train_until=3, calibration_until=5,
        )
        self.assertGreater(model.threshold, 1e308)
        self.assertEqual(training["median_rmse"]["calibration"], model.threshold)
        save_model(self.model, model, training)

    def test_cli_recalibrates_a_saved_model_with_new_normal_measurements(self):
        model, training = self.train(decoder_width=4, boot_id="boot")
        save_model(self.model, model, training)
        recalibrated_path = self.model.with_name("recalibrated.json")
        with Storage(self.db, SCHEMA) as storage:
            storage.insert_samples([
                self.sample(ts, 0.0, temp_shift=shift) | {"boot_id": "other"}
                for ts, shift in [(900, 2), (901, 3), (902, 100), (910, 100)]
            ])
            storage.end_label(910, storage.start_label(900, "new-normal", boot_id="other"))
            storage.end_label(903, storage.start_label(902, "fault", boot_id="other"))
        with redirect_stdout(io.StringIO()) as out:
            main([
                "autoencoder", "calibrate", "--db", str(self.db), "--model", str(self.model),
                "--boot", "other", "--calibration-until", "910", "--normal-label", "new-normal",
                "--exclude-label", "fault", "--quantile", "0.5", "--output", str(recalibrated_path),
            ])
        summary = json.loads(out.getvalue())
        self.assertEqual((summary["calibration_since"], summary["calibration_until"]), (900, 910))
        self.assertEqual((summary["boot_id"], summary["calibration_scope"]["boot_id"]), ("boot", "other"))
        self.assertEqual(summary["calibration"]["used"], 2)
        self.assertEqual(summary["calibration_alert_rate"], 0.5)
        self.assertGreater(summary["threshold"], model.threshold)
        self.assertEqual(summary["sample_sha256"]["training"], training["sample_sha256"]["training"])
        self.assertNotEqual(summary["sample_sha256"]["calibration"], training["sample_sha256"]["calibration"])
        old_model = json.loads(self.model.read_text())
        new_model = json.loads(recalibrated_path.read_text())
        self.assertEqual(old_model["parameters"], new_model["parameters"])
        self.assertEqual(old_model["threshold"], model.threshold)
        result = score_detector(self.db, load_model(recalibrated_path), boot_id="other")
        self.assertEqual((result["target"]["since"], result["samples"], result["anomalous_samples"]), (910, 1, 1))
        with self.assertRaisesRegex(ValueError, "fin de l'entraînement"):
            recalibrate_detector(self.db, self.model, calibration_since=599, calibration_until=910)
        with self.assertRaisesRegex(ValueError, "calibration complète"):
            recalibrate_detector(self.db, self.model, calibration_until=910, boot_id="boot")
        highest, highest_summary = recalibrate_detector(
            self.db, self.model, calibration_until=910, boot_id="other", normal_label="new-normal",
            exclude_labels=["fault"], quantile=1.0,
        )
        self.assertGreater(highest.threshold, summary["threshold"])
        self.assertEqual(highest_summary["calibration_alerts"], 0)

        repeat = [
            "autoencoder", "calibrate", "--db", str(self.db), "--model", str(recalibrated_path),
            "--boot", "other", "--calibration-since", "900", "--calibration-until", "910",
        ]
        for expected_exclusions, options, count in [
            (["fault"], [], 2),
            ([], ["--clear-excluded-labels"], 3),
        ]:
            with self.subTest(options=options), redirect_stdout(io.StringIO()) as out:
                target = self.model.with_name(f"repeat-{count}.json")
                main([*repeat, *options, "--output", str(target)])
                repeated = json.loads(out.getvalue())
                self.assertEqual(repeated["quantile"], 0.5)
                self.assertEqual(repeated["calibration_scope"]["label"], "new-normal")
                self.assertEqual(repeated["calibration_scope"]["excluded_labels"], expected_exclusions)
                self.assertEqual(repeated["calibration"]["used"], count)

    def test_excludes_fault_annotations_from_both_normal_windows(self):
        with Storage(self.db, SCHEMA) as storage:
            for ts, boot in [(100, "boot"), (101, "other"), (600, "boot")]:
                storage.end_label(ts + 1, storage.start_label(ts, "fault", boot_id=boot))
        _, metadata = self.train(activation="linear", exclude_labels=[" fault ", "fault"])
        self.assertEqual(metadata["excluded_labels"], ["fault"])
        self.assertEqual((metadata["training"]["used"], metadata["calibration"]["used"]), (511, 63))

    def test_round_trips_the_nonlinear_decoder_weights(self):
        import numpy as np

        model, training = self.train(decoder_width=5)
        save_model(self.model, model, training)
        self.assertEqual(json.loads(self.model.read_text())["version"], 3)
        loaded = load_model(self.model)
        self.assertEqual(loaded.network.decoder_width, 5)
        values = [[50, 800, 80], [52, 980, 84]]
        np.testing.assert_array_equal(model.network.residuals(values), loaded.network.residuals(values))

    def test_cli_inspects_the_nonlinear_decoder_width(self):
        with redirect_stdout(io.StringIO()) as out:
            main([
                "autoencoder", "train", "--db", str(self.db), "--columns", *self.columns,
                "--train-until", "600", "--calibration-until", "900", "--output", str(self.model),
                "--decoder-width", "5",
            ])
        self.assertEqual(json.loads(out.getvalue())["decoder_width"], 5)

    def test_explicit_dash_filename_is_distinct_from_stdout(self):
        previous = pathlib.Path.cwd()
        try:
            os.chdir(self.db.parent)
            with redirect_stdout(io.StringIO()) as out:
                main([
                    "autoencoder", "train", "--db", str(self.db), "--columns", *self.columns,
                    "--train-until", "600", "--calibration-until", "900", "--output", "./-",
                ])
            self.assertEqual(json.loads(out.getvalue())["model"], "./-")
            model = load_model(pathlib.Path("-"))
            self.assertEqual(model.columns, self.columns)
            with self.assertRaises(FileExistsError):
                save_model(pathlib.Path("-"), model, {})
        finally:
            os.chdir(previous)

    def test_compare_uses_one_snapshot_and_starts_after_both_calibrations(self):
        linear, linear_metadata = self.train(activation="linear")
        neural, neural_metadata = self.train(calibration_until=910, decoder_width=5)
        pca_path = self.model.with_name("pca.json")
        save_model(pca_path, linear, linear_metadata)
        save_model(self.model, neural, neural_metadata)
        with Storage(self.db, SCHEMA) as active:
            active.insert_samples([
                self.sample(900, 0.125, temp_shift=15), self.sample(915, 0.125, temp_shift=15), self.sample(920, 0.0),
            ])
            active.end_label(916, active.start_label(915, "cooling_failure"))
            mutated = False

            def write_after_scoring(db, detector, **options):
                nonlocal mutated
                result = score_detector(db, detector, **options)
                if not mutated:
                    active.insert_samples([self.sample(925, 0.0)])
                    mutated = True
                return result

            with patch.object(autoencoder_module, "score_detector", write_after_scoring), redirect_stdout(io.StringIO()) as out:
                main([
                    "autoencoder", "compare", "--db", str(self.db), "--models", str(pca_path), str(self.model),
                    "--eval-label", "cooling_failure", "--min-samples", "1", "--max-gap-ms", "5", "--by-boot",
                ])
        self.assertTrue(mutated)
        result = json.loads(out.getvalue())
        self.assertEqual(result["target"]["since"], 910)
        self.assertEqual([run["samples"] for run in result["runs"]], [2, 2])
        self.assertTrue(result["same_columns"])
        self.assertTrue(result["same_scored_rows"])
        self.assertEqual(result["matching_samples"], {"training": True, "calibration": True})
        self.assertEqual(result["matching_sample_keys"], {"training": True, "calibration": True})
        self.assertEqual([run["calibration_until"] for run in result["runs"]], [900, 910])
        self.assertEqual([run["evaluation"]["episode_f1"] for run in result["runs"]], [1.0, 1.0])
        self.assertEqual([run["boots"][0]["samples"] for run in result["runs"]], [2, 2])
        with redirect_stdout(io.StringIO()) as out:
            main(["autoencoder", "inspect", "--model", str(self.model)])
        self.assertEqual(json.loads(out.getvalue())["decoder_width"], 5)

    def test_comparison_detects_different_scored_rows_even_when_counts_match(self):
        first, first_training = self.train(activation="linear", columns=("temp_c", "fan_rpm"))
        second, second_training = self.train(activation="linear", columns=("temp_c", "watts"))
        alternative = self.model.with_name("alternative.json")
        save_model(self.model, first, first_training)
        save_model(alternative, second, second_training)
        with Storage(self.db, SCHEMA) as storage:
            storage.insert_samples([
                self.sample(900, 0.0) | {"watts": None},
                self.sample(901, 0.0) | {"fan_rpm": None},
            ])
        comparison = compare_models(self.db, [self.model, alternative], eval_label="fault")
        self.assertEqual([run["scored_samples"] for run in comparison["runs"]], [1, 1])
        self.assertFalse(comparison["same_scored_rows"])

    def test_comparison_distinguishes_identical_values_from_different_boots(self):
        boot_ids = ("runs-a", "runs-b")
        with Storage(self.db, SCHEMA) as storage:
            for boot in boot_ids:
                storage.insert_samples([self.sample(ts, ts / 4) | {"boot_id": boot} for ts in range(1, 5)])
                storage.end_label(5, storage.start_label(1, "normal", boot_id=boot))
        paths = []
        for boot in boot_ids:
            path = self.model.with_name(f"{boot}.json")
            model, metadata = self.train(activation="linear", boot_id=boot, train_until=3, calibration_until=5)
            save_model(path, model, metadata)
            paths.append(path)
        report = compare_models(self.db, paths, eval_label="fault", boot_id=boot_ids[0])
        self.assertEqual(report["matching_samples"], {"training": True, "calibration": True})
        self.assertEqual(report["matching_sample_keys"], {"training": False, "calibration": False})

    def test_comparison_scores_statistical_and_neural_models_on_one_snapshot(self):
        baseline_path = self.model.with_name("baseline.json")
        detect_anomalies(
            self.db, baseline_label="normal", baseline_until=905, columns=self.columns,
            since=900, save_model=baseline_path,
        )
        self.assertEqual(json.loads(baseline_path.read_text())["baseline"]["last_sample_ts"], 665)
        neural, training = self.train(activation="linear")
        save_model(self.model, neural, training)
        with Storage(self.db, SCHEMA) as active:
            active.insert_samples([
                self.sample(900, 0), self.sample(905, 0),
                self.sample(906, 0, temp_shift=100), self.sample(907, 0, temp_shift=100),
                {"ts": 908, "boot_id": "boot", "temp_c": 50},
            ])
            active.end_label(908, active.start_label(906, "fault", boot_id="boot"))

            def insert_after_statistical_score(db, **scope):
                result = detect_anomalies(db, **scope)
                active.insert_samples([self.sample(909, 0)])
                return result

            with patch.object(autoencoder_module, "detect_anomalies", insert_after_statistical_score), \
                 redirect_stdout(io.StringIO()) as out:
                main([
                    "autoencoder", "compare", "--db", str(self.db), "--models", str(self.model),
                    "--statistical-model", str(baseline_path), "--statistical-threshold", "3",
                    "--statistical-score-mode", "rms", "--eval-label", "fault", "--min-samples", "2", "--by-boot",
                ])
        report = json.loads(out.getvalue())
        self.assertEqual(report["target"]["since"], 905)
        self.assertTrue(report["same_columns"])
        self.assertFalse(report["same_scored_rows"])
        first, second = report["runs"]
        self.assertEqual((first["kind"], second["kind"]), ("autoencoder", "statistical"))
        self.assertEqual((second["score_mode"], second["threshold"]), ("rms", 3.0))
        self.assertEqual([run["samples"] for run in report["runs"]], [4, 4])
        self.assertEqual([run["scored_samples"] for run in report["runs"]], [3, 4])
        for run in report["runs"]:
            self.assertEqual(run["evaluation"]["episode_f1"], 1.0)
            self.assertEqual(run["evaluation"]["episode_gated_samples"]["f1"], 1.0)
            self.assertEqual(run["boots"][0]["evaluation"]["episode_gated_samples"]["f1"], 1.0)
        explicit = compare_models(
            self.db, [self.model], statistical_model=baseline_path, eval_label="fault", since=900, until=905,
        )
        self.assertEqual(explicit["target"]["since"], 900)
        self.assertEqual([run["samples"] for run in explicit["runs"]], [1, 1])

    def test_cli_trains_and_persists_the_linear_reference(self):
        with Storage(self.db, SCHEMA) as storage:
            storage.insert_samples([self.sample(900, 0.125, temp_shift=15)])
            storage.end_label(901, storage.start_label(900, "cooling_failure"))
        with redirect_stdout(io.StringIO()) as out:
            main([
                "autoencoder", "train", "--db", str(self.db), "--columns", *self.columns,
                "--train-until", "600", "--calibration-until", "900", "--output", str(self.model),
                "--activation", "linear",
            ])
        trained = json.loads(out.getvalue())
        self.assertEqual(trained["activation"], "linear")
        self.assertIsNone(trained["epochs"])
        self.assertEqual(json.loads(self.model.read_text())["version"], 2)
        saved = load_model(self.model)
        scored = score_detector(self.db, saved, eval_label="cooling_failure")
        self.assertEqual((scored["activation"], scored["evaluation"]["tp"]), ("linear", 1))

    def test_evaluation_can_restrict_negatives_to_confirmed_normal_observations(self):
        with Storage(self.db, SCHEMA) as storage:
            storage.insert_samples([
                self.sample(900, 0.125, temp_shift=15), self.sample(901, 0.125),
                self.sample(902, 0.125, temp_shift=15), self.sample(903, 0.125, temp_shift=15),
                {"ts": 904, "boot_id": "boot", "temp_c": 50},
            ])
            for start, end, label in [(900, 901, "fault"), (903, 904, "fault"),
                                      (901, 902, "confirmed_normal"), (903, 905, "confirmed_normal")]:
                storage.end_label(end, storage.start_label(start, label))
        model, _ = self.train(activation="linear")
        result = score_detector(self.db, model, eval_label="fault", negative_label="confirmed_normal")
        self.assertEqual(result["anomalous_samples"], 3)
        evaluation = result["evaluation"]
        self.assertEqual((evaluation["tp"], evaluation["fp"], evaluation["fn"], evaluation["tn"]), (1, 0, 0, 2))
        self.assertEqual((evaluation["unlabelled_samples"], evaluation["conflicting_samples"]), (1, 1))
        self.assertEqual(evaluation["false_positive_rate"], 0.0)
        self.assertEqual(evaluation["scored_only"]["tn"], 1)

    def test_cli_scores_held_out_data_and_reports_incomplete_positive_samples(self):
        with Storage(self.db, SCHEMA) as storage:
            storage.insert_samples([
                self.sample(900, 0.125),
                self.sample(901, 0.125, temp_shift=15),
                {"ts": 902, "boot_id": "boot", "temp_c": 69},
            ])
            storage.end_label(903, storage.start_label(901, "cooling_failure"))
        args = ["autoencoder", "train", "--db", str(self.db), "--columns", *self.columns]
        with redirect_stdout(io.StringIO()) as out:
            main([*args, "--train-until", "600", "--calibration-until", "900", "--output", str(self.model)])
        self.assertEqual(json.loads(out.getvalue())["calibration"]["used"], 64)
        with redirect_stdout(io.StringIO()) as out:
            main(["autoencoder", "inspect", "--model", str(self.model)])
        inspection = json.loads(out.getvalue())
        self.assertEqual(inspection["columns"], list(self.columns))
        self.assertEqual(inspection["training"]["calibration"]["used"], 64)

        scores = self.model.with_suffix(".csv")
        with redirect_stdout(io.StringIO()) as out:
            main([
                "autoencoder", "score", "--db", str(self.db), "--model", str(self.model),
                "--eval-label", "cooling_failure", "--export-scores", str(scores), "--include-residuals",
            ])
        summary = json.loads(out.getvalue())
        self.assertEqual(summary["target"]["since"], 900)
        self.assertEqual((summary["samples"], summary["scored_samples"], summary["unscored_samples"]), (3, 2, 1))
        self.assertEqual(summary["missing_by_metric"], {"temp_c": 0, "fan_rpm": 1, "watts": 1})
        self.assertEqual(summary["anomalous_samples"], 1)
        self.assertEqual(summary["evaluation"]["unscored_positives"], 1)
        self.assertEqual(summary["evaluation"]["f1"], 2 / 3)
        self.assertEqual(summary["evaluation"]["scored_only"]["f1"], 1.0)
        with scores.open(newline="") as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual([r["ts"] for r in records], ["900", "901", "902"])
        rmse = [float(record["reconstruction_rmse"]) for record in records[:2]]
        self.assertEqual(summary["alert_rate"], 0.5)
        self.assertEqual((summary["score_rmse"]["min"], summary["score_rmse"]["max"]), (min(rmse), max(rmse)))
        self.assertAlmostEqual(summary["score_rmse"]["mean"], sum(rmse) / len(rmse))
        self.assertEqual(records[1]["top_sensor"], "temp_c")
        residuals = [float(records[1][f"residual_{column}"]) for column in self.columns]
        self.assertGreater(residuals[0], 0)
        self.assertAlmostEqual(float(records[1]["reconstruction_rmse"]), (sum(r * r for r in residuals) / 3) ** 0.5)
        self.assertEqual(records[2]["reconstruction_rmse"], "")
        self.assertEqual(records[2]["residual_temp_c"], "")
