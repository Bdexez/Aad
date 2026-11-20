from importlib.util import find_spec
import math
import sys
import unittest
from unittest.mock import patch

from collector.neural import fit_autoencoder


class OptionalDependencyTest(unittest.TestCase):
    def test_training_explains_how_to_install_numpy_when_missing(self):
        with patch.dict(sys.modules, {"numpy": None}), self.assertRaisesRegex(ValueError, r"\[ml\]"):
            fit_autoencoder([[1.0, 2.0], [3.0, 4.0]], hidden_size=1)


@unittest.skipUnless(find_spec("numpy"), "extra ml absent")
class AutoencoderTest(unittest.TestCase):
    def test_nonlinear_decoder_reconstructs_a_curved_normal_relationship(self):
        import numpy as np

        def sensors(load):
            return np.column_stack((52 + 12 * load, 120 + 40 * load**2, 1300 + 500 * load + 90 * load**3))

        train = sensors(np.linspace(-1, 1, 768))
        clean = sensors(np.linspace(-0.88, 0.88, 111))
        faulty = clean.copy()
        faulty[:, 1] += 10
        linear = fit_autoencoder(train, hidden_size=1, activation="linear")
        model = fit_autoencoder(train, hidden_size=1, decoder_width=8, seed=3)

        def score(fitted, rows):
            return np.sqrt((fitted.residuals(rows) ** 2).mean(axis=1))

        self.assertLess(float(np.median(score(model, clean))), float(np.median(score(linear, clean))) * 0.25)
        self.assertGreater(float(score(model, faulty).min()), float(score(model, clean).max()))

    def test_linear_bottleneck_recovers_a_single_standardized_sensor_direction(self):
        import numpy as np

        training = [[50 + 10 * x, 1400 + 500 * x, 80 + 20 * x] for x in np.linspace(-1, 1, 100)]
        model = fit_autoencoder(training, hidden_size=1, activation="linear")
        expected = [[51, 1450, 82]]
        inconsistent = [[56, 1450, 82]]
        self.assertEqual(model.activation, "linear")
        np.testing.assert_allclose(model.residuals(expected), 0.0, atol=1e-12)
        self.assertGreater(float(np.abs(model.residuals(inconsistent)).max()), 0.3)

    def test_training_standardizes_finite_metrics_at_extreme_scales(self):
        import numpy as np

        largest = np.finfo(float).max
        training = [[-largest, 2e-200], [largest, -1e-200], [largest, -1e-200]]
        model = fit_autoencoder(training, hidden_size=1, activation="linear")
        self.assertTrue(np.isfinite(model.center).all())
        self.assertTrue(np.isfinite(model.scale).all())
        self.assertTrue((model.scale > 0).all())
        np.testing.assert_allclose(model.residuals(training), 0.0, atol=1e-12)

    def test_learns_sensor_relationship_and_separates_unseen_anomalies(self):
        import numpy as np

        train = [[50 + 10 * x, 800 + 900 * x, 80 + 20 * x] for x in np.linspace(-1, 1, 512)]
        model = fit_autoencoder(train, hidden_size=1, seed=7)
        clean = [[50 + 10 * x, 800 + 900 * x, 80 + 20 * x] for x in (-0.75, -0.5, -0.25, 0)]
        anomalies = [[temp + 8, rpm, power] for temp, rpm, power in clean]
        clean_mse = (model.residuals(clean) ** 2).mean(axis=1)
        anomaly_mse = (model.residuals(anomalies) ** 2).mean(axis=1)

        self.assertTrue(all(40 <= row[0] <= 60 for row in anomalies))
        self.assertLess(float(clean_mse.max()), 0.08)
        self.assertGreater(float(anomaly_mse.min()), float(clean_mse.max()))
        repeated = fit_autoencoder(train, hidden_size=1, seed=7)
        np.testing.assert_array_equal(model.residuals(clean), repeated.residuals(clean))

    def test_rejects_missing_values_constant_metrics_and_non_bottleneck(self):
        with self.assertRaisesRegex(ValueError, "mesures complètes"):
            fit_autoencoder([[0., 1.], [1., math.nan]], hidden_size=1)
        with self.assertRaisesRegex(ValueError, "métriques constantes"):
            fit_autoencoder([[0., 1.], [1., 1.]], hidden_size=1)
        with self.assertRaisesRegex(ValueError, "métriques constantes"):
            fit_autoencoder([[float(i), 0.1] for i in range(300)], hidden_size=1)
        with self.assertRaisesRegex(ValueError, "--hidden-size"):
            fit_autoencoder([[0., 1.], [1., 2.]], hidden_size=2)
