import numpy as np
from scipy.stats import pearsonr

from keras.src import ops
from keras.src import testing
from keras.src.backend.common import set_keras_mask
from keras.src.metrics import ConcordanceCorrelation
from keras.src.metrics import PearsonCorrelation
from keras.src.metrics import correlation_metrics


class CorrelationsTest(testing.TestCase):
    def _get_data(self):
        # Sample data for testing
        y_true = np.array(
            [[0, 1, 0.5], [1, 1, 0.2], [1, 1, 0.1], [0.1, 0.7, 0.0]],
            dtype="float32",
        )
        y_pred = np.array(
            [[0.1, 0.9, 0.5], [1, 0.9, 0.2], [0.2, 0.8, 0], [0.3, 0.3, 0.9]],
            dtype="float32",
        )

        ccc_expected = np.array(
            [0.97560976, 0.98765432, 0.46511628, -0.46376812]
        )
        # pcc_expected = np.array([1, 0.99339927, 0.69337525, -0.60999428])
        pcc_expected = np.array(
            [pearsonr(yt, yp).statistic for yt, yp in zip(y_true, y_pred)]
        )
        return y_true, y_pred, ccc_expected, pcc_expected

    def test_pearson_function(self):
        """Test the functional API for Pearson Correlation Coefficient."""
        y_true, y_pred, _, pcc_expected = self._get_data()
        result = correlation_metrics.pearson_correlation(
            y_true, y_pred, axis=-1
        )
        self.assertAllClose(result, pcc_expected)

    def test_concordance_function(self):
        """Test the functional API for Concordance Correlation Coefficient."""
        y_true, y_pred, ccc_expected, _ = self._get_data()
        result = correlation_metrics.concordance_correlation(
            y_true, y_pred, axis=-1
        )
        self.assertAllClose(result, ccc_expected)

    def test_pearson_class(self):
        """Test the PearsonCorrelation metric class."""
        y_true, y_pred, _, pcc_expected = self._get_data()
        m = PearsonCorrelation(axis=-1, dtype="float32")
        m.update_state(y_true[:2], y_pred[:2])
        self.assertAllClose(m.result(), np.mean(pcc_expected[:2]))
        m.update_state(y_true[2:], y_pred[2:])
        self.assertAllClose(m.result(), np.mean(pcc_expected))

    def test_concordance_class(self):
        """Test the ConcordanceCorrelation metric class."""
        y_true, y_pred, ccc_expected, _ = self._get_data()
        m = ConcordanceCorrelation(axis=-1, dtype="float32")
        m.update_state(y_true[:2], y_pred[:2])
        self.assertAllClose(m.result(), np.mean(ccc_expected[:2]))
        m.update_state(y_true[2:], y_pred[2:])
        self.assertAllClose(m.result(), np.mean(ccc_expected))

    def test_pearson_config(self):
        """Test the get_config method for PearsonCorrelation."""
        m = PearsonCorrelation(axis=-1, dtype="float16")
        config = m.get_config()
        self.assertEqual(config["axis"], -1)
        self.assertEqual(config["dtype"], "float16")
        self.assertEqual(config["name"], "pearson_correlation")

    def test_concordance_config(self):
        """Test the get_config method for ConcordanceCorrelation."""
        m = ConcordanceCorrelation(axis=-1, dtype="float32")
        config = m.get_config()
        self.assertEqual(config["axis"], -1)
        self.assertEqual(config["dtype"], "float32")
        self.assertEqual(config["name"], "concordance_correlation")

    def test_pearson_zero_variance_row(self):
        """A constant row gives 0 instead of NaN, on either side."""
        y_a = np.array([[0.1, 0.5, 0.9], [2.0, 2.0, 2.0]], dtype="float32")
        y_b = np.array([[0.2, 0.4, 1.0], [1.0, 2.0, 3.0]], dtype="float32")
        expected = [pearsonr(y_a[0], y_b[0]).statistic, 0.0]
        # Constant row in `y_true`.
        result = correlation_metrics.pearson_correlation(y_a, y_b)
        self.assertAllClose(result, expected)
        # Constant row in `y_pred`.
        result = correlation_metrics.pearson_correlation(y_b, y_a)
        self.assertAllClose(result, expected)

    def test_pearson_epoch_sequence_matches_scipy_with_degenerate_as_zero(
        self,
    ):
        """clean -> degenerate -> clean: every running result is finite and
        equals the mean of per-row scipy `pearsonr` values, counting the
        zero-variance row as 0.0."""
        y_true_clean = np.array(
            [[0.1, 0.5, 0.9], [0.3, 0.1, 0.7]], dtype="float32"
        )
        y_pred_clean = np.array(
            [[0.2, 0.4, 1.0], [0.5, 0.2, 0.6]], dtype="float32"
        )
        y_true_deg = np.array([[0.1, 0.5, 0.9], [2.0, 2.0, 2.0]], "float32")
        y_pred_deg = np.array([[0.2, 0.4, 1.0], [1.0, 2.0, 3.0]], "float32")

        clean = [
            pearsonr(t, p).statistic for t, p in zip(y_true_clean, y_pred_clean)
        ]
        deg = [pearsonr(y_true_deg[0], y_pred_deg[0]).statistic, 0.0]

        m = PearsonCorrelation(axis=-1, dtype="float32")
        m.update_state(y_true_clean, y_pred_clean)
        self.assertAllClose(m.result(), np.mean(clean))
        m.update_state(y_true_deg, y_pred_deg)
        self.assertAllClose(m.result(), np.mean(clean + deg))
        m.update_state(y_true_clean, y_pred_clean)
        self.assertAllClose(m.result(), np.mean(clean + deg + clean))

    def test_pearson_degenerate_row_with_weights_and_keras_mask(self):
        y_true = np.array([[0.1, 0.5, 0.9], [2.0, 2.0, 2.0]], "float32")
        y_pred = np.array([[0.2, 0.4, 1.0], [1.0, 2.0, 3.0]], "float32")
        real_row = pearsonr(y_true[0], y_pred[0]).statistic

        # sample_weight zeroes out the degenerate row.
        m = PearsonCorrelation(axis=-1, dtype="float32")
        m.update_state(y_true, y_pred, sample_weight=np.array([1.0, 0.0]))
        self.assertAllClose(m.result(), real_row)

        # Keras mask hides the degenerate row.
        m = PearsonCorrelation(axis=-1, dtype="float32")
        masked_pred = ops.convert_to_tensor(y_pred)
        set_keras_mask(masked_pred, ops.convert_to_tensor([True, False]))
        m.update_state(ops.convert_to_tensor(y_true), masked_pred)
        self.assertAllClose(m.result(), real_row)

        # Keras mask hides the real row, so only the degenerate row (0.0)
        # is counted.
        m = PearsonCorrelation(axis=-1, dtype="float32")
        masked_pred = ops.convert_to_tensor(y_pred)
        set_keras_mask(masked_pred, ops.convert_to_tensor([False, True]))
        m.update_state(ops.convert_to_tensor(y_true), masked_pred)
        self.assertAllClose(m.result(), 0.0)
