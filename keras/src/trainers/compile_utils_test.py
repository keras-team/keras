from collections import namedtuple

import numpy as np
from absl.testing import parameterized

from keras.src import metrics as losses_module
from keras.src import metrics as metrics_module
from keras.src import ops
from keras.src import testing
from keras.src import tree
from keras.src.backend.common import KerasTensor
from keras.src.losses import loss
from keras.src.trainers.compile_utils import CompileLoss
from keras.src.trainers.compile_utils import CompileMetrics


class TestCompileMetrics(testing.TestCase):
    def test_single_output_case(self):
        compile_metrics = CompileMetrics(
            metrics=[metrics_module.MeanSquaredError()],
            weighted_metrics=[metrics_module.MeanSquaredError()],
        )
        # Test symbolic build
        y_true = KerasTensor((3, 4))
        y_pred = KerasTensor((3, 4))
        compile_metrics.build(y_true, y_pred)
        # Test eager build
        y_true = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        y_pred = np.array([[0.4, 0.1], [0.2, 0.6], [0.6, 0.1]])
        sample_weight = np.array([1, 0.0, 1])
        compile_metrics.build(y_true, y_pred)

        # Test update / result / reset flow
        compile_metrics.update_state(
            y_true, y_pred, sample_weight=sample_weight
        )
        y_pred = np.array([[0.3, 0.2], [0.1, 0.4], [0.2, 0.3]])
        compile_metrics.update_state(
            y_true, y_pred, sample_weight=sample_weight
        )
        result = compile_metrics.result()
        self.assertIsInstance(result, dict)
        self.assertEqual(len(result), 2)
        self.assertAllClose(result["mean_squared_error"], 0.055833336)
        self.assertAllClose(result["weighted_mean_squared_error"], 0.0725)

        compile_metrics.reset_state()
        result = compile_metrics.result()
        self.assertIsInstance(result, dict)
        self.assertEqual(len(result), 2)
        self.assertAllClose(result["mean_squared_error"], 0.0)
        self.assertAllClose(result["weighted_mean_squared_error"], 0.0)

    def test_list_output_case(self):
        compile_metrics = CompileMetrics(
            metrics=[
                [
                    metrics_module.MeanSquaredError(),
                    metrics_module.MeanSquaredError(),
                ],
                [
                    metrics_module.MeanSquaredError(),
                    metrics_module.MeanSquaredError(),
                ],
            ],
            weighted_metrics=[
                [
                    metrics_module.MeanSquaredError(),
                    metrics_module.MeanSquaredError(),
                ],
                [
                    metrics_module.MeanSquaredError(),
                    metrics_module.MeanSquaredError(),
                ],
            ],
        )
        # Test symbolic build
        y_true = [KerasTensor((3, 2)), KerasTensor((3, 3))]
        y_pred = [KerasTensor((3, 2)), KerasTensor((3, 3))]
        compile_metrics.build(y_true, y_pred)
        self.assertEqual(len(compile_metrics.metrics), 8)

        # Test eager build
        y_true = [
            np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
            np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]),
        ]
        y_pred = [
            np.array([[0.4, 0.1], [0.2, 0.6], [0.6, 0.1]]),
            np.array([[0.4, 0.1, 0.3], [0.2, 0.6, 0.4], [0.6, 0.1, 0.8]]),
        ]
        sample_weight = np.array([1, 0.0, 1])
        compile_metrics.build(y_true, y_pred)
        self.assertEqual(len(compile_metrics.metrics), 8)

        # Test update / result / reset flow
        compile_metrics.update_state(
            y_true, y_pred, sample_weight=sample_weight
        )
        y_pred = [
            np.array([[0.3, 0.2], [0.1, 0.4], [0.2, 0.3]]),
            np.array([[0.3, 0.2, 0.1], [0.5, 0.4, 0.6], [0.1, 0.8, 0.7]]),
        ]
        compile_metrics.update_state(
            y_true, y_pred, sample_weight=sample_weight
        )
        result = compile_metrics.result()
        self.assertIsInstance(result, dict)
        self.assertEqual(len(result), 8)
        self.assertAllClose(result["mean_squared_error"], 0.055833336)
        self.assertAllClose(result["weighted_mean_squared_error"], 0.0725)

        compile_metrics.reset_state()
        result = compile_metrics.result()
        self.assertIsInstance(result, dict)
        self.assertEqual(len(result), 8)
        self.assertAllClose(result["mean_squared_error"], 0.0)
        self.assertAllClose(result["weighted_mean_squared_error"], 0.0)

    def test_dict_output_case(self):
        compile_metrics = CompileMetrics(
            metrics={
                "output_1": [
                    metrics_module.MeanSquaredError(),
                    metrics_module.MeanSquaredError(name="mse"),
                ],
                "output_2": [
                    metrics_module.MeanSquaredError(),
                    metrics_module.MeanSquaredError(name="mse"),
                ],
            },
            weighted_metrics={
                "output_1": [
                    metrics_module.MeanSquaredError(),
                    metrics_module.MeanSquaredError(name="mse"),
                ],
                "output_2": [
                    metrics_module.MeanSquaredError(),
                    metrics_module.MeanSquaredError(name="mse"),
                ],
            },
        )
        # Test symbolic build
        y_true = {
            "output_1": KerasTensor((3, 2)),
            "output_2": KerasTensor((3, 3)),
        }
        y_pred = {
            "output_1": KerasTensor((3, 2)),
            "output_2": KerasTensor((3, 3)),
        }
        compile_metrics.build(y_true, y_pred)
        # Test eager build
        y_true = {
            "output_1": np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
            "output_2": np.array(
                [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
            ),
        }
        y_pred = {
            "output_1": np.array([[0.4, 0.1], [0.2, 0.6], [0.6, 0.1]]),
            "output_2": np.array(
                [[0.4, 0.1, 0.3], [0.2, 0.6, 0.4], [0.6, 0.1, 0.8]]
            ),
        }
        sample_weight = np.array([1, 0.0, 1])
        compile_metrics.build(y_true, y_pred)

        # Test update / result / reset flow
        compile_metrics.update_state(
            y_true, y_pred, sample_weight=sample_weight
        )
        y_pred = {
            "output_1": np.array([[0.3, 0.2], [0.1, 0.4], [0.2, 0.3]]),
            "output_2": np.array(
                [[0.3, 0.2, 0.1], [0.5, 0.4, 0.6], [0.1, 0.8, 0.7]]
            ),
        }
        compile_metrics.update_state(
            y_true, y_pred, sample_weight=sample_weight
        )
        result = compile_metrics.result()
        self.assertIsInstance(result, dict)
        self.assertEqual(len(result), 8)
        # Result values obtained from `tf.keras`
        # m = tf.keras.metrics.MeanSquaredError()
        # m.update_state(y_true, y_pred1, sample_weight=weight)
        # m.update_state(y_true, y_pred2, sample_weight=weight)
        # m.result().numpy()
        self.assertAllClose(result["output_1_mean_squared_error"], 0.055833336)
        self.assertAllClose(result["output_2_mean_squared_error"], 0.066666667)
        self.assertAllClose(result["output_1_mse"], 0.055833336)
        self.assertAllClose(result["output_2_mse"], 0.066666667)
        self.assertAllClose(
            result["output_1_weighted_mean_squared_error"], 0.0725
        )
        self.assertAllClose(
            result["output_2_weighted_mean_squared_error"], 0.090833336
        )
        self.assertAllClose(result["output_1_weighted_mse"], 0.0725)
        self.assertAllClose(result["output_2_weighted_mse"], 0.090833336)

        compile_metrics.reset_state()
        result = compile_metrics.result()
        self.assertIsInstance(result, dict)
        self.assertEqual(len(result), 8)
        self.assertAllClose(result["output_1_mean_squared_error"], 0.0)
        self.assertAllClose(result["output_2_mean_squared_error"], 0.0)
        self.assertAllClose(result["output_1_weighted_mean_squared_error"], 0.0)
        self.assertAllClose(result["output_2_weighted_mean_squared_error"], 0.0)

    def test_name_conversions(self):
        compile_metrics = CompileMetrics(
            metrics=["acc", "accuracy", "mse"],
            weighted_metrics=[],
        )
        y_true = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        y_pred = np.array([[0.4, 0.1], [0.2, 0.6], [0.6, 0.1]])
        compile_metrics.build(y_true, y_pred)
        compile_metrics.update_state(y_true, y_pred, sample_weight=None)
        result = compile_metrics.result()
        self.assertIsInstance(result, dict)
        self.assertEqual(len(result), 3)
        self.assertAllClose(result["acc"], 0.333333)
        self.assertAllClose(result["accuracy"], 0.333333)
        self.assertTrue("mse" in result)

    def test_custom_metric_function(self):
        def my_custom_metric(y_true, y_pred):
            return ops.mean(ops.square(y_true - y_pred), axis=-1)

        compile_metrics = CompileMetrics(
            metrics=[my_custom_metric],
            weighted_metrics=[],
        )
        y_true = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        y_pred = np.array([[0.4, 0.1], [0.2, 0.6], [0.6, 0.1]])
        compile_metrics.build(y_true, y_pred)
        compile_metrics.update_state(y_true, y_pred, sample_weight=None)
        result = compile_metrics.result()
        self.assertIsInstance(result, dict)
        self.assertEqual(list(result.keys()), ["my_custom_metric"])

    def test_list_outputs_dict_labels_uses_output_names(self):
        """Tests that when output_names match the metrics dict keys, but the
        predictions are a flat list, the output_names are used, and the labels
        work even if they are a different structure from the predictions
        (list vs. dict)."""

        # output_names represent internal op names that do not match the dict
        # keys of the output map.
        compile_metrics = CompileMetrics(
            metrics={
                "b": metrics_module.MeanSquaredError(),
                "a": metrics_module.MeanSquaredError(),
            },
            weighted_metrics=None,
            output_names=["b", "a"],
        )

        # Symbolic build with dict outputs keyed by user-facing names.
        y_true = {
            "b": KerasTensor((3, 5)),
            "a": KerasTensor((3, 2)),
        }
        y_pred = [
            KerasTensor((3, 5)),
            KerasTensor((3, 2)),
        ]

        compile_metrics.build(y_true, y_pred)

        # Make the two outputs produce different MSEs to verify mapping.
        y_true = {
            "b": np.zeros((3, 5), dtype="float32"),
            "a": np.zeros((3, 2), dtype="float32"),
        }
        y_pred = [
            # MSE(a) = 0.0
            np.zeros((3, 5), dtype="float32"),
            # MSE(b) = 1.0
            np.ones((3, 2), dtype="float32"),
        ]
        compile_metrics.update_state(y_true, y_pred)

        result = compile_metrics.result()
        self.assertIsInstance(result, dict)
        self.assertEqual(
            list(result.keys()),
            ["b_mean_squared_error", "a_mean_squared_error"],
        )
        self.assertAllClose(result["b_mean_squared_error"], 0.0)
        self.assertAllClose(result["a_mean_squared_error"], 1.0)

    def test_dict_outputs_output_names_ordering(self):
        """Tests that when the metrics are not declared in the same order as
        the output names, they are remapped correctly."""

        # Put metrics in the wrong order to check the reordering happened.
        compile_metrics = CompileMetrics(
            metrics={
                "a": metrics_module.MeanAbsolutePercentageError(),
                "b": metrics_module.MeanSquaredError(),
            },
            weighted_metrics=None,
            output_names=["b", "a"],
        )

        # Symbolic build with dict outputs keyed by user-facing names.
        y_true = {
            "a": KerasTensor((3, 2)),
            "b": KerasTensor((3, 2)),
        }
        y_pred = {
            "a": KerasTensor((3, 2)),
            "b": KerasTensor((3, 2)),
        }

        compile_metrics.build(y_true, y_pred)

        # Make the two outputs produce different metric values to verify the
        # order of metrics. In both cases the difference is 1, but MSE and MAPE
        # will have different values.
        y_true = {
            "a": np.ones((3, 2), dtype="float32"),
            "b": np.ones((3, 2), dtype="float32"),
        }
        y_pred = {
            # MSE(a) = 1.0
            "a": np.full((3, 2), 2.0, dtype="float32"),
            # MAPE(b) = 100.0
            "b": np.zeros((3, 2), dtype="float32"),
        }
        compile_metrics.update_state(y_true, y_pred)

        result = compile_metrics.result()
        self.assertIsInstance(result, dict)
        self.assertEqual(
            list(result.keys()),
            [
                "b_mean_squared_error",
                "a_mean_absolute_percentage_error",
            ],
        )
        self.assertAllClose(result["a_mean_absolute_percentage_error"], 100.0)
        self.assertAllClose(result["b_mean_squared_error"], 1.0)

    def test_dict_outputs_outputs_ordering(self):
        """Tests that when the metrics are not declared in the same order as
        the keys in the output dict, they are remapped correctly."""

        # Put metrics in the wrong order to check the reordering happened.
        compile_metrics = CompileMetrics(
            metrics={
                "b": metrics_module.MeanAbsolutePercentageError(),
                "a": metrics_module.MeanSquaredError(),
            },
            weighted_metrics=None,
            output_names=["dense_1", "dense_2"],
        )

        # Symbolic build with dict outputs keyed by user-facing names.
        y_true = {
            "a": KerasTensor((3, 2)),
            "b": KerasTensor((3, 5)),
        }
        y_pred = {
            "a": KerasTensor((3, 2)),
            "b": KerasTensor((3, 5)),
        }

        compile_metrics.build(y_true, y_pred)

        # Make the two outputs produce different metric values to verify the
        # order of metrics. In both cases the difference is 1, but MSE and MAPE
        # will have different values.
        y_true = {
            "a": np.ones((3, 2), dtype="float32"),
            "b": np.ones((3, 5), dtype="float32"),
        }
        y_pred = {
            # MSE(a) = 1.0
            "a": np.full((3, 2), 2.0, dtype="float32"),
            # MAPE(b) = 100.0
            "b": np.zeros((3, 5), dtype="float32"),
        }
        compile_metrics.update_state(y_true, y_pred)

        result = compile_metrics.result()
        self.assertIsInstance(result, dict)
        self.assertEqual(
            list(result.keys()),
            ["a_mean_squared_error", "b_mean_absolute_percentage_error"],
        )
        self.assertAllClose(result["a_mean_squared_error"], 1.0)
        self.assertAllClose(result["b_mean_absolute_percentage_error"], 100.0)

    def test_dict_outputs_ignore_mismatched_output_names(self):
        """Tests that when output_names does not match dict keys, the keys from
        the output dict are used."""

        # output_names represent internal op names that do not match dict keys.
        compile_metrics = CompileMetrics(
            metrics={
                "a": metrics_module.MeanSquaredError(),
                "b": metrics_module.MeanSquaredError(),
            },
            weighted_metrics=None,
            output_names=["dense", "dense_1"],
        )

        # Symbolic build with dict outputs keyed by user-facing names.
        y_true = {
            "a": KerasTensor((3, 2)),
            "b": KerasTensor((3, 5)),
        }
        y_pred = {
            "a": KerasTensor((3, 2)),
            "b": KerasTensor((3, 5)),
        }

        # The build method should correctly map metrics for outputs 'a' and 'b',
        # even when the op names do not match.
        compile_metrics.build(y_true, y_pred)

        # Make the two outputs produce different MSEs to verify mapping.
        y_true = {
            "a": np.zeros((3, 2), dtype="float32"),
            "b": np.zeros((3, 5), dtype="float32"),
        }
        y_pred = {
            # MSE(a) = 0.0
            "a": np.zeros((3, 2), dtype="float32"),
            # MSE(b) = 1.0
            "b": np.ones((3, 5), dtype="float32"),
        }
        compile_metrics.update_state(y_true, y_pred)

        result = compile_metrics.result()
        self.assertIsInstance(result, dict)
        self.assertEqual(
            list(result.keys()),
            ["a_mean_squared_error", "b_mean_squared_error"],
        )
        self.assertAllClose(result["a_mean_squared_error"], 0.0)
        self.assertAllClose(result["b_mean_squared_error"], 1.0)

    @parameterized.parameters(False, True)
    def test_deeply_nested_outputs_and_metrics(self, output_names):
        """Tests that when the outputs are deeply nested, we can declare the
        metrics with the same deeply nested structure."""

        compile_metrics = CompileMetrics(
            metrics={
                "a": metrics_module.MeanSquaredError(name="mse_a"),
                "b": {
                    "c": metrics_module.MeanSquaredError(name="mse_c"),
                    "d": [
                        metrics_module.MeanSquaredError(name="mse_d1"),
                        metrics_module.MeanSquaredError(name="mse_d2"),
                    ],
                },
            },
            weighted_metrics=None,
            output_names=["dense", "dense_1", "dense_2", "dense_3"]
            if output_names
            else None,
        )

        y_true = {
            "a": KerasTensor((3, 2)),
            "b": {
                "c": KerasTensor((3, 5)),
                "d": [KerasTensor((3, 7)), KerasTensor((3, 9))],
            },
        }
        y_pred = {
            "a": KerasTensor((3, 2)),
            "b": {
                "c": KerasTensor((3, 5)),
                "d": [KerasTensor((3, 7)), KerasTensor((3, 9))],
            },
        }

        # The build method should correctly map deeply nested metrics.
        compile_metrics.build(y_true, y_pred)

        # Make the three outputs produce different MSEs to verify mapping.
        y_true = {
            "a": np.zeros((3, 2), dtype="float32"),
            "b": {
                "c": np.zeros((3, 5), dtype="float32"),
                "d": [
                    np.zeros((3, 7), dtype="float32"),
                    np.zeros((3, 9), dtype="float32"),
                ],
            },
        }
        y_pred = {
            # MSE(a) = 0.0
            "a": np.zeros((3, 2), dtype="float32"),
            "b": {
                # MSE(c) = 1.0
                "c": np.ones((3, 5), dtype="float32"),
                "d": [
                    # MSE(d1) = 4.0
                    np.full((3, 7), 2.0, dtype="float32"),
                    # MSE(d2) = 9.0
                    np.full((3, 9), 3.0, dtype="float32"),
                ],
            },
        }
        compile_metrics.update_state(y_true, y_pred)

        if output_names:
            expected_keys = [
                "dense_mse_a",
                "dense_1_mse_c",
                "dense_2_mse_d1",
                "dense_3_mse_d2",
            ]
        else:
            expected_keys = ["mse_a", "mse_c", "mse_d1", "mse_d2"]

        result = compile_metrics.result()
        self.assertIsInstance(result, dict)
        self.assertEqual(list(result.keys()), expected_keys)
        self.assertAllClose(result[expected_keys[0]], 0.0)
        self.assertAllClose(result[expected_keys[1]], 1.0)
        self.assertAllClose(result[expected_keys[2]], 4.0)
        self.assertAllClose(result[expected_keys[3]], 9.0)


class TestCompileLoss(testing.TestCase):
    def test_single_output_case(self):
        compile_loss = CompileLoss(
            loss=losses_module.MeanSquaredError(),
        )
        # Test symbolic build
        y_true = KerasTensor((3, 4))
        y_pred = KerasTensor((3, 4))
        compile_loss.build(y_true, y_pred)
        # Test eager build
        y_true = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        y_pred = np.array([[0.4, 0.1], [0.2, 0.6], [0.6, 0.1]])
        compile_loss.build(y_true, y_pred)
        value = compile_loss(y_true, y_pred)
        self.assertAllClose(value, 0.068333, atol=1e-5)

    def test_single_output_case_with_crossentropy_loss(self):
        compile_loss = CompileLoss(loss="crossentropy")

        # Test symbolic build
        y_true = KerasTensor((3, 4))
        y_pred = KerasTensor((3, 4))
        compile_loss.build(y_true, y_pred)
        # Test eager build
        y_true = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        y_pred = np.array([[0.4, 0.1], [0.2, 0.6], [0.6, 0.1]])
        compile_loss.build(y_true, y_pred)
        value = compile_loss(y_true, y_pred)
        self.assertAllClose(value, 0.706595, atol=1e-5)

    @parameterized.parameters(True, False)
    def test_list_output_case(self, broadcast):
        if broadcast:
            # Test broadcasting single loss to all outputs
            compile_loss = CompileLoss(
                loss="mse",
            )
        else:
            compile_loss = CompileLoss(
                loss=["mse", "mse"],
            )
        # Test symbolic build
        y_true = [KerasTensor((3, 4)), KerasTensor((3, 4))]
        y_pred = [KerasTensor((3, 4)), KerasTensor((3, 4))]
        compile_loss.build(y_true, y_pred)
        # Test eager build
        y_true = [
            np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
            np.array([[0.7, 0.8], [0.9, 1.0], [1.1, 1.2]]),
        ]
        y_pred = [
            np.array([[1.2, 1.1], [1.0, 0.9], [0.8, 0.7]]),
            np.array([[0.6, 0.5], [0.4, 0.3], [0.2, 0.1]]),
        ]
        compile_loss.build(y_true, y_pred)
        value = compile_loss(y_true, y_pred)
        self.assertAllClose(value, 0.953333, atol=1e-5)

    @parameterized.parameters(True, False)
    def test_dict_output_case(self, broadcast):
        if broadcast:
            # Test broadcasting single loss to all outputs
            compile_loss = CompileLoss(
                loss="mse",
            )
        else:
            compile_loss = CompileLoss(
                loss={"a": "mse", "b": "mse"},
            )
        # Test symbolic build
        y_true = {
            "a": KerasTensor((3, 4)),
            "b": KerasTensor((3, 4)),
        }
        y_pred = {
            "a": KerasTensor((3, 4)),
            "b": KerasTensor((3, 4)),
        }
        compile_loss.build(y_true, y_pred)
        # Test eager build
        y_true = {
            "a": np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
            "b": np.array([[0.7, 0.8], [0.9, 1.0], [1.1, 1.2]]),
        }
        y_pred = {
            "a": np.array([[1.2, 1.1], [1.0, 0.9], [0.8, 0.7]]),
            "b": np.array([[0.6, 0.5], [0.4, 0.3], [0.2, 0.1]]),
        }
        sample_weight = {
            "a": np.array([1.0, 2.0, 3.0]),
            "b": np.array([3.0, 2.0, 1.0]),
        }
        compile_loss.build(y_true, y_pred)
        value = compile_loss(y_true, y_pred, sample_weight)
        self.assertAllClose(value, 1.266666, atol=1e-5)

    def test_list_loss_dict_data(self):
        compile_loss = CompileLoss(loss=["mse", "mae"], output_names=["b", "a"])
        y_true = [KerasTensor((3, 4)), KerasTensor((3, 4))]
        y_pred = [KerasTensor((3, 4)), KerasTensor((3, 4))]
        compile_loss.build(y_true, y_pred)
        y_true = {
            "a": np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
            "b": np.array([[0.7, 0.8], [0.9, 1.0], [1.1, 1.2]]),
        }
        y_pred = {
            "a": np.array([[1.2, 1.1], [1.0, 0.9], [0.8, 0.7]]),
            "b": np.array([[0.6, 0.5], [0.4, 0.3], [0.2, 0.1]]),
        }
        value = compile_loss(y_true, y_pred)
        self.assertAllClose(value, 1.07666, atol=1e-5)

    def test_struct_loss(self):
        y_true = {
            "a": {
                "c": np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
                "d": np.array([[0.7, 0.8], [0.9, 1.0], [1.1, 1.2]]),
            },
            "b": np.array([[0.7, 0.8], [0.9, 1.0], [1.1, 1.2]]),
        }
        y_pred = {
            "a": {
                "c": np.array([[1.2, 1.1], [1.0, 0.9], [0.8, 0.7]]),
                "d": np.array([[0.6, 0.5], [0.4, 0.3], [0.2, 0.1]]),
            },
            "b": np.array([[0.6, 0.5], [0.4, 0.3], [0.2, 0.1]]),
        }
        loss = {"a": {"c": "mse", "d": "mae"}}
        compile_loss = CompileLoss(loss=loss, output_names=["c", "d", "b"])
        y_true_symb = tree.map_structure(lambda _: KerasTensor((3, 4)), y_true)
        y_pred_symb = tree.map_structure(lambda _: KerasTensor((3, 4)), y_pred)
        compile_loss.build(y_true_symb, y_pred_symb)
        value = compile_loss(y_true, y_pred)
        self.assertAllClose(value, 1.07666, atol=1e-5)

    def test_struct_loss_valid_weights(self):
        y_true = {
            "a": np.array([1, 2]),
            "b": np.array([1, 2]),
        }
        y_pred = {
            "a": np.array([3, 4]),
            "b": np.array([3, 4]),
        }
        loss = {"a": "mse", "b": "mse"}
        compile_loss = CompileLoss(
            loss=loss,
            output_names=["a", "b"],
            loss_weights={
                "a": np.ones((2,)),
                "b": np.zeros((2,)),
            },
        )
        compile_loss.build(y_true, y_pred)
        value = compile_loss(y_true, y_pred)
        self.assertAllClose(value, np.full((2,), 4.0))

        # Metrics still report unweighted loss.
        a_loss_mean, b_loss_mean = compile_loss.metrics
        self.assertEqual(a_loss_mean.result(), 4)
        self.assertEqual(b_loss_mean.result(), 4)

    def test_struct_loss_invalid_weights(self):
        y_true = {
            "a": {
                "c": np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
                "d": np.array([[0.7, 0.8], [0.9, 1.0], [1.1, 1.2]]),
            },
            "b": np.array([[0.7, 0.8], [0.9, 1.0], [1.1, 1.2]]),
        }
        y_pred = {
            "a": {
                "c": np.array([[1.2, 1.1], [1.0, 0.9], [0.8, 0.7]]),
                "d": np.array([[0.6, 0.5], [0.4, 0.3], [0.2, 0.1]]),
            },
            "b": np.array([[0.6, 0.5], [0.4, 0.3], [0.2, 0.1]]),
        }
        loss = {"a": {"c": "mse", "d": "mae"}}
        compile_loss = CompileLoss(
            loss=loss, output_names=["c", "d", "b"], loss_weights=[1]
        )
        y_true_symb = tree.map_structure(lambda _: KerasTensor((3, 4)), y_true)
        y_pred_symb = tree.map_structure(lambda _: KerasTensor((3, 4)), y_pred)
        with self.assertRaisesRegex(
            ValueError, "must match the number of losses"
        ):
            compile_loss.build(y_true_symb, y_pred_symb)

    def test_struct_loss_indice_path(self):
        y_true = {
            "a": (
                np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
                np.array([[0.7, 0.8], [0.9, 1.0], [1.1, 1.2]]),
            ),
            "b": np.array([[0.7, 0.8], [0.9, 1.0], [1.1, 1.2]]),
        }
        y_pred = {
            "a": (
                np.array([[1.2, 1.1], [1.0, 0.9], [0.8, 0.7]]),
                np.array([[0.6, 0.5], [0.4, 0.3], [0.2, 0.1]]),
            ),
            "b": np.array([[0.6, 0.5], [0.4, 0.3], [0.2, 0.1]]),
        }
        loss = {"a": ["mse", "mae"]}
        compile_loss = CompileLoss(loss=loss, output_names=["c", "d", "b"])
        y_true_symb = tree.map_structure(lambda _: KerasTensor((3, 4)), y_true)
        y_pred_symb = tree.map_structure(lambda _: KerasTensor((3, 4)), y_pred)
        compile_loss.build(y_true_symb, y_pred_symb)
        value = compile_loss(y_true, y_pred)
        self.assertAllClose(value, 1.07666, atol=1e-5)

    def test_struct_loss_namedtuple(self):
        Point = namedtuple("Point", ["x", "y"])
        y_true = {
            "a": Point(
                np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
                np.array([[0.7, 0.8], [0.9, 1.0], [1.1, 1.2]]),
            ),
            "b": np.array([[0.7, 0.8], [0.9, 1.0], [1.1, 1.2]]),
        }
        y_pred = {
            "a": Point(
                np.array([[1.2, 1.1], [1.0, 0.9], [0.8, 0.7]]),
                np.array([[0.6, 0.5], [0.4, 0.3], [0.2, 0.1]]),
            ),
            "b": np.array([[0.6, 0.5], [0.4, 0.3], [0.2, 0.1]]),
        }
        loss = {"a": Point("mse", "mae")}
        compile_loss = CompileLoss(loss=loss, output_names=["c", "d", "b"])
        y_true_symb = tree.map_structure(lambda _: KerasTensor((3, 4)), y_true)
        y_pred_symb = tree.map_structure(lambda _: KerasTensor((3, 4)), y_pred)
        compile_loss.build(y_true_symb, y_pred_symb)
        value = compile_loss(y_true, y_pred)
        self.assertAllClose(value, 1.07666, atol=1e-5)

    def test_struct_loss_invalid_path(self):
        y_true = {
            "a": {
                "c": np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
                "d": np.array([[0.7, 0.8], [0.9, 1.0], [1.1, 1.2]]),
            },
            "b": np.array([[0.7, 0.8], [0.9, 1.0], [1.1, 1.2]]),
        }
        y_pred = {
            "a": {
                "c": np.array([[1.2, 1.1], [1.0, 0.9], [0.8, 0.7]]),
                "d": np.array([[0.6, 0.5], [0.4, 0.3], [0.2, 0.1]]),
            },
            "b": np.array([[0.6, 0.5], [0.4, 0.3], [0.2, 0.1]]),
        }
        loss = {"a": {"c": "mse"}, "b": {"d": "mae"}}
        compile_loss = CompileLoss(loss=loss, output_names=["c", "d", "b"])
        y_true_symb = tree.map_structure(lambda _: KerasTensor((3, 4)), y_true)
        y_pred_symb = tree.map_structure(lambda _: KerasTensor((3, 4)), y_pred)
        with self.assertRaisesRegex(
            KeyError, "can't be found in the model's output"
        ):
            compile_loss.build(y_true_symb, y_pred_symb)

    def test_different_container_types(self):
        y1, y2, y3 = np.array([[1]]), np.array([[2]]), np.array([[3]])
        y_true = ([{"a": y1}, {"b": ([y2], y3)}],)
        y_pred = [({"a": y1}, {"b": [(y2,), y3]})]
        loss = "mse"
        compile_loss = CompileLoss(loss=loss, output_names=["a", "b", "c"])
        y_true_symb = tree.map_structure(lambda _: KerasTensor((1, 1)), y_true)
        y_pred_symb = tree.map_structure(lambda _: KerasTensor((1, 1)), y_pred)
        compile_loss.build(y_true_symb, y_pred_symb)
        compile_loss(y_true, y_pred)

    def test_structure_mismatch(self):
        y_true = [np.array([[1]]), np.array([[1]])]
        y_pred = [np.array([[1]]), np.array([[1]])]
        loss = ["mse", "mse"]
        compile_loss = CompileLoss(loss=loss, output_names=["a", "b"])
        y_true_symb = tree.map_structure(lambda _: KerasTensor((1, 1)), y_true)
        y_pred_symb = tree.map_structure(lambda _: KerasTensor((1, 1)), y_pred)
        compile_loss.build(y_true_symb, y_pred_symb)
        with self.assertRaisesRegex(
            ValueError, "y_true and y_pred have different structures."
        ):
            wrong_struc_y_true = [np.array([[1]])]
            compile_loss(wrong_struc_y_true, y_pred)

    @parameterized.parameters(
        ["mse", None, None],
        [None, "mse", None],
        [None, None, "mse"],
        [None, "mse", "mse"],
        ["mse", None, "mse"],
    )
    def test_y_true_partial_y_pred_span(self, *loss_conf):
        loss_conf = list(loss_conf)
        ones = np.ones((320, 3))
        zeros = np.zeros((320, 3))
        twos = np.ones((320, 3)) * 2
        y_pred = [zeros, ones, twos]
        y_true = [y for y, loss in zip(y_pred, loss_conf) if loss is not None]
        y_true = y_true[0] if len(y_true) == 1 else y_true
        compile_loss = CompileLoss(loss=loss_conf, output_names=["a", "b", "c"])
        # build call
        compile_loss(y_true, y_pred)
        # built call
        loss = compile_loss(y_true, y_pred)
        self.assertEqual(loss, 0.0)

    @parameterized.named_parameters(
        ("two_first", 2, 0),
        ("two_last", 2, 1),
        ("three_first", 3, 0),
        ("three_middle", 3, 1),
        ("three_last", 3, 2),
    )
    def test_partial_target_preserves_batch(self, output_count, active):
        if output_count == 2:
            prediction = np.array([[1.0], [2.0]], dtype="float32")
            y_true = np.array([[2.0], [1.0]], dtype="float32")
            expected = 1.0
        else:
            prediction = np.array([[1.0], [2.0], [-0.5]], dtype="float32")
            y_true = np.array([[2.0], [1.0], [0.25]], dtype="float32")
            expected = 41 / 48
        y_pred = [prediction + 3 * (i + 1) for i in range(output_count)]
        y_pred[active] = prediction
        loss_conf = [None] * output_count
        loss_conf[active] = "mse"
        for target in ([y_true], y_true):
            compile_loss = CompileLoss(loss=loss_conf)
            # Both the lazy build and the subsequent call need the whole batch.
            for _ in range(2):
                self.assertAllClose(
                    compile_loss(target, y_pred), expected, atol=2e-6
                )

    def test_target_leaf_with_empty_prediction_sibling(self):
        y_true = np.array([[2.0], [1.0]], dtype="float32")
        prediction = np.array([[1.0], [2.0]], dtype="float32")
        for target in ([[], y_true], y_true):
            compile_loss = CompileLoss(loss="mse")
            self.assertAllClose(compile_loss(target, [[], prediction]), 1.0)

    @parameterized.parameters((3, 2, 3), (2, 3, 2))
    def test_partial_target_batch_transitions(self, *batch_sizes):
        compile_loss = CompileLoss(
            loss=[None, "mse"], output_names=["unused", "live"]
        )
        for step, batch_size in enumerate(batch_sizes):
            prediction = np.arange(1, batch_size + 1, dtype="float32")[:, None]
            y_true = prediction[::-1].copy() + step * 0.5
            weight = np.arange(1, batch_size + 1, dtype="float32") + step
            original_target, original_weight = y_true.copy(), weight.copy()
            # Independent scalar arithmetic, with reduction by example count.
            expected = (
                sum(
                    float(w) * (float(p) - float(y)) ** 2
                    for w, p, y in zip(weight, prediction[:, 0], y_true[:, 0])
                )
                / batch_size
            )
            if step == 1:
                target = (np.zeros_like(y_true), y_true)
                predictions = (-prediction, prediction)
            elif step == 2:
                target = {"live": y_true, "unused": np.zeros_like(y_true)}
                predictions = [-prediction, prediction]
            else:
                target = y_true
                predictions = [-prediction, prediction]
            self.assertAllClose(
                compile_loss(target, predictions, weight), expected
            )
            self.assertAllEqual(y_true, original_target)
            self.assertAllEqual(weight, original_weight)

    def test_named_targets_preserve_output_association(self):
        class NumericMSE(loss.Loss):
            def __call__(self, y_true, y_pred, sample_weight=None):
                # Diagnose a discarded name before Loss converts string data.
                if isinstance(y_true, str):
                    raise TypeError("Expected a numeric target")
                return super().__call__(y_true, y_pred, sample_weight)

            def call(self, y_true, y_pred):
                return ops.mean(ops.square(y_true - y_pred), axis=-1)

        a = np.array([[2.0], [1.0]], dtype="float32")
        b = np.array([[7.0], [3.0]], dtype="float32")
        predictions = [
            np.array([[1.0], [2.0]], dtype="float32"),
            np.array([[3.0], [5.0]], dtype="float32"),
        ]
        for targets in ({"a": b, "z": a}, {"z": a, "a": b}):
            compile_loss = CompileLoss(
                loss=[NumericMSE(), "mae"], output_names=["z", "a"]
            )
            self.assertAllClose(compile_loss(targets, predictions), 4.0)
        compile_loss = CompileLoss(
            loss=[NumericMSE(), "mae"], output_names=["z", "a"]
        )
        with self.assertRaisesRegex(TypeError, "Expected a numeric target"):
            compile_loss({"wrong_z": a, "wrong_a": b}, predictions)

    def test_partial_targets_with_repeated_and_zero_weight_losses(self):
        a = np.array([[2.0], [1.0]], dtype="float32")
        b = np.array([[7.0], [3.0]], dtype="float32")
        p = np.array([[1.0], [2.0]], dtype="float32")
        q = np.array([[3.0], [5.0]], dtype="float32")
        repeated = CompileLoss(loss=[["mse", "mae"], None])
        self.assertAllClose(repeated([a, b], [p, q]), 2.0)
        weighted = CompileLoss(
            loss=["mse", None, "mae"], loss_weights=[0.0, 1.0, 2.0]
        )
        self.assertAllClose(weighted([a, b], [p, q, q]), 6.0)
        self.assertAllClose([m.result() for m in weighted.metrics], [1.0, 3.0])

    @parameterized.parameters(1, 2, 3)
    def test_bare_target_cannot_supply_two_losses(self, batch_size):
        target = np.ones((batch_size, 1), dtype="float32")
        compile_loss = CompileLoss(loss=["mse", "mse"])
        with self.assertRaisesRegex(ValueError, "different structures"):
            compile_loss(target, [target, target])

    def test_loss_error_includes_output_name_and_shapes(self):
        class FailingLoss(loss.Loss):
            def call(self, y_true, y_pred):
                raise ValueError("Shapes are not compatible")

        compile_loss = CompileLoss(
            loss={
                "output_1": "mse",
                "output_2": FailingLoss(name="failing_loss"),
            }
        )

        y_true = {
            "output_1": ops.ones((2, 3)),
            "output_2": ops.ones((2, 3)),
        }
        y_pred = {
            "output_1": ops.ones((2, 3)),
            "output_2": ops.ones((2, 5)),
        }

        with self.assertRaisesRegex(
            ValueError,
            r"Error when computing loss for output 'output_2'\. "
            r"Received target shape \(2, 3\) and "
            r"prediction shape \(2, 5\)\.\n"
            r"Shapes are not compatible",
        ):
            compile_loss(y_true, y_pred)
