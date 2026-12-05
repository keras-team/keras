import os
import pickle

import numpy as np
import pytest
from absl.testing import parameterized

from keras.src import backend
from keras.src import dtype_policies
from keras.src import layers
from keras.src import losses as losses_module
from keras.src import models
from keras.src import ops
from keras.src import saving
from keras.src import testing
from keras.src.backend import config
from keras.src.backend.common import set_keras_mask
from keras.src.backend.common import standardize_dtype
from keras.src.losses.loss import Loss
from keras.src.losses.loss import squeeze_or_expand_to_same_rank


class ExampleLoss(Loss):
    def call(self, y_true, y_pred):
        return (y_true - y_pred) ** 2


class LossTest(testing.TestCase):
    def setUp(self):
        super().setUp()
        self._global_dtype_policy = dtype_policies.dtype_policy.dtype_policy()
        self._floatx = config.floatx()

    def tearDown(self):
        super().tearDown()
        dtype_policies.dtype_policy.set_dtype_policy(self._global_dtype_policy)
        config.set_floatx(self._floatx)

    def test_squeeze_or_expand(self):
        x1 = ops.ones((3,))
        x2 = ops.ones((3, 1))
        x1, x2 = squeeze_or_expand_to_same_rank(x1, x2)
        self.assertEqual(ops.shape(x1), (3, 1))
        self.assertEqual(ops.shape(x2), (3, 1))

        x1 = ops.ones((3, 2))
        x2 = ops.ones((3, 2, 1))
        x1, x2 = squeeze_or_expand_to_same_rank(x1, x2)
        self.assertEqual(ops.shape(x1), (3, 2))
        self.assertEqual(ops.shape(x2), (3, 2))

        x1 = ops.ones((3,))
        x2 = ops.ones((3, 1))
        x2, x1 = squeeze_or_expand_to_same_rank(x2, x1)
        self.assertEqual(ops.shape(x1), (3, 1))
        self.assertEqual(ops.shape(x2), (3, 1))

        x1 = ops.ones((3, 2))
        x2 = ops.ones((3, 2, 1))
        x2, x1 = squeeze_or_expand_to_same_rank(x2, x1)
        self.assertEqual(ops.shape(x1), (3, 2))
        self.assertEqual(ops.shape(x2), (3, 2))

    def test_reduction(self):
        y_true = np.array([1.0, 0.0, 1.0, 0.0])
        y_pred = np.array([0.1, 0.2, 0.3, 0.4])

        # No reduction
        loss_fn = ExampleLoss(reduction=None)
        loss = loss_fn(y_true, y_pred)
        self.assertEqual(standardize_dtype(loss.dtype), "float32")
        self.assertAllClose((y_true - y_pred) ** 2, loss)

        # sum
        loss_fn = ExampleLoss(reduction="sum")
        loss = loss_fn(y_true, y_pred)
        self.assertEqual(standardize_dtype(loss.dtype), "float32")
        self.assertAllClose(np.sum((y_true - y_pred) ** 2), loss)

        # sum_over_batch_size or mean
        loss_fn = ExampleLoss(reduction="sum_over_batch_size")
        loss = loss_fn(y_true, y_pred)
        self.assertEqual(standardize_dtype(loss.dtype), "float32")
        self.assertAllClose(np.sum((y_true - y_pred) ** 2) / 4, loss)

        # bad reduction
        with self.assertRaisesRegex(ValueError, "Invalid value for argument"):
            ExampleLoss(reduction="abc")

    def test_mask(self):
        mask = np.array([True, False, True, True])
        y_true = np.array([1.0, 0.0, 1.0, 0.0])
        y_pred = np.array([0.1, 0.2, 0.3, 0.4])

        masked_y_true = np.array([1.0, 1.0, 0.0])
        masked_y_pred = np.array([0.1, 0.3, 0.4])

        mask = ops.convert_to_tensor(mask)
        y_true = ops.convert_to_tensor(y_true)
        y_pred = ops.convert_to_tensor(y_pred)
        set_keras_mask(y_pred, mask)

        loss_fn = ExampleLoss()
        loss = loss_fn(y_true, y_pred)
        self.assertEqual(standardize_dtype(loss.dtype), "float32")
        self.assertAllClose(
            np.sum((masked_y_true - masked_y_pred) ** 2) / 3, loss
        )

        # Test edge case where everything is masked.
        mask = np.array([False, False, False, False])
        set_keras_mask(y_pred, mask)
        loss = loss_fn(y_true, y_pred)
        self.assertEqual(standardize_dtype(loss.dtype), "float32")
        self.assertAllClose(loss, 0)  # No NaN.

    def test_sample_weight(self):
        sample_weight = np.array([0.4, 0.3, 0.2, 0.1])
        y_true = np.array([1.0, 0.0, 1.0, 0.0])
        y_pred = np.array([0.1, 0.2, 0.3, 0.4])

        loss_fn = ExampleLoss()
        loss = loss_fn(y_true, y_pred, sample_weight=sample_weight)
        self.assertEqual(standardize_dtype(loss.dtype), "float32")
        self.assertAllClose(
            np.sum(sample_weight * (y_true - y_pred) ** 2) / 4, loss
        )

        # Test edge case where every weight is 0.
        sample_weight = np.array([0.0, 0.0, 0.0, 0.0])
        loss = loss_fn(y_true, y_pred, sample_weight=sample_weight)
        self.assertEqual(standardize_dtype(loss.dtype), "float32")
        self.assertAllClose(loss, 0)  # No NaN.

    def test_1d_sample_weight_with_sequence_output(self):
        sample_weight = np.array([1.0, 2.0, 0.5], "float32")
        y_true = np.random.RandomState(0).rand(3, 5, 2).astype("float32")
        y_pred = np.random.RandomState(1).rand(3, 5, 2).astype("float32")
        tiled = np.tile(sample_weight[:, None], (1, 5))

        loss_fn = losses_module.MeanSquaredError()
        self.assertAllClose(
            loss_fn(y_true, y_pred, sample_weight=sample_weight),
            loss_fn(y_true, y_pred, sample_weight=tiled),
        )

        mask = np.array([[1, 1, 1, 0, 0]] * 3, "bool")
        masked_pred = ops.convert_to_tensor(y_pred)
        set_keras_mask(masked_pred, mask)
        masked_pred_tiled = ops.convert_to_tensor(y_pred)
        set_keras_mask(masked_pred_tiled, mask)
        self.assertAllClose(
            loss_fn(y_true, masked_pred, sample_weight=sample_weight),
            loss_fn(y_true, masked_pred_tiled, sample_weight=tiled),
        )

    @pytest.mark.skipif(
        backend.backend() == "numpy",
        reason="The NumPy backend doesn't support `fit`.",
    )
    def test_fit_with_1d_sample_weight_and_sequence_output(self):
        model = models.Sequential(
            [
                layers.Input((5,)),
                layers.Embedding(6, 4),
                layers.Dense(4, activation="softmax"),
            ]
        )
        model.compile("sgd", "sparse_categorical_crossentropy")
        x = np.random.RandomState(0).randint(0, 6, (3, 5))
        y = np.random.RandomState(1).randint(0, 4, (3, 5))
        sample_weight = np.array([1.0, 2.0, 0.5], "float32")
        model.fit(x, y, sample_weight=sample_weight, batch_size=3, verbose=0)
        loss_1d = model.evaluate(
            x, y, sample_weight=sample_weight, batch_size=3, verbose=0
        )
        # Recompile so a different weight rank doesn't reuse the traced step.
        model.compile("sgd", "sparse_categorical_crossentropy")
        loss_2d = model.evaluate(
            x,
            y,
            sample_weight=np.tile(sample_weight[:, None], (1, 5)),
            batch_size=3,
            verbose=0,
        )
        self.assertAllClose(loss_1d, loss_2d)

    def test_mask_and_sample_weight(self):
        sample_weight = np.array([0.4, 0.3, 0.2, 0.1])
        y_true = np.array([1.0, 0.0, 1.0, 0.0])
        y_pred = np.array([0.1, 0.2, 0.3, 0.4])
        mask = np.array([True, False, True, True])

        masked_sample_weight = np.array([0.4, 0.2, 0.1])
        masked_y_true = np.array([1.0, 1.0, 0.0])
        masked_y_pred = np.array([0.1, 0.3, 0.4])

        mask = ops.convert_to_tensor(mask)
        y_true = ops.convert_to_tensor(y_true)
        y_pred = ops.convert_to_tensor(y_pred)
        set_keras_mask(y_pred, mask)

        loss_fn = ExampleLoss()
        loss = loss_fn(y_true, y_pred, sample_weight=sample_weight)
        self.assertEqual(standardize_dtype(loss.dtype), "float32")
        self.assertAllClose(
            np.sum(masked_sample_weight * (masked_y_true - masked_y_pred) ** 2)
            / 3,
            loss,
        )

    @parameterized.product(
        reduction=(
            "sum_over_batch_size",
            "mean",
            "sum",
            "mean_with_sample_weight",
            None,
            "none",
        ),
        sample_weight_shape=((2, 2), (2, 1), (2, 2, 1)),
    )
    def test_mask_does_not_mutate_sample_weight(
        self, reduction, sample_weight_shape
    ):
        sample_weight_values = np.array([[2, 5], [3, 7]], dtype="float32")
        if sample_weight_shape == (2, 1):
            sample_weight_values = sample_weight_values[:, :1]
        sample_weight_values = sample_weight_values.reshape(sample_weight_shape)
        sample_weight = ops.convert_to_tensor(sample_weight_values.copy())
        y_true = ops.convert_to_tensor([[1, 4], [3, 2]], dtype="float32")
        y_pred = ops.zeros((2, 2))
        mask = ops.convert_to_tensor([[True, False], [True, False]])
        set_keras_mask(y_pred, mask)

        expected_loss = {
            "sum_over_batch_size": 14.5,
            "mean": 14.5,
            "sum": 29,
            "mean_with_sample_weight": 5.8,
            None: [[2, 0], [27, 0]],
            "none": [[2, 0], [27, 0]],
        }[reduction]
        loss_fn = ExampleLoss(reduction=reduction)

        # Reuse the caller-owned tensor as a data loader would.
        for _ in range(3):
            loss = loss_fn(y_true, y_pred, sample_weight=sample_weight)
            self.assertAllClose(expected_loss, loss)
            self.assertAllClose(sample_weight_values, sample_weight)

    def test_mask_and_sample_weight_rank2(self):
        # check loss of inputs with duplicate rows doesn't change
        sample_weight = np.array([0.4, 0.3, 0.2, 0.1])
        y_true = np.array([1.0, 0.0, 1.0, 0.0])
        y_pred = np.array([0.1, 0.2, 0.3, 0.4])
        mask = np.array([True, False, True, True])

        mask = ops.convert_to_tensor(mask)
        y_true = ops.convert_to_tensor(y_true)
        y_pred = ops.convert_to_tensor(y_pred)
        set_keras_mask(y_pred, mask)

        loss_fn = ExampleLoss()
        rank1_loss = loss_fn(y_true, y_pred, sample_weight=sample_weight)

        # duplicate rows
        mask = ops.tile(ops.expand_dims(mask, axis=0), (2, 1))
        y_true = ops.tile(ops.expand_dims(y_true, axis=0), (2, 1))
        y_pred = ops.tile(ops.expand_dims(y_pred, axis=0), (2, 1))
        sample_weight = ops.tile(ops.expand_dims(sample_weight, axis=0), (2, 1))
        set_keras_mask(y_pred, mask)
        rank2_loss = loss_fn(y_true, y_pred, sample_weight=sample_weight)
        self.assertAllClose(rank1_loss, rank2_loss)

    @parameterized.named_parameters(
        ("mask", "mask"),
        ("sample_weight", "sample_weight"),
        ("ys", "ys"),
    )
    def test_rank_adjustment(self, uprank):
        sample_weight = np.array([0.4, 0.3, 0.2, 0.1])
        y_true = np.array([1.0, 0.0, 1.0, 0.0])
        y_pred = np.array([0.1, 0.2, 0.3, 0.4])
        mask = np.array([True, False, True, True])

        if uprank == "mask":
            mask = np.expand_dims(mask, -1)
        elif uprank == "sample_weight":
            sample_weight = np.expand_dims(sample_weight, -1)
        elif uprank == "ys":
            y_true = np.expand_dims(y_true, -1)
            y_pred = np.expand_dims(y_pred, -1)

        masked_sample_weight = np.array([0.4, 0.2, 0.1])
        masked_y_true = np.array([1.0, 1.0, 0.0])
        masked_y_pred = np.array([0.1, 0.3, 0.4])

        mask = ops.convert_to_tensor(mask)
        y_true = ops.convert_to_tensor(y_true)
        y_pred = ops.convert_to_tensor(y_pred)
        set_keras_mask(y_pred, mask)

        loss_fn = ExampleLoss()
        loss = loss_fn(y_true, y_pred, sample_weight=sample_weight)
        self.assertEqual(standardize_dtype(loss.dtype), "float32")
        self.assertAllClose(
            np.sum(masked_sample_weight * (masked_y_true - masked_y_pred) ** 2)
            / 3,
            loss,
        )

    def test_mixed_dtypes(self):
        sample_weight = np.array([0.4, 0.3, 0.2, 0.1], dtype="float64")
        y_true = np.array([1.0, 0.0, 1.0, 0.0], dtype="int32")
        y_pred = np.array([0.1, 0.2, 0.3, 0.4], dtype="float32")

        loss_fn = ExampleLoss()
        loss = loss_fn(y_true, y_pred, sample_weight=sample_weight)
        self.assertEqual(standardize_dtype(loss.dtype), "float32")
        self.assertAllClose(
            np.sum(sample_weight * (y_true - y_pred) ** 2) / 4,
            loss,
        )

    def test_pickle(self):
        loss = losses_module.get("mse")
        loss = pickle.loads(pickle.dumps(loss))
        self.assertEqual(loss, losses_module.mean_squared_error)

    def test_get_method(self):
        loss = losses_module.get("mse")
        self.assertEqual(loss, losses_module.mean_squared_error)

        loss = losses_module.get(None)
        self.assertEqual(loss, None)

        with self.assertRaises(ValueError):
            losses_module.get("typo")

    def test_dtype_arg(self):
        y_true = np.array([1.0, 0.0, 1.0, 0.0], dtype="float32")
        y_pred = np.array([0.1, 0.2, 0.3, 0.4], dtype="float32")

        # Note: we use float16 and not float64 to test this because
        # JAX will map float64 to float32.
        loss_fn = ExampleLoss(dtype="float16")
        loss = loss_fn(y_true, y_pred)
        self.assertDType(loss, "float16")

        # Test DTypePolicy for `dtype` argument
        loss_fn = ExampleLoss(dtype=dtype_policies.DTypePolicy("mixed_float16"))
        loss = loss_fn(y_true, y_pred)
        self.assertDType(loss, "float16")

        # `dtype` setter should raise AttributeError
        with self.assertRaises(AttributeError):
            loss_fn.dtype = "bfloat16"

    def test_default_dtype(self):
        y_true = np.array([1.0, 0.0, 1.0, 0.0], dtype="float32")
        y_pred = np.array([0.1, 0.2, 0.3, 0.4], dtype="float32")

        # Defaults to `keras.config.floatx()` not global `dtype_policy`
        dtype_policies.dtype_policy.set_dtype_policy("mixed_float16")
        loss_fn = ExampleLoss()
        loss = loss_fn(y_true, y_pred)
        self.assertDType(loss, "float32")

        config.set_floatx("float16")
        loss_fn = ExampleLoss()
        loss = loss_fn(y_true, y_pred)
        self.assertDType(loss, config.floatx())

    def test_get_config_and_from_config_dtype(self):
        # Default dtype should not add dtype to config
        loss_default = ExampleLoss()
        config_default = loss_default.get_config()
        self.assertNotIn("dtype", config_default)
        restored_default = ExampleLoss.from_config(config_default)
        self.assertEqual(restored_default.dtype, config.floatx())

        # Explicit string dtype should be saved in config and restored
        loss_f16 = ExampleLoss(dtype="float16")
        config_f16 = loss_f16.get_config()
        self.assertEqual(config_f16.get("dtype"), "float16")
        restored_f16 = ExampleLoss.from_config(config_f16)
        self.assertEqual(restored_f16.dtype, "float16")

        loss_bf16 = ExampleLoss(dtype="bfloat16")
        config_bf16 = loss_bf16.get_config()
        self.assertEqual(config_bf16.get("dtype"), "bfloat16")
        restored_bf16 = ExampleLoss.from_config(config_bf16)
        self.assertEqual(restored_bf16.dtype, "bfloat16")

        # Explicit DTypePolicy should save serialized policy in config
        loss_policy = ExampleLoss(
            dtype=dtype_policies.DTypePolicy("mixed_float16")
        )
        config_policy = loss_policy.get_config()
        self.assertEqual(
            config_policy.get("dtype"),
            dtype_policies.serialize(
                dtype_policies.DTypePolicy("mixed_float16")
            ),
        )
        restored_policy = ExampleLoss.from_config(config_policy)
        self.assertEqual(restored_policy.dtype, "float16")

    def test_model_save_and_load_preserves_loss_dtype(self):
        model = models.Sequential([layers.Dense(1, input_shape=(2,))])
        loss = losses_module.MeanSquaredError(dtype="bfloat16")
        model.compile(optimizer="sgd", loss=loss)

        temp_filepath = os.path.join(
            self.get_temp_dir(), "loss_dtype_model.keras"
        )
        model.save(temp_filepath)
        loaded_model = saving.load_model(temp_filepath)
        self.assertEqual(loaded_model.loss.dtype, "bfloat16")
