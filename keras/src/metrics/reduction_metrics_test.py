import numpy as np

from keras.src import backend
from keras.src import layers
from keras.src import metrics
from keras.src import models
from keras.src import ops
from keras.src import testing
from keras.src.backend.common import KerasTensor
from keras.src.backend.common import set_keras_mask
from keras.src.metrics import reduction_metrics
from keras.src.saving import register_keras_serializable


class SumTest(testing.TestCase):
    def test_config(self):
        sum_obj = reduction_metrics.Sum(name="sum", dtype="float32")
        self.assertEqual(sum_obj.name, "sum")
        self.assertEqual(len(sum_obj.variables), 1)
        self.assertEqual(sum_obj._dtype, "float32")

        # Check save and restore config
        sum_obj2 = reduction_metrics.Sum.from_config(sum_obj.get_config())
        self.assertEqual(sum_obj2.name, "sum")
        self.assertEqual(len(sum_obj2.variables), 1)
        self.assertEqual(sum_obj2._dtype, "float32")

    def test_unweighted(self):
        sum_obj = reduction_metrics.Sum(name="sum", dtype="float32")
        sum_obj.update_state([1, 3, 5, 7])
        result = sum_obj.result()
        self.assertAllClose(result, 16.0, atol=1e-3)

    def test_weighted(self):
        sum_obj = reduction_metrics.Sum(name="sum", dtype="float32")
        sum_obj.update_state([1, 3, 5, 7], sample_weight=[1, 1, 0, 0])
        result = sum_obj.result()
        self.assertAllClose(result, 4.0, atol=1e-3)

    def test_weighted_nd(self):
        sum_obj = reduction_metrics.Sum(name="sum", dtype="float32")
        sum_obj.update_state([[1, 3], [5, 7]], sample_weight=[[1, 1], [1, 0]])
        result = sum_obj.result()
        self.assertAllClose(result, 9.0, atol=1e-3)

    def test_weighted_nd_broadcast(self):
        sum_obj = reduction_metrics.Sum(name="sum", dtype="float32")
        sum_obj.update_state([[1, 3], [5, 7]], sample_weight=[[1, 0]])
        result = sum_obj.result()
        self.assertAllClose(result, 6.0, atol=1e-3)

    def test_masked_values(self):
        values = ops.convert_to_tensor([100.0, 2.0, 4.0], dtype="float32")
        set_keras_mask(values, ops.convert_to_tensor([False, True, True]))

        sum_unweighted = reduction_metrics.Sum(name="sum", dtype="float32")
        sum_unweighted.update_state(values)
        self.assertAllClose(sum_unweighted.result(), 6.0, atol=1e-5)

        sum_weighted = reduction_metrics.Sum(name="sum", dtype="float32")
        sum_weighted.update_state(values, sample_weight=[10.0, 2.0, 3.0])
        self.assertAllClose(sum_weighted.result(), 16.0, atol=1e-5)

        emb = layers.Embedding(
            input_dim=3,
            output_dim=2,
            mask_zero=True,
            weights=[
                np.array([[100.0, 100.0], [2.0, 3.0], [4.0, 5.0]], "float32")
            ],
        )
        masked_3d = emb(np.array([[0, 1, 2]], dtype="int32"))
        sum_3d = reduction_metrics.Sum(name="sum", dtype="float32")
        sum_3d.update_state(masked_3d)
        self.assertAllClose(sum_3d.result(), 14.0, atol=1e-5)


class MeanTest(testing.TestCase):
    def test_config(self):
        mean_obj = reduction_metrics.Mean(name="mean", dtype="float32")
        self.assertEqual(mean_obj.name, "mean")
        self.assertEqual(len(mean_obj.variables), 2)
        self.assertEqual(mean_obj._dtype, "float32")

        # Check save and restore config
        mean_obj2 = reduction_metrics.Mean.from_config(mean_obj.get_config())
        self.assertEqual(mean_obj2.name, "mean")
        self.assertEqual(len(mean_obj2.variables), 2)
        self.assertEqual(mean_obj2._dtype, "float32")

    def test_unweighted(self):
        mean_obj = reduction_metrics.Mean(name="mean", dtype="float32")
        mean_obj.update_state([1, 3, 5, 7])
        result = mean_obj.result()
        self.assertAllClose(result, 4.0, atol=1e-3)

    def test_weighted(self):
        mean_obj = reduction_metrics.Mean(name="mean", dtype="float32")
        mean_obj.update_state([1, 3, 5, 7], sample_weight=[1, 1, 0, 0])
        result = mean_obj.result()
        self.assertAllClose(result, 2.0, atol=1e-3)

    def test_weighted_negative_weights(self):
        mean_obj = reduction_metrics.Mean(name="mean", dtype="float32")
        mean_obj.update_state([1, 3, 5, 7], sample_weight=[-1, -1, 0, 0])
        result = mean_obj.result()
        self.assertAllClose(result, 2.0, atol=1e-3)

    def test_weighted_nd(self):
        mean_obj = reduction_metrics.Mean(name="mean", dtype="float32")
        mean_obj.update_state([[1, 3], [5, 7]], sample_weight=[[1, 1], [1, 0]])
        result = mean_obj.result()
        self.assertAllClose(result, 3.0, atol=1e-3)

    def test_weighted_nd_broadcast(self):
        mean_obj = reduction_metrics.Mean(name="mean", dtype="float32")
        mean_obj.update_state([[1, 3], [5, 7]], sample_weight=[[1, 0]])
        result = mean_obj.result()
        self.assertAllClose(result, 3.0, atol=1e-3)

    def test_weighted_dynamic_shapes(self):
        mean_obj = reduction_metrics.Mean(name="mean", dtype="float32")
        result = backend.compute_output_spec(
            mean_obj, KerasTensor((None, 2)), KerasTensor((None, 2))
        )
        self.assertEqual(result.shape, ())

    def test_masked_values(self):
        values = ops.convert_to_tensor([100.0, 2.0, 4.0], dtype="float32")
        set_keras_mask(values, ops.convert_to_tensor([False, True, True]))

        mean_unweighted = reduction_metrics.Mean(name="mean", dtype="float32")
        mean_unweighted.update_state(values)
        self.assertAllClose(mean_unweighted.result(), 3.0, atol=1e-5)

        mean_weighted = reduction_metrics.Mean(name="mean", dtype="float32")
        mean_weighted.update_state(values, sample_weight=[10.0, 1.0, 3.0])
        self.assertAllClose(mean_weighted.result(), 3.5, atol=1e-5)

        all_masked = ops.convert_to_tensor([100.0, 50.0], dtype="float32")
        set_keras_mask(all_masked, ops.convert_to_tensor([False, False]))
        mean_empty = reduction_metrics.Mean(name="mean", dtype="float32")
        mean_empty.update_state(all_masked)
        self.assertAllClose(mean_empty.result(), 0.0, atol=1e-6)

        mean_unweighted.update_state(all_masked)
        self.assertAllClose(mean_unweighted.result(), 3.0, atol=1e-5)

        emb = layers.Embedding(
            input_dim=3,
            output_dim=2,
            mask_zero=True,
            weights=[
                np.array([[100.0, 100.0], [2.0, 3.0], [4.0, 5.0]], "float32")
            ],
        )
        masked_3d = emb(np.array([[0, 1, 2]], dtype="int32"))
        mean_3d = reduction_metrics.Mean(name="mean", dtype="float32")
        mean_3d.update_state(masked_3d)
        self.assertAllClose(mean_3d.result(), 3.5, atol=1e-5)

    def test_masked_dynamic_shapes(self):
        mean_obj = reduction_metrics.Mean(name="mean", dtype="float32")

        def call_masked(x, mask):
            set_keras_mask(x, mask)
            return mean_obj(x)

        result = backend.compute_output_spec(
            call_masked,
            KerasTensor((None, 2)),
            KerasTensor((None, 2), dtype="bool"),
        )
        self.assertEqual(result.shape, ())


# How users would register a custom function or class to use with
# MeanMetricWrapper.
@register_keras_serializable(package="test", name="mse")
def mse(y_true, y_pred):
    return (y_true - y_pred) ** 2


class MetricWrapperTest(testing.TestCase):
    def test_config(self):
        mse_obj = reduction_metrics.MeanMetricWrapper(
            fn=mse, name="mse", dtype="float32"
        )
        self.assertEqual(mse_obj.name, "mse")
        self.assertEqual(len(mse_obj.variables), 2)
        self.assertEqual(mse_obj._dtype, "float32")
        # Check save and restore config
        mse_obj2 = reduction_metrics.MeanMetricWrapper.from_config(
            mse_obj.get_config()
        )
        self.assertEqual(mse_obj2.name, "mse")
        self.assertEqual(len(mse_obj2.variables), 2)
        self.assertEqual(mse_obj2._dtype, "float32")
        self.assertTrue("fn" in mse_obj2.get_config())

    def test_unweighted(self):
        mse_obj = reduction_metrics.MeanMetricWrapper(
            fn=mse, name="mse", dtype="float32"
        )
        y_true = np.array(
            [[0, 1, 0, 1, 0], [0, 0, 1, 1, 1], [1, 1, 1, 1, 0], [0, 0, 0, 0, 1]]
        )
        y_pred = np.array(
            [[0, 0, 1, 1, 0], [1, 1, 1, 1, 1], [0, 1, 0, 1, 0], [1, 1, 1, 1, 1]]
        )

        mse_obj.update_state(y_true, y_pred)
        result = mse_obj.result()
        self.assertAllClose(result, 0.5, atol=1e-5)

    def test_weighted(self):
        mse_obj = reduction_metrics.MeanMetricWrapper(
            fn=mse, name="mse", dtype="float32"
        )
        y_true = np.array(
            [[0, 1, 0, 1, 0], [0, 0, 1, 1, 1], [1, 1, 1, 1, 0], [0, 0, 0, 0, 1]]
        )
        y_pred = np.array(
            [[0, 0, 1, 1, 0], [1, 1, 1, 1, 1], [0, 1, 0, 1, 0], [1, 1, 1, 1, 1]]
        )
        sample_weight = np.array([1.0, 1.5, 2.0, 2.5])
        result = mse_obj(y_true, y_pred, sample_weight=sample_weight)
        self.assertAllClose(result, 0.54285, atol=1e-5)

    def test_weighted_broadcast(self):
        mse_obj = reduction_metrics.MeanMetricWrapper(
            fn=mse, name="mse", dtype="float32"
        )
        y_true = np.array(
            [[0, 1, 0, 1, 0], [0, 0, 1, 1, 1], [1, 1, 1, 1, 0], [0, 0, 0, 0, 1]]
        )
        y_pred = np.array(
            [[0, 0, 1, 1, 0], [1, 1, 1, 1, 1], [0, 1, 0, 1, 0], [1, 1, 1, 1, 1]]
        )
        sample_weight = np.array([[1.0, 0.0, 0.5, 0.0, 1.0]])
        result = mse_obj(y_true, y_pred, sample_weight=sample_weight)
        self.assertAllClose(result, 0.45, atol=1e-5)

    def test_weighted_dynamic_shape(self):
        mse_obj = reduction_metrics.MeanMetricWrapper(
            fn=mse, name="mse", dtype="float32"
        )
        result = backend.compute_output_spec(
            mse_obj,
            KerasTensor((None, 5)),
            KerasTensor((None, 5)),
            KerasTensor((None, 5)),
        )
        self.assertEqual(result.shape, ())

    def test_binary_accuracy_with_boolean_inputs(self):
        inp = layers.Input(shape=(1,))
        out = inp > 0.5
        model = models.Model(inputs=inp, outputs=out)

        x = np.random.rand(32, 1)
        y = x > 0.5

        res = model.predict(x)
        metric = metrics.BinaryAccuracy()
        metric.update_state(y, res)
        result = metric.result()
        self.assertEqual(result, 1.0)

    def test_masked_fn_output(self):
        def masked_abs_diff(y_true, y_pred):
            y_true = ops.cast(y_true, "float32")
            y_pred = ops.cast(y_pred, "float32")
            out = ops.abs(y_true - y_pred)
            set_keras_mask(out, ops.not_equal(y_true, -1.0))
            return out

        y_true = np.array([-1.0, 2.0, 4.0, 10.0], dtype="float32")
        y_pred_np = np.array([99.0, 0.0, 1.0, 2.0], dtype="float32")

        metric = reduction_metrics.MeanMetricWrapper(
            fn=masked_abs_diff, name="masked_abs_diff", dtype="float32"
        )
        self.assertAllClose(metric(y_true, y_pred_np), 13.0 / 3.0, atol=1e-5)

        metric_weighted = reduction_metrics.MeanMetricWrapper(
            fn=masked_abs_diff, name="masked_abs_diff", dtype="float32"
        )
        self.assertAllClose(
            metric_weighted(
                y_true, y_pred_np, sample_weight=[10.0, 1.0, 3.0, 1.0]
            ),
            3.8,
            atol=1e-5,
        )

        y_pred_masked = ops.convert_to_tensor(y_pred_np)
        set_keras_mask(
            y_pred_masked, ops.convert_to_tensor([True, True, False, True])
        )
        metric_both = reduction_metrics.MeanMetricWrapper(
            fn=masked_abs_diff, name="masked_abs_diff", dtype="float32"
        )
        self.assertAllClose(metric_both(y_true, y_pred_masked), 5.0, atol=1e-5)
