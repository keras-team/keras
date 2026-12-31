import numpy as np
from absl.testing import parameterized

from keras.src import layers
from keras.src import ops
from keras.src import testing
from keras.src.utils.module_utils import tensorflow as tf


class EqualizationTest(testing.TestCase):
    def assertAllInRange(self, array, min_val, max_val):
        self.assertTrue(np.all(array >= min_val))
        self.assertTrue(np.all(array <= max_val))

    def test_layer(self):
        self.run_layer_test(
            layers.Equalization,
            init_kwargs={
                "value_range": (0, 255),
                "data_format": "channels_last",
            },
            input_shape=(1, 2, 2, 3),
            supports_masking=False,
            expected_output_shape=(1, 2, 2, 3),
        )

        self.run_layer_test(
            layers.Equalization,
            init_kwargs={
                "value_range": (0, 255),
                "data_format": "channels_first",
            },
            input_shape=(1, 3, 2, 2),
            supports_masking=False,
            expected_output_shape=(1, 3, 2, 2),
        )

    def test_equalizes_to_all_bins(self):
        rng = np.random.default_rng(seed=42)
        xs = rng.uniform(low=0, high=255, size=(2, 512, 512, 3)).astype(
            np.float32
        )
        layer = layers.Equalization(value_range=(0, 255))
        xs = ops.convert_to_numpy(layer(xs))

        for i in range(0, 256):
            self.assertTrue(np.any(xs == i))

    @parameterized.named_parameters(
        ("float32", np.float32), ("int32", np.int32), ("int64", np.int64)
    )
    def test_input_dtypes(self, dtype):
        rng = np.random.default_rng(seed=42)
        xs = rng.uniform(low=0, high=255, size=(2, 512, 512, 3)).astype(dtype)
        layer = layers.Equalization(value_range=(0, 255))
        xs = ops.convert_to_numpy(layer(xs))

        for i in range(0, 256):
            self.assertTrue(np.any(xs == i))
        self.assertAllInRange(xs, 0, 255)

    @parameterized.named_parameters(("0_255", 0, 255), ("0_1", 0, 1))
    def test_output_range(self, lower, upper):
        rng = np.random.default_rng(seed=42)
        xs = rng.uniform(low=lower, high=upper, size=(2, 512, 512, 3)).astype(
            np.float32
        )
        layer = layers.Equalization(value_range=(lower, upper))
        xs = ops.convert_to_numpy(layer(xs))
        self.assertAllInRange(xs, lower, upper)

    def test_constant_regions(self):
        xs = np.zeros((1, 64, 64, 3), dtype=np.float32)
        xs[:, :21, :, :] = 50
        xs[:, 21:42, :, :] = 100
        xs[:, 42:, :, :] = 200

        layer = layers.Equalization(value_range=(0, 255))
        equalized = ops.convert_to_numpy(layer(xs))

        self.assertTrue(len(np.unique(equalized)) >= 3)
        self.assertAllInRange(equalized, 0, 255)

    def test_grayscale_images(self):
        rng = np.random.default_rng(seed=42)
        xs_last = rng.uniform(low=0, high=255, size=(2, 64, 64, 1)).astype(
            np.float32
        )
        layer_last = layers.Equalization(
            value_range=(0, 255), data_format="channels_last"
        )
        equalized_last = ops.convert_to_numpy(layer_last(xs_last))
        self.assertEqual(equalized_last.shape[-1], 1)
        self.assertAllInRange(equalized_last, 0, 255)

        xs_first = rng.uniform(low=0, high=255, size=(2, 1, 64, 64)).astype(
            np.float32
        )
        layer_first = layers.Equalization(
            value_range=(0, 255), data_format="channels_first"
        )
        equalized_first = ops.convert_to_numpy(layer_first(xs_first))
        self.assertEqual(equalized_first.shape[1], 1)
        self.assertAllInRange(equalized_first, 0, 255)

    def test_single_color_image(self):
        xs_last = np.full((1, 64, 64, 3), 128, dtype=np.float32)
        layer_last = layers.Equalization(
            value_range=(0, 255), data_format="channels_last"
        )
        equalized_last = ops.convert_to_numpy(layer_last(xs_last))
        self.assertAllClose(equalized_last, np.full((1, 64, 64, 3), 128.0))

        xs_first = np.full((1, 3, 64, 64), 128, dtype=np.float32)
        layer_first = layers.Equalization(
            value_range=(0, 255), data_format="channels_first"
        )
        equalized_first = ops.convert_to_numpy(layer_first(xs_first))
        self.assertAllClose(equalized_first, np.full((1, 3, 64, 64), 128.0))

    def test_different_bin_sizes(self):
        rng = np.random.default_rng(seed=42)
        xs = rng.uniform(low=0, high=255, size=(1, 64, 64, 3)).astype(
            np.float32
        )
        bin_sizes = [16, 64, 128, 256]
        for bins in bin_sizes:
            layer = layers.Equalization(value_range=(0, 255), bins=bins)
            equalized = ops.convert_to_numpy(layer(xs))
            self.assertAllInRange(equalized, 0, 255)

    @parameterized.named_parameters(
        ("channels_last", "channels_last"), ("channels_first", "channels_first")
    )
    def test_images_in_a_batch_are_equalized_independently(self, data_format):
        rng = np.random.default_rng(seed=42)
        dark = rng.integers(0, 64, size=(1, 16, 16, 3)).astype(np.float32)
        bright = rng.integers(128, 256, size=(1, 16, 16, 3)).astype(np.float32)
        flat = np.full((1, 16, 16, 3), 128, dtype=np.float32)
        images = [dark, bright, flat]
        if data_format == "channels_first":
            images = [np.transpose(x, (0, 3, 1, 2)) for x in images]

        layer = layers.Equalization(
            value_range=(0, 255), data_format=data_format
        )
        batched = ops.convert_to_numpy(layer(np.concatenate(images)))
        one_at_a_time = np.concatenate(
            [ops.convert_to_numpy(layer(x)) for x in images]
        )

        self.assertAllClose(batched, one_at_a_time)
        # A single-color image is left unchanged even next to other images.
        self.assertAllClose(batched[2:], images[2])

    def test_tf_data_compatibility(self):
        layer = layers.Equalization(value_range=(0, 255))
        rng = np.random.default_rng(seed=42)
        input_data = rng.random((2, 8, 8, 3)) * 255
        ds = tf.data.Dataset.from_tensor_slices(input_data).batch(2).map(layer)
        for output in ds.take(1):
            output_array = output.numpy()
            self.assertAllInRange(output_array, 0, 255)
