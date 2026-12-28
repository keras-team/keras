import numpy as np
from absl.testing import parameterized

from keras.src import layers
from keras.src import testing
from keras.src.backend import config
from keras.src.utils.module_utils import tensorflow as tf


class RandomErasingTest(testing.TestCase):
    def test_layer(self):
        self.run_layer_test(
            layers.RandomErasing,
            init_kwargs={
                "factor": 1.0,
                "scale": 0.5,
                "fill_value": 0,
                "value_range": (0, 255),
                "seed": 1,
            },
            input_shape=(8, 3, 4, 3),
            supports_masking=False,
            expected_output_shape=(8, 3, 4, 3),
        )

    def test_random_erasing_inference(self):
        seed = 3481
        layer = layers.RandomErasing()

        np.random.seed(seed)
        inputs = np.random.randint(0, 255, size=(224, 224, 3))
        output = layer(inputs, training=False)
        self.assertAllClose(inputs, output)

    def test_random_erasing_no_op(self):
        seed = 3481
        layer = layers.RandomErasing(factor=0)

        np.random.seed(seed)
        inputs = np.random.randint(0, 255, size=(224, 224, 3))
        output = layer(inputs)
        self.assertAllClose(inputs, output)

        layer = layers.RandomErasing(scale=0)

        np.random.seed(seed)
        inputs = np.random.randint(0, 255, size=(224, 224, 3))
        output = layer(inputs)
        self.assertAllClose(inputs, output)

    def test_random_erasing_basic(self):
        data_format = config.image_data_format()
        if data_format == "channels_last":
            inputs = np.ones((2, 2, 1))
            expected_output = np.array([[[[0.0], [1.0]], [[1.0], [1.0]]]])

        else:
            inputs = np.ones((1, 2, 2))

            expected_output = np.array(
                [[[[0.0, 0.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]]]
            )

        layer = layers.RandomErasing(data_format=data_format)

        transformation = {
            "apply_erasing": np.asarray([True]),
            "batch_masks": np.asarray(
                [[[[True], [False]], [[False], [False]]]]
            ),
            "fill_value": 0,
        }

        output = layer.transform_images(inputs, transformation)

        print(output)

        self.assertAllClose(output, expected_output)

    @parameterized.product(
        data_format=("channels_first", "channels_last"), batched=(False, True)
    )
    def test_random_erasing_rgb_fill(self, data_format, batched):
        fill_value = [11, 22, 33]
        image_shape = (2, 4, 3)
        if batched:
            image_shape = (2,) + image_shape
        expected = np.broadcast_to(
            np.array(fill_value, dtype="float32"), image_shape
        )
        if data_format == "channels_first":
            expected = np.moveaxis(expected, -1, -3)

        layer = layers.RandomErasing(
            factor=(1.0, 1.0),
            scale=(1.0, 1.0),
            fill_value=fill_value,
            data_format=data_format,
            seed=42,
        )
        output = layer(np.zeros_like(expected), training=True)
        self.assertAllClose(output, expected)

    def test_tf_data_compatibility(self):
        data_format = config.image_data_format()
        if data_format == "channels_last":
            input_data = np.random.random((2, 8, 8, 3))
        else:
            input_data = np.random.random((2, 3, 8, 8))
        layer = layers.RandomErasing(data_format=data_format)

        ds = tf.data.Dataset.from_tensor_slices(input_data).batch(2).map(layer)
        for output in ds.take(1):
            output.numpy()
