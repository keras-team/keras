import numpy as np
from absl.testing import parameterized

from keras.src import backend
from keras.src import layers
from keras.src import testing
from keras.src.backend import config
from keras.src.utils.module_utils import tensorflow as tf


class RandomRotationTest(testing.TestCase):
    @parameterized.named_parameters(
        ("random_rotate_neg4", -0.4),
        ("random_rotate_neg2", -0.2),
        ("random_rotate_4", 0.4),
        ("random_rotate_2", 0.2),
        ("random_rotate_tuple", (-0.2, 0.4)),
    )
    def test_random_rotation_shapes(self, factor):
        self.run_layer_test(
            layers.RandomRotation,
            init_kwargs={
                "factor": factor,
            },
            input_shape=(2, 3, 4),
            expected_output_shape=(2, 3, 4),
            supports_masking=False,
            run_training_check=False,
        )

    def test_random_rotation_correctness(self):
        if config.image_data_format() == "channels_last":
            input_shape = (1, 5, 5, 1)
        else:
            input_shape = (1, 1, 5, 5)
        input_image = np.reshape(np.arange(0, 25), input_shape)
        layer = layers.RandomRotation(factor=(0.5, 0.5))
        actual_output = layer(input_image)
        expected_output = np.asarray(
            [
                [24, 23, 22, 21, 20],
                [19, 18, 17, 16, 15],
                [14, 13, 12, 11, 10],
                [9, 8, 7, 6, 5],
                [4, 3, 2, 1, 0],
            ]
        ).reshape(input_shape)

        self.assertAllClose(
            backend.ops.convert_to_tensor(expected_output),
            actual_output,
            atol=1e-5,
        )

    @parameterized.named_parameters(
        ("absolute", "xyxy", [2, 1, 4, 3], [4, 7, 6, 9]),
        ("relative", "rel_xyxy", [0.25, 0.1, 0.5, 0.3], [0.5, 0.7, 0.75, 0.9]),
    )
    def test_bounding_boxes_rotate_about_image_center(
        self, box_format, box, expected_box
    ):
        layer = layers.RandomRotation(
            factor=(0.5, 0.5),
            data_format="channels_last",
            bounding_box_format=box_format,
        )
        image = np.zeros((10, 8, 1), dtype="float32")
        image[1:3, 2:4, 0] = 1.0
        output = layer(
            {
                "images": image,
                "bounding_boxes": {
                    "boxes": np.array([box], dtype="float32"),
                    "labels": np.array([1]),
                },
            }
        )
        self.assertAllClose(output["images"], image[::-1, ::-1], atol=1e-5)
        self.assertAllClose(output["bounding_boxes"]["boxes"], [expected_box])
        self.assertAllClose(output["bounding_boxes"]["labels"], [1])

    def test_empty_bounding_boxes(self):
        layer = layers.RandomRotation(
            factor=(0.25, 0.25),
            data_format="channels_last",
            bounding_box_format="xyxy",
        )
        output = layer(
            {
                "images": np.zeros((2, 10, 8, 1), dtype="float32"),
                "bounding_boxes": {
                    "boxes": np.empty((2, 0, 4), dtype="float32"),
                    "labels": np.empty((2, 0), dtype="int32"),
                },
            }
        )
        self.assertEqual(
            tuple(output["bounding_boxes"]["boxes"].shape), (2, 0, 4)
        )
        self.assertEqual(
            tuple(output["bounding_boxes"]["labels"].shape), (2, 0)
        )

    def test_training_false(self):
        input_image = np.reshape(np.arange(0, 25), (1, 5, 5, 1))
        layer = layers.RandomRotation(factor=(0.5, 0.5))
        actual_output = layer(input_image, training=False)
        self.assertAllClose(actual_output, input_image)

    def test_tf_data_compatibility(self):
        if config.image_data_format() == "channels_last":
            input_shape = (1, 5, 5, 1)
        else:
            input_shape = (1, 1, 5, 5)
        input_image = np.reshape(np.arange(0, 25), input_shape)
        layer = layers.RandomRotation(factor=(0.5, 0.5))

        ds = tf.data.Dataset.from_tensor_slices(input_image).map(layer)
        expected_output = np.asarray(
            [
                [24, 23, 22, 21, 20],
                [19, 18, 17, 16, 15],
                [14, 13, 12, 11, 10],
                [9, 8, 7, 6, 5],
                [4, 3, 2, 1, 0],
            ]
        ).reshape(input_shape[1:])
        output = next(iter(ds)).numpy()
        self.assertAllClose(output, expected_output)
