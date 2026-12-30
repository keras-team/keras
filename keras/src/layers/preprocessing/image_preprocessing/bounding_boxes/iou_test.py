"""Tests for iou functions."""

import numpy as np

from keras.src import testing
from keras.src.layers.preprocessing.image_preprocessing.bounding_boxes import (
    iou as iou_lib,
)


class IoUTest(testing.TestCase):
    def test_compute_single_iou(self):
        bb1 = np.array([[100, 101, 200, 201]])
        bb1_off_by_1 = np.array([[101, 102, 201, 202]])
        # area of bb1 and bb1_off_by_1 are each 10000.
        # intersection area is 99*99=9801
        # iou=9801/(2*10000 - 9801)=0.96097656633
        self.assertAllClose(
            iou_lib.compute_iou(bb1, bb1_off_by_1, "yxyx")[0], [0.96097656633]
        )

    def test_compute_iou(self):
        bb1 = [100, 101, 200, 201]
        bb1_off_by_1_pred = [101, 102, 201, 202]
        iou_bb1_bb1_off = 0.96097656633
        top_left_bounding_box = [0, 2, 1, 3]
        far_away_box = [1300, 1400, 1500, 1401]
        another_far_away_pred = [1000, 1400, 1200, 1401]

        # Rows represent predictions, columns ground truths
        expected_result = np.array(
            [[iou_bb1_bb1_off, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
            dtype=np.float32,
        )

        sample_y_true = np.array([bb1, top_left_bounding_box, far_away_box])
        sample_y_pred = np.array(
            [bb1_off_by_1_pred, top_left_bounding_box, another_far_away_pred],
        )

        result = iou_lib.compute_iou(sample_y_true, sample_y_pred, "yxyx")
        self.assertAllClose(result, expected_result)

    def test_batched_compute_iou(self):
        bb1 = [100, 101, 200, 201]
        bb1_off_by_1_pred = [101, 102, 201, 202]
        iou_bb1_bb1_off = 0.96097656633
        top_left_bounding_box = [0, 2, 1, 3]
        far_away_box = [1300, 1400, 1500, 1401]
        another_far_away_pred = [1000, 1400, 1200, 1401]

        # Rows represent predictions, columns ground truths
        expected_result = np.array(
            [
                [[iou_bb1_bb1_off, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
                [[iou_bb1_bb1_off, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
            ],
        )

        sample_y_true = np.array(
            [
                [bb1, top_left_bounding_box, far_away_box],
                [bb1, top_left_bounding_box, far_away_box],
            ],
        )
        sample_y_pred = np.array(
            [
                [
                    bb1_off_by_1_pred,
                    top_left_bounding_box,
                    another_far_away_pred,
                ],
                [
                    bb1_off_by_1_pred,
                    top_left_bounding_box,
                    another_far_away_pred,
                ],
            ],
        )

        result = iou_lib.compute_iou(sample_y_true, sample_y_pred, "yxyx")
        self.assertAllClose(result, expected_result)

    def test_batched_boxes1_unbatched_boxes2(self):
        bb1 = [100, 101, 200, 201]
        bb1_off_by_1_pred = [101, 102, 201, 202]
        iou_bb1_bb1_off = 0.96097656633
        top_left_bounding_box = [0, 2, 1, 3]
        far_away_box = [1300, 1400, 1500, 1401]
        another_far_away_pred = [1000, 1400, 1200, 1401]

        # Rows represent predictions, columns ground truths
        expected_result = np.array(
            [
                [[iou_bb1_bb1_off, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
                [[iou_bb1_bb1_off, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
            ],
        )

        sample_y_true = np.array(
            [
                [bb1, top_left_bounding_box, far_away_box],
                [bb1, top_left_bounding_box, far_away_box],
            ],
        )
        sample_y_pred = np.array(
            [bb1_off_by_1_pred, top_left_bounding_box, another_far_away_pred],
        )

        result = iou_lib.compute_iou(sample_y_true, sample_y_pred, "yxyx")
        self.assertAllClose(result, expected_result)

    def test_unbatched_boxes1_batched_boxes2(self):
        bb1 = [100, 101, 200, 201]
        bb1_off_by_1_pred = [101, 102, 201, 202]
        iou_bb1_bb1_off = 0.96097656633
        top_left_bounding_box = [0, 2, 1, 3]
        far_away_box = [1300, 1400, 1500, 1401]
        another_far_away_pred = [1000, 1400, 1200, 1401]

        # Rows represent predictions, columns ground truths
        expected_result = np.array(
            [
                [[iou_bb1_bb1_off, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
                [[iou_bb1_bb1_off, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
            ],
        )

        sample_y_true = np.array(
            [
                [bb1, top_left_bounding_box, far_away_box],
            ],
        )
        sample_y_pred = np.array(
            [
                [
                    bb1_off_by_1_pred,
                    top_left_bounding_box,
                    another_far_away_pred,
                ],
                [
                    bb1_off_by_1_pred,
                    top_left_bounding_box,
                    another_far_away_pred,
                ],
            ],
        )

        result = iou_lib.compute_iou(sample_y_true, sample_y_pred, "yxyx")
        self.assertAllClose(result, expected_result)

    def test_masking_with_mixed_ranks(self):
        masked_box = [-1, -1, -1, -1]
        boxes1 = np.array([[100, 101, 200, 201], masked_box])
        boxes2 = np.array([[101, 102, 201, 202], [0, 2, 1, 3], masked_box])
        # Rows represent boxes1, columns boxes2
        expected_result = np.array(
            [[[0.96097656633, 0.0, -1.0], [-1.0, -1.0, -1.0]]]
        )

        for b1, b2 in (
            (boxes1[None], boxes2[None]),
            (boxes1[None], boxes2),
            (boxes1, boxes2[None]),
        ):
            result = iou_lib.compute_iou(b1, b2, "yxyx", use_masking=True)
            self.assertAllClose(result, expected_result)


class CIoUTest(testing.TestCase):
    def test_compute_single_ciou(self):
        bb1 = np.array([[100, 101, 200, 201]])
        bb2 = np.array([[101, 102, 201, 202]])
        self.assertAllClose(
            iou_lib.compute_ciou(bb1, bb2, "yxyx")[0], 0.96087853672
        )

    def test_compute_ciou(self):
        bb1 = np.array([100, 101, 200, 201])
        bb2 = np.array([150, 150, 250, 250])
        ciou_bb1_bb2 = 0.036492417

        # non overlapping case
        far_away_bb1 = np.array([1000, 1000, 1500, 1500])
        far_away_bb2 = np.array([2000, 2000, 2500, 2500])
        ciou_far_away_bb1_bb2 = -0.44444444435

        sample_y_true = np.array([bb1, far_away_bb1])
        sample_y_pred = np.array([bb2, far_away_bb2])

        result = iou_lib.compute_ciou(sample_y_true, sample_y_pred, "yxyx")
        self.assertAllClose(ciou_bb1_bb2, result[0])
        self.assertAllClose(ciou_far_away_bb1_bb2, result[1])

    def test_batched_compute_ciou(self):
        bb1 = np.array([100, 101, 200, 201])
        bb2 = np.array([150, 150, 250, 250])
        ciou_bb1_bb2 = 0.036492417

        # non overlapping case
        far_away_bb1 = np.array([1000, 1000, 1500, 1500])
        far_away_bb2 = np.array([2000, 2000, 2500, 2500])
        ciou_far_away_bb1_bb2 = -0.44444444435

        sample_y_true = np.array([[bb1, far_away_bb1], [bb1, far_away_bb1]])
        sample_y_pred = np.array([[bb2, far_away_bb2], [bb2, far_away_bb2]])

        result = iou_lib.compute_ciou(sample_y_true, sample_y_pred, "yxyx")
        self.assertAllClose(ciou_bb1_bb2, result[0][0])
        self.assertAllClose(ciou_bb1_bb2, result[1][0])
        self.assertAllClose(ciou_far_away_bb1_bb2, result[0][1])
        self.assertAllClose(ciou_far_away_bb1_bb2, result[1][1])

    def test_batched_boxes1_unbatched_boxes2(self):
        bb1 = np.array([100, 101, 200, 201])
        bb2 = np.array([150, 150, 250, 250])
        ciou_bb1_bb2 = 0.036492417

        # non overlapping case
        far_away_bb1 = np.array([1000, 1000, 1500, 1500])
        far_away_bb2 = np.array([2000, 2000, 2500, 2500])
        ciou_far_away_bb1_bb2 = -0.44444444435

        sample_y_true = np.array([[bb1, far_away_bb1], [bb1, far_away_bb1]])
        sample_y_pred = np.array([bb2, far_away_bb2])

        result = iou_lib.compute_ciou(sample_y_true, sample_y_pred, "yxyx")
        self.assertAllClose(ciou_bb1_bb2, result[0][0])
        self.assertAllClose(ciou_bb1_bb2, result[1][0])
        self.assertAllClose(ciou_far_away_bb1_bb2, result[0][1])
        self.assertAllClose(ciou_far_away_bb1_bb2, result[1][1])

    def test_unbatched_boxes1_batched_boxes2(self):
        bb1 = np.array([100, 101, 200, 201])
        bb2 = np.array([150, 150, 250, 250])
        ciou_bb1_bb2 = 0.036492417

        # non overlapping case
        far_away_bb1 = np.array([1000, 1000, 1500, 1500])
        far_away_bb2 = np.array([2000, 2000, 2500, 2500])
        ciou_far_away_bb1_bb2 = -0.44444444435

        sample_y_true = np.array([bb1, far_away_bb1])
        sample_y_pred = np.array([[bb2, far_away_bb2], [bb2, far_away_bb2]])

        result = iou_lib.compute_ciou(sample_y_true, sample_y_pred, "yxyx")
        self.assertAllClose(ciou_bb1_bb2, result[0][0])
        self.assertAllClose(ciou_bb1_bb2, result[1][0])
        self.assertAllClose(ciou_far_away_bb1_bb2, result[0][1])
        self.assertAllClose(ciou_far_away_bb1_bb2, result[1][1])

    def test_compute_ciou_relative_format(self):
        image_shape = (400, 500, 3)
        scale = np.array([400, 500, 400, 500], dtype="float32")
        bb1 = np.array([[100, 101, 200, 201]], dtype="float32")
        bb2 = np.array([[150, 150, 250, 250]], dtype="float32")

        result = iou_lib.compute_ciou(
            bb1 / scale, bb2 / scale, "rel_yxyx", image_shape=image_shape
        )
        self.assertAllClose(result, [0.036492417])

        with self.assertRaisesRegex(ValueError, "`image_shape` argument must"):
            iou_lib.compute_ciou(bb1 / scale, bb2 / scale, "rel_yxyx")
