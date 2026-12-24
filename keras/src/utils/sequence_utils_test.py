from absl.testing import parameterized

from keras.src import testing
from keras.src.utils import sequence_utils


class PadSequencesTest(testing.TestCase):
    def test_pad_sequences(self):
        a = [[1], [1, 2], [1, 2, 3]]

        # test padding
        b = sequence_utils.pad_sequences(a, maxlen=3, padding="pre")
        self.assertAllClose(b, [[0, 0, 1], [0, 1, 2], [1, 2, 3]])
        b = sequence_utils.pad_sequences(a, maxlen=3, padding="post")
        self.assertAllClose(b, [[1, 0, 0], [1, 2, 0], [1, 2, 3]])

        # test truncating
        b = sequence_utils.pad_sequences(a, maxlen=2, truncating="pre")
        self.assertAllClose(b, [[0, 1], [1, 2], [2, 3]])
        b = sequence_utils.pad_sequences(a, maxlen=2, truncating="post")
        self.assertAllClose(b, [[0, 1], [1, 2], [1, 2]])

        # test value
        b = sequence_utils.pad_sequences(a, maxlen=3, value=1)
        self.assertAllClose(b, [[1, 1, 1], [1, 1, 2], [1, 2, 3]])

    def test_pad_sequences_float(self):
        a = [[1.2], [1.2, 2.3], [1.2, 2.3, 3.4]]

        # test padding
        b = sequence_utils.pad_sequences(
            a, maxlen=3, padding="pre", dtype="float32"
        )
        self.assertAllClose(b, [[0, 0, 1.2], [0, 1.2, 2.3], [1.2, 2.3, 3.4]])
        b = sequence_utils.pad_sequences(
            a, maxlen=3, padding="post", dtype="float32"
        )
        self.assertAllClose(b, [[1.2, 0, 0], [1.2, 2.3, 0], [1.2, 2.3, 3.4]])

        # test truncating
        b = sequence_utils.pad_sequences(
            a, maxlen=2, truncating="pre", dtype="float32"
        )
        self.assertAllClose(b, [[0, 1.2], [1.2, 2.3], [2.3, 3.4]])
        b = sequence_utils.pad_sequences(
            a, maxlen=2, truncating="post", dtype="float32"
        )
        self.assertAllClose(b, [[0, 1.2], [1.2, 2.3], [1.2, 2.3]])

        # test value
        b = sequence_utils.pad_sequences(a, maxlen=3, value=1, dtype="float32")
        self.assertAllClose(b, [[1, 1, 1.2], [1, 1.2, 2.3], [1.2, 2.3, 3.4]])

    def test_pad_sequences_str(self):
        a = [["1"], ["1", "2"], ["1", "2", "3"]]

        # test padding
        b = sequence_utils.pad_sequences(
            a, maxlen=3, padding="pre", value="pad", dtype=object
        )
        self.assertAllEqual(
            b, [["pad", "pad", "1"], ["pad", "1", "2"], ["1", "2", "3"]]
        )
        b = sequence_utils.pad_sequences(
            a, maxlen=3, padding="post", value="pad", dtype="<U3"
        )
        self.assertAllEqual(
            b, [["1", "pad", "pad"], ["1", "2", "pad"], ["1", "2", "3"]]
        )

        # test truncating
        b = sequence_utils.pad_sequences(
            a, maxlen=2, truncating="pre", value="pad", dtype=object
        )
        self.assertAllEqual(b, [["pad", "1"], ["1", "2"], ["2", "3"]])
        b = sequence_utils.pad_sequences(
            a, maxlen=2, truncating="post", value="pad", dtype="<U3"
        )
        self.assertAllEqual(b, [["pad", "1"], ["1", "2"], ["1", "2"]])

        with self.assertRaisesRegex(
            ValueError, "`dtype` int32 is not compatible with "
        ):
            sequence_utils.pad_sequences(
                a, maxlen=2, truncating="post", value="pad"
            )

    def test_pad_sequences_vector(self):
        a = [[[1, 1]], [[2, 1], [2, 2]], [[3, 1], [3, 2], [3, 3]]]

        # test padding
        b = sequence_utils.pad_sequences(a, maxlen=3, padding="pre")
        self.assertAllClose(
            b,
            [
                [[0, 0], [0, 0], [1, 1]],
                [[0, 0], [2, 1], [2, 2]],
                [[3, 1], [3, 2], [3, 3]],
            ],
        )
        b = sequence_utils.pad_sequences(a, maxlen=3, padding="post")
        self.assertAllClose(
            b,
            [
                [[1, 1], [0, 0], [0, 0]],
                [[2, 1], [2, 2], [0, 0]],
                [[3, 1], [3, 2], [3, 3]],
            ],
        )

        # test truncating
        b = sequence_utils.pad_sequences(a, maxlen=2, truncating="pre")
        self.assertAllClose(
            b, [[[0, 0], [1, 1]], [[2, 1], [2, 2]], [[3, 2], [3, 3]]]
        )

        b = sequence_utils.pad_sequences(a, maxlen=2, truncating="post")
        self.assertAllClose(
            b, [[[0, 0], [1, 1]], [[2, 1], [2, 2]], [[3, 1], [3, 2]]]
        )

        # test value
        b = sequence_utils.pad_sequences(a, maxlen=3, value=1)
        self.assertAllClose(
            b,
            [
                [[1, 1], [1, 1], [1, 1]],
                [[1, 1], [2, 1], [2, 2]],
                [[3, 1], [3, 2], [3, 3]],
            ],
        )

    @parameterized.parameters(
        ("pre", "pre"),
        ("pre", "post"),
        ("post", "pre"),
        ("post", "post"),
    )
    def test_pad_sequences_maxlen_zero(self, truncating, padding):
        a = [[1, 2], [3]]
        b = sequence_utils.pad_sequences(
            a, maxlen=0, truncating=truncating, padding=padding
        )
        self.assertEqual(b.shape, (2, 0))
        self.assertEqual(b.dtype, "int32")

        vec = [[[1, 1]], [[2, 1], [2, 2]]]
        b = sequence_utils.pad_sequences(
            vec, maxlen=0, truncating=truncating, padding=padding
        )
        self.assertEqual(b.shape, (2, 0, 2))
        self.assertEqual(b.dtype, "int32")

    @parameterized.parameters(
        ("invalid", "pre", "Truncating type 'invalid' not understood."),
        ("pre", "invalid", "Padding type 'invalid' not understood."),
    )
    def test_pad_sequences_invalid_args(
        self, truncating, padding, error_pattern
    ):
        with self.assertRaisesRegex(
            ValueError,
            f"{error_pattern} Expected 'pre' or 'post'.",
        ):
            sequence_utils.pad_sequences(
                [[1, 2]], maxlen=0, truncating=truncating, padding=padding
            )
