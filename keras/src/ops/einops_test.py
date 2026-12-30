import numpy as np

from keras.src import layers
from keras.src import models
from keras.src import ops
from keras.src import random
from keras.src import testing
from keras.src.backend.common import KerasTensor
from keras.src.models.model import model_from_json
from keras.src.ops.einops import Rearrange
from keras.src.ops.einops import rearrange
from keras.src.testing.op_test_case import OpTest


def _ref_rearrange(x, pattern, **axes_lengths):
    if pattern == "b h w c -> b c h w":
        return np.transpose(x, (0, 3, 1, 2))
    if pattern == "b (h1 h) w c -> (b h1) h w c":
        b, _, w, c = x.shape
        h1 = axes_lengths["h1"]
        h = x.shape[1] // h1
        return x.reshape((b, h1, h, w, c)).reshape((b * h1, h, w, c))
    if pattern == "(h) c -> h c":
        return x
    if pattern == "b (h h1) (w w1) c -> b h w (c h1 w1)":
        b, H, W, c = x.shape
        h1 = axes_lengths["h1"]
        w1 = axes_lengths["w1"]
        h = H // h1
        w = W // w1
        return (
            x.reshape((b, h, h1, w, w1, c))
            .transpose((0, 1, 3, 5, 2, 4))
            .reshape((b, h, w, c * h1 * w1))
        )
    raise ValueError(f"Unhandled test pattern: {pattern}")


class RearrangeOpTest(OpTest):
    op = rearrange
    reference_fn = _ref_rearrange
    cases = {
        "transpose": (
            (
                np.arange(24, dtype="float32").reshape((2, 3, 2, 2)),
                "b h w c -> b c h w",
            ),
            {},
        ),
        "split_and_merge": (
            (
                np.arange(48, dtype="float32").reshape((2, 4, 2, 3)),
                "b (h1 h) w c -> (b h1) h w c",
            ),
            {"h1": 2},
        ),
        "single_axis_group": (
            (np.arange(12, dtype="float32").reshape((3, 4)), "(h) c -> h c"),
            {},
        ),
        "space_to_depth": (
            (
                np.arange(48, dtype="float32").reshape((1, 4, 4, 3)),
                "b (h h1) (w w1) c -> b h w (c h1 w1)",
            ),
            {"h1": 2, "w1": 2},
        ),
    }


class RearrangeTest(testing.TestCase):
    def test_basic_rearrangement_symbolic(self):
        x = KerasTensor((2, 3, 4))
        y = rearrange(x, "b c h -> b h c")
        self.assertIsInstance(y, KerasTensor)
        self.assertEqual(y.shape, (2, 4, 3))

    def test_basic_rearrangement(self):
        x = random.uniform((2, 3, 4))
        y = rearrange(x, "b c h -> b h c")
        self.assertEqual(y.shape, (2, 4, 3))
        self.assertTrue(ops.all(ops.equal(y, ops.transpose(x, (0, 2, 1)))))

    def test_output_composition(self):
        x = random.uniform((2, 4, 4, 3))
        y = rearrange(x, "b h w c -> (b h) w c")
        target_shape = (8, 4, 3)
        self.assertEqual(y.shape, target_shape)
        self.assertTrue(ops.all(ops.equal(y, ops.reshape(x, (8, 4, 3)))))

    def test_basic_decomposition_and_rearrangement_symbolic(self):
        x = KerasTensor((6, 8))
        y = rearrange(x, "(h w) c -> h w c", h=2, w=3)
        self.assertIsInstance(y, KerasTensor)
        self.assertEqual(y.shape, (2, 3, 8))

    def test_basic_decomposition_and_rearrangement(self):
        x = random.uniform((6, 8))
        y = rearrange(x, "(h w) c -> h w c", h=2, w=3)
        self.assertEqual(y.shape, (2, 3, 8))

    def test_unchanged_shape(self):
        x = ops.ones([2, 3, 4])
        y = rearrange(x, "b h c -> b h c")
        self.assertTrue(ops.all(ops.equal(y, x)))
        self.assertEqual(x.shape, y.shape)

    def test_unchanged_shape_symbolic(self):
        x = KerasTensor((2, 3, 4))
        y = rearrange(x, "b h c -> b h c")
        self.assertEqual(x.shape, y.shape)

    def test_dynamic_shape_symbolic(self):
        x = KerasTensor((None, 4, 4, 3))

        y_transpose = rearrange(x, "b h w c -> b c h w")
        self.assertEqual(y_transpose.shape, (None, 3, 4, 4))

        y_merge = rearrange(x, "b h w c -> (b h) w c")
        self.assertEqual(y_merge.shape, (None, 4, 3))

        y_split = rearrange(x, "(b1 b2) h w c -> b1 b2 h w c", b1=2)
        self.assertEqual(y_split.shape, (2, None, 4, 4, 3))

        x_multi_none = KerasTensor((None, None, 4, 3))
        y_multi_none = rearrange(x_multi_none, "b h w c -> b (h w) c")
        self.assertEqual(y_multi_none.shape, (None, None, 3))

        y_narrowed = rearrange(KerasTensor((None, 3)), "a b -> b a", a=2)
        self.assertEqual(y_narrowed.shape, (3, 2))

    def test_single_axis_in_parens(self):
        x = np.arange(48).reshape((6, 8))
        y = rearrange(x, "(h) c -> h c")
        self.assertEqual(y.shape, (6, 8))
        self.assertAllClose(y, x)
        self.assertEqual(rearrange(x, "h(c) -> h c").shape, (6, 8))
        self.assertEqual(rearrange(x, "(h)c -> h c").shape, (6, 8))

    def test_scalar_and_empty_dimensions(self):
        scalar = ops.array(5.0)
        y_scalar = rearrange(scalar, " -> ")
        self.assertEqual(y_scalar.shape, ())
        self.assertAllClose(y_scalar, 5.0)

        empty = np.zeros((0, 4, 3), dtype="float32")
        self.assertEqual(rearrange(empty, "b h c -> (b h) c").shape, (0, 3))
        self.assertEqual(
            rearrange(empty, "(b1 b2) h c -> b1 b2 h c", b1=2).shape,
            (2, 0, 4, 3),
        )
        self.assertEqual(
            rearrange(empty, "(b1 b2) h c -> b1 b2 h c", b1=0, b2=3).shape,
            (0, 3, 4, 3),
        )

    def test_whitespace_in_pattern(self):
        x = np.arange(48, dtype="float32").reshape((2, 6, 4))
        y = rearrange(x, "  b   ( h1   h2 )   c  ->  ( b  h1 )  h2  c  ", h1=2)
        self.assertEqual(y.shape, (4, 3, 4))
        self.assertAllClose(y, x.reshape((4, 3, 4)))

    def test_python_list_input(self):
        x = [[1, 2, 3], [4, 5, 6]]
        y = rearrange(x, "h w -> w h")
        self.assertEqual(y.shape, (3, 2))
        self.assertAllClose(y, [[1, 4], [2, 5], [3, 6]])

    def test_functional_model_dynamic_batch(self):
        inputs = layers.Input(shape=(4, 4, 3))
        outputs = rearrange(inputs, "b (h1 h) w c -> (b h1) h w c", h1=2)
        model = models.Model(inputs, outputs)

        revived = model_from_json(model.to_json())
        self.assertEqual(revived.to_json(), model.to_json())

        x1 = np.random.random((2, 4, 4, 3)).astype("float32")
        x2 = np.random.random((5, 4, 4, 3)).astype("float32")
        self.assertEqual(model(x1).shape, (4, 2, 4, 3))
        self.assertEqual(model(x2).shape, (10, 2, 4, 3))
        self.assertAllClose(revived(x2), model(x2))

        direct = Rearrange()(x1, "b (h1 h) w c -> (b h1) h w c", h1=2)
        self.assertAllClose(direct, model(x1))

    def test_invalid_inputs(self):
        x = np.ones((6, 8))
        with self.assertRaisesRegex(TypeError, "Expected `pattern` to be"):
            rearrange(x, 123)
        with self.assertRaisesRegex(ValueError, "Invalid rearrange pattern"):
            rearrange(x, "h c")
        with self.assertRaisesRegex(ValueError, "unbalanced parentheses"):
            rearrange(x, "(h c -> h c")
        with self.assertRaisesRegex(ValueError, "invalid axis group"):
            rearrange(x, "() c -> c")
        with self.assertRaisesRegex(ValueError, "duplicate axis names"):
            rearrange(x, "a a -> a")
        with self.assertRaisesRegex(ValueError, "duplicate axis names"):
            rearrange(x, "a b -> a a")
        with self.assertRaisesRegex(ValueError, "not present in input"):
            rearrange(x, "a b -> a z")
        with self.assertRaisesRegex(ValueError, "missing from output"):
            rearrange(x, "a b -> b")
        with self.assertRaisesRegex(ValueError, "do not match input rank"):
            rearrange(x, "a b c -> c b a")
        with self.assertRaisesRegex(ValueError, "at most one axis in group"):
            rearrange(x, "(h1 h2) c -> h1 h2 c")
        with self.assertRaisesRegex(ValueError, "Cannot split axis"):
            rearrange(x, "(h1 h2) c -> h1 h2 c", h1=4)
        with self.assertRaisesRegex(ValueError, "Cannot split axis"):
            rearrange(KerasTensor((6, 8)), "(h1 h2) c -> h1 h2 c", h1=2, h2=2)
        with self.assertRaisesRegex(ValueError, "Cannot split axis"):
            rearrange(KerasTensor((None, 8)), "(h1 h2) c -> h1 h2 c", h1=0)
        with self.assertRaisesRegex(TypeError, "to be an integer"):
            rearrange(x, "(h1 h2) c -> h1 h2 c", h1=1.5)
        with self.assertRaisesRegex(TypeError, "to be an integer"):
            rearrange(x, "(h1 h2) c -> h1 h2 c", h1=True)
        with self.assertRaisesRegex(ValueError, "integer >= 0"):
            rearrange(x, "(h1 h2) c -> h1 h2 c", h1=-2)
        with self.assertRaisesRegex(ValueError, "not used in input pattern"):
            rearrange(x, "a b -> b a", unused=5)
        with self.assertRaisesRegex(ValueError, "Shape mismatch for axis"):
            rearrange(x, "a b -> b a", a=99)
