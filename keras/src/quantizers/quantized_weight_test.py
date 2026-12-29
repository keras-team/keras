import numpy as np
import pytest
from absl.testing import parameterized

from keras.src import backend
from keras.src import dtype_policies
from keras.src import layers
from keras.src import models
from keras.src import ops
from keras.src import testing
from keras.src.backend import config
from keras.src.backend.common import AutocastScope
from keras.src.quantizers import packing
from keras.src.quantizers import strategy_registry
from keras.src.quantizers.modes.int4 import Int4Strategy
from keras.src.quantizers.modes.int8 import Int8Strategy
from keras.src.quantizers.quantization_config import Int4QuantizationConfig
from keras.src.quantizers.quantization_config import Int8QuantizationConfig
from keras.src.quantizers.quantized_weight import Int2Quads
from keras.src.quantizers.quantized_weight import Int4Pairs
from keras.src.quantizers.quantized_weight import NoPack
from keras.src.quantizers.quantized_weight import QuantizedWeight
from keras.src.quantizers.quantized_weight import TernaryTrits
from keras.src.quantizers.quantized_weight import WeightScheme

DIVISOR = WeightScheme(code_range=(-127, 127), scale_form="divisor")
MULTIPLIER = WeightScheme(code_range=(-127, 127), scale_form="multiplier")
GROUPED = WeightScheme(
    code_range=(0, 15),
    scale_form="multiplier",
    has_zero_point=True,
    group_size=2,
)


def _grouped_view(**kwargs):
    # Two groups of two rows; group 1 has a non-zero zero point.
    return QuantizedWeight(
        codes=np.array([[1, 2], [3, 4], [5, 6], [7, 8]], "uint8"),
        scale=np.array([[1.0, 0.5], [2.0, 0.25]], "float32"),
        layout=NoPack(),
        scheme=GROUPED,
        shape=(4, 2),
        axis=0,
        zero_point=np.array([[0, 0], [1, 2]], "uint8"),
        g_idx=np.array([0, 0, 1, 1], "float32"),
        **kwargs,
    )


class WeightSchemeTest(testing.TestCase):
    def test_scale_form_is_required_and_validated(self):
        with self.assertRaises(TypeError):
            WeightScheme(code_range=(-8, 7))
        with self.assertRaisesRegex(ValueError, "scale_form"):
            WeightScheme(code_range=(-8, 7), scale_form="reciprocal")

    def test_grouped_scheme_needs_a_multiplier_and_a_zero_point(self):
        # The grouped dequantization multiplies by the scale and subtracts
        # the zero point.
        for scale_form, has_zero_point in (
            ("divisor", True),
            ("multiplier", False),
        ):
            with self.assertRaisesRegex(ValueError, "grouped scheme"):
                WeightScheme(
                    code_range=(0, 15),
                    scale_form=scale_form,
                    has_zero_point=has_zero_point,
                    group_size=4,
                )


class PackLayoutTest(testing.TestCase):
    @parameterized.named_parameters(
        ("int4_axis0", Int4Pairs, packing.pack_int4, 0, (-8, 7), "int8"),
        ("int4_axis1", Int4Pairs, packing.pack_int4, 1, (-8, 7), "int8"),
        ("int4_uint8", Int4Pairs, packing.pack_int4, 0, (0, 15), "uint8"),
        ("int2_axis0", Int2Quads, packing.pack_int2, 0, (-2, 1), "int8"),
        ("int2_uint8", Int2Quads, packing.pack_int2, 1, (0, 3), "uint8"),
    )
    def test_unpack_inverts_the_pack_function(
        self, layout_cls, pack, axis, value_range, dtype
    ):
        rng = np.random.default_rng(0)
        # Odd lengths exercise the padding on every axis.
        codes = rng.integers(value_range[0], value_range[1] + 1, (5, 7))
        codes = codes.astype(dtype)
        packed, _, _ = pack(codes, axis=axis, dtype=dtype)
        layout = layout_cls(axis=axis, orig_len=codes.shape[axis])
        self.assertEqual(
            packed.shape[axis], layout.packed_length(codes.shape[axis])
        )
        self.assertEqual(layout.unpacked_shape(packed.shape), codes.shape)
        self.assertAllClose(layout.unpack(packed), codes)

    def test_ternary_round_trip(self):
        rng = np.random.default_rng(0)
        codes = rng.integers(-1, 2, (11, 3)).astype("int8")
        packed, _, _ = packing.pack_ternary(codes, axis=0)
        layout = TernaryTrits(axis=0, orig_len=11)
        self.assertEqual(tuple(packed.shape), (3, 3))
        self.assertEqual(layout.packed_length(11), 3)
        self.assertAllClose(layout.unpack(packed), codes)

    def test_ternary_pack_inverts_unpack(self):
        rng = np.random.default_rng(0)
        codes = rng.integers(-1, 2, (3, 11)).astype("int8")
        layout = TernaryTrits(axis=-1, orig_len=11)
        packed = layout.pack(codes)
        expected, _, _ = packing.pack_ternary(codes, axis=-1)
        self.assertAllEqual(packed, expected)
        self.assertAllEqual(layout.unpack(packed), codes)


class QuantizedWeightTest(testing.TestCase):
    def test_validates_variables_against_scheme(self):
        codes = np.zeros((4, 2), "int8")
        scale = np.ones((2,), "float32")
        with self.assertRaisesRegex(ValueError, "zero_point"):
            QuantizedWeight(
                codes=codes,
                scale=scale,
                layout=NoPack(),
                scheme=DIVISOR,
                shape=(4, 2),
                axis=0,
                zero_point=np.zeros((2,), "int8"),
            )
        with self.assertRaisesRegex(ValueError, "g_idx"):
            QuantizedWeight(
                codes=codes,
                scale=scale,
                layout=NoPack(),
                scheme=GROUPED,
                shape=(4, 2),
                axis=0,
                zero_point=np.zeros((2,), "int8"),
            )
        with self.assertRaisesRegex(ValueError, "align_scale"):
            QuantizedWeight(
                codes=codes,
                scale=scale,
                layout=NoPack(),
                scheme=DIVISOR,
                shape=(4, 2),
                axis=0,
                align_scale=ops.transpose,
            )

    def test_grouped_view_needs_one_integer_axis(self):
        # `g_idx` maps the positions along one axis to their groups.
        view = _grouped_view()
        for axis in (None, (0,)):
            with self.assertRaisesRegex(ValueError, "axis"):
                QuantizedWeight(
                    codes=view.codes,
                    scale=view.scale,
                    layout=NoPack(),
                    scheme=GROUPED,
                    shape=(4, 2),
                    axis=axis,
                    zero_point=view.zero_point,
                    g_idx=view.g_idx,
                )

    def test_input_scales_need_one_integer_axis(self):
        # `input_scales` has one entry per position along one axis.
        for axis in (None, (0,)):
            with self.assertRaisesRegex(ValueError, "input_scales"):
                QuantizedWeight(
                    codes=np.zeros((4, 2), "int8"),
                    scale=np.ones((2,), "float32"),
                    layout=NoPack(),
                    scheme=DIVISOR,
                    shape=(4, 2),
                    axis=axis,
                    input_scales=np.ones((4,), "float32"),
                )

    @parameterized.named_parameters(
        ("shared_along_rows", 0, [[1.0, 1.0], [3.0, 2.0]]),
        ("shared_along_columns", -1, [[1.0, 2.0], [1.5, 2.0]]),
    )
    def test_divisor_scale(self, axis, expected):
        # Scale `[2, 4]`: along rows it divides each column, along columns
        # each row.
        view = QuantizedWeight(
            codes=np.array([[2, 4], [6, 8]], "int8"),
            scale=np.array([2.0, 4.0], "float32"),
            layout=NoPack(),
            scheme=DIVISOR,
            shape=(2, 2),
            axis=axis,
        )
        self.assertAllClose(view.dequantize("float32"), expected)

    @parameterized.named_parameters(
        ("divisor", "divisor", [[-0.5, 0.0, 0.5]]),
        ("multiplier", "multiplier", [[-2.0, 0.0, 2.0]]),
    )
    def test_scalar_scale(self, scale_form, expected):
        view = QuantizedWeight(
            codes=np.array([[-1, 0, 1]], "int8"),
            scale=np.float32(2.0),
            layout=NoPack(),
            scheme=WeightScheme(code_range=(-1, 1), scale_form=scale_form),
            shape=(1, 3),
        )
        self.assertAllClose(view.dequantize("float32"), expected)

    def test_align_scale_lays_out_a_stored_scale(self):
        # Stored as a column; the layer's rule turns it into a row.
        view = QuantizedWeight(
            codes=np.array([[2, 4, 6], [8, 10, 12]], "int8"),
            scale=np.array([[2.0], [4.0], [6.0]], "float32"),
            layout=NoPack(),
            scheme=DIVISOR,
            shape=(2, 3),
            align_scale=ops.transpose,
        )
        self.assertAllClose(
            view.dequantize("float32"), [[1.0, 1.0, 1.0], [4.0, 2.5, 2.0]]
        )

    def test_grouped_multiplier_scale(self):
        # `(code - zero_point) * scale`, with the group of each row.
        self.assertAllClose(
            _grouped_view().dequantize("float32"),
            [[1.0, 1.0], [3.0, 2.0], [8.0, 1.0], [12.0, 1.5]],
        )

    def test_input_scales_divide_each_position_along_axis(self):
        view = _grouped_view(
            input_scales=np.array([1.0, 2.0, 4.0, 8.0], "float32")
        )
        self.assertAllClose(
            view.dequantize("float32"),
            [[1.0, 1.0], [1.5, 1.0], [2.0, 0.25], [1.5, 0.1875]],
        )

    @parameterized.product(
        case=(
            "divisor",
            "scalar",
            "scalar_multiplier",
            "align_scale",
            "grouped",
            "input_scales",
        ),
        dtype=("float32", "bfloat16", "float16"),
    )
    def test_dequantize_returns_the_requested_dtype(self, case, dtype):
        # The stored scales are float32, as under a mixed precision policy.
        codes = np.array([[2, 4], [6, 8], [1, 3], [5, 7]], "int8")
        if case == "grouped":
            view = _grouped_view()
        elif case == "input_scales":
            view = _grouped_view(input_scales=np.ones((4,), "float32"))
        else:
            view = QuantizedWeight(
                codes=codes,
                scale={
                    "divisor": np.ones((2,), "float32"),
                    "scalar": np.float32(2.0),
                    "scalar_multiplier": np.float32(2.0),
                    "align_scale": np.ones((2, 1), "float32"),
                }[case],
                layout=NoPack(),
                scheme=MULTIPLIER if case == "scalar_multiplier" else DIVISOR,
                shape=(4, 2),
                axis=0 if case == "divisor" else None,
                align_scale=ops.transpose if case == "align_scale" else None,
            )
        self.assertDType(view.dequantize(dtype), dtype)

    def test_shape_restores_an_nd_weight(self):
        view = QuantizedWeight(
            codes=np.arange(12, dtype="int8").reshape(4, 3),
            scale=np.ones((3,), "float32"),
            layout=NoPack(),
            scheme=DIVISOR,
            shape=(2, 2, 3),
            axis=0,
        )
        self.assertEqual(tuple(view.unpack().shape), (2, 2, 3))
        self.assertEqual(tuple(view.dequantize("float32").shape), (2, 2, 3))
        self.assertIn("shape=(2, 2, 3)", repr(view))

    def test_permutation_restores_the_weight_axes(self):
        # The codes are the weight transposed by `permutation`, flattened.
        weight = np.arange(24, dtype="float32").reshape(2, 3, 4)
        codes = np.transpose(weight, (1, 0, 2)).reshape(3, 8).astype("int8")
        view = QuantizedWeight(
            codes=codes,
            scale=np.float32(1.0),
            layout=NoPack(),
            scheme=DIVISOR,
            shape=(2, 3, 4),
            permutation=(1, 0, 2),
        )
        self.assertAllEqual(view.unpack(), weight)
        self.assertAllClose(view.dequantize("float32"), weight)

    def test_merge_delta_with_zero_delta_is_identity(self):
        # The calibration modes' view at its most involved: packed 4-bit
        # codes, an activation-order group index, AWQ input scales and an
        # einsum permutation. A zero delta keeps the packed codes unchanged
        # and `step_size` matches incrementing a code by 1.
        rng = np.random.default_rng(0)
        codes = rng.integers(0, 16, (3, 8)).astype("uint8")
        packed, _, _ = packing.pack_int4(codes, axis=-1, dtype="uint8")
        view = QuantizedWeight(
            codes=packed,
            scale=rng.uniform(0.025, 0.25, (2, 8)).astype("float32"),
            layout=Int4Pairs(axis=-1, orig_len=8),
            scheme=GROUPED,
            shape=(2, 3, 4),
            axis=0,
            permutation=(1, 0, 2),
            zero_point=rng.integers(0, 16, (2, 8)).astype("uint8"),
            g_idx=np.array([1, 0, 1], "float32"),
            input_scales=np.array([0.5, 1.0, 2.0], "float32"),
        )
        updated, clipped_fraction, retained_fraction = view.merge_delta(
            np.zeros((2, 3, 4), "float32")
        )
        self.assertAllEqual(updated, packed)
        self.assertEqual(clipped_fraction, 0.0)
        self.assertEqual(retained_fraction, 1.0)

        bumped = np.array(codes, copy=True)
        bumped[0, 0] = (bumped[0, 0] + 1) % 16
        sign = 1.0 if bumped[0, 0] > codes[0, 0] else -15.0
        bumped_packed, _, _ = packing.pack_int4(bumped, axis=-1, dtype="uint8")
        bumped_view = view.with_tensors(
            (bumped_packed,) + view.read_tensors()[1:]
        )
        actual_step = ops.convert_to_numpy(
            bumped_view.dequantize("float32") - view.dequantize("float32")
        )
        expected_step = ops.convert_to_numpy(view.step_size())
        self.assertAllClose(actual_step[0, 0, 0], sign * expected_step[0, 0, 0])

    def test_merge_delta_clips_to_code_range(self):
        view = _grouped_view()
        # Group 0 has scale [1.0, 0.5]; group 1 has scale [2.0, 0.25].
        # Adding +100.0 pushes every entry above the max code 15; adding -100.0
        # pushes below 0.
        delta = np.array(
            [[100.0, 0.0], [100.0, 1.0], [-100.0, 0.5], [2.0, 100.0]],
            "float32",
        )
        packed, clipped_fraction, retained_fraction = view.merge_delta(delta)
        self.assertAllEqual(
            packed,
            np.array([[15, 2], [15, 6], [0, 8], [8, 15]], "uint8"),
        )
        self.assertAlmostEqual(clipped_fraction, 4 / 8)
        self.assertLess(retained_fraction, 0.2)

    def test_merge_delta_handles_zero_scale(self):
        # A zero scale entry (possible under float16 storage or external
        # checkpoints) must not produce NaN for zero or nonzero deltas.
        view = QuantizedWeight(
            codes=np.array([[1, 2], [3, 4], [5, 6], [7, 8]], "uint8"),
            scale=np.array([[0.0, 0.5], [2.0, 0.25]], "float32"),
            layout=NoPack(),
            scheme=GROUPED,
            shape=(4, 2),
            axis=0,
            zero_point=np.array([[0, 0], [1, 2]], "uint8"),
            g_idx=np.array([0, 0, 1, 1], "float32"),
        )
        packed_zero, clipped_zero, retained_zero = view.merge_delta(
            np.zeros((4, 2), "float32")
        )
        self.assertAllEqual(packed_zero, view.codes)
        self.assertEqual(clipped_zero, 0.0)
        self.assertEqual(retained_zero, 1.0)

        delta = np.array(
            [[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0], [0.0, 0.0]], "float32"
        )
        packed, clipped_fraction, retained_fraction = view.merge_delta(delta)
        self.assertAllEqual(
            packed,
            np.array([[15, 2], [0, 4], [5, 6], [7, 8]], "uint8"),
        )
        self.assertAlmostEqual(clipped_fraction, 2 / 8)
        self.assertEqual(retained_fraction, 0.0)

    @parameterized.named_parameters(
        (
            "multiplier",
            MULTIPLIER,
            np.array([[0.5, 2.0], [0.5, 2.0]], "float32"),
        ),
        ("divisor", DIVISOR, np.array([[2.0, 0.5], [2.0, 0.5]], "float32")),
    )
    def test_step_size_and_merge_delta_for_ungrouped_schemes(
        self, scheme, expected_step
    ):
        view = QuantizedWeight(
            codes=np.array([[1, -2], [3, 4]], "int8"),
            scale=np.array([0.5, 2.0], "float32"),
            layout=NoPack(),
            scheme=scheme,
            shape=(2, 2),
            axis=0,
        )
        self.assertAllClose(view.step_size(), expected_step)
        delta = expected_step * np.array([[2.0, -1.0], [1.0, 3.0]], "float32")
        packed, clipped_fraction, retained_fraction = view.merge_delta(delta)
        self.assertAllEqual(
            packed,
            np.array([[3, -3], [4, 7]], "int8"),
        )
        self.assertEqual(clipped_fraction, 0.0)
        self.assertAlmostEqual(retained_fraction, 1.0)

    def test_with_tensors_takes_read_tensors_in_order(self):
        view = _grouped_view(
            input_scales=np.array([1.0, 2.0, 4.0, 8.0], "float32")
        )
        tensors = view.read_tensors()
        self.assertEqual(len(tensors), 5)
        for tensor, stored in zip(
            tensors,
            (
                view.codes,
                view.scale,
                view.zero_point,
                view.g_idx,
                view.input_scales,
            ),
        ):
            self.assertAllEqual(tensor, stored)
        rebuilt = view.with_tensors(tensors)
        names = ("codes", "scale", "zero_point", "g_idx", "input_scales")
        for name, tensor in zip(names, tensors):
            self.assertIs(getattr(rebuilt, name), tensor)
        self.assertEqual(repr(rebuilt), repr(view))
        self.assertAllEqual(
            rebuilt.dequantize("float32"), view.dequantize("float32")
        )
        with self.assertRaises(ValueError):
            view.with_tensors(tensors[:4])

    def test_read_tensors_reads_variables_in_the_autocast_scope(self):
        # A forward pass reads the tensors it hands to a custom gradient
        # inside the autocast scope, where a float variable reads as the
        # compute dtype.
        view = QuantizedWeight(
            codes=backend.Variable(
                np.ones((4, 2)), dtype="int8", trainable=False
            ),
            scale=backend.Variable(
                np.ones((2,)), dtype="float32", trainable=False
            ),
            layout=NoPack(),
            scheme=DIVISOR,
            shape=(4, 2),
            axis=0,
        )
        with AutocastScope("bfloat16"):
            codes, scale = view.read_tensors()
        self.assertDType(codes, "int8")
        self.assertDType(scale, "bfloat16")
        self.assertNotIsInstance(scale, backend.Variable)


def _quantized(layer, build_shape, mode, config=None):
    """Builds `layer`, sets its weight in `[-1, 1]` and quantizes it."""
    layer.build(build_shape)
    if isinstance(layer, layers.Embedding):
        weight = layer._embeddings
    else:
        weight = layer._kernel
    rng = np.random.default_rng(0)
    reference = rng.uniform(-1, 1, tuple(weight.shape)).astype("float32")
    weight.assign(reference)
    layer.quantize(mode, config=config)
    return layer, reference


class LayerViewTest(testing.TestCase):
    """The view each mode builds reads the layer's stored variables."""

    @parameterized.named_parameters(
        # Half the largest code step of a kernel in `[-1, 1]`.
        ("dense_int8", "dense", "int8", -1, 0.5 / 127),
        ("dense_int4_per_channel", "dense", "int4", -1, 0.5 / 7),
        ("dense_int4_grouped", "dense", "int4", 4, 1 / 15),
        ("einsum_int8", "einsum", "int8", -1, 0.5 / 127),
        ("einsum_int4_grouped", "einsum", "int4", 2, 1 / 15),
        ("embedding_int8", "embedding", "int8", -1, 0.5 / 127),
        ("embedding_int4_per_channel", "embedding", "int4", -1, 0.5 / 7),
        ("embedding_int4_grouped", "embedding", "int4", 2, 1 / 15),
    )
    def test_dequantize_reconstructs_the_float_weight(
        self, kind, mode, block_size, atol
    ):
        if kind == "dense":
            layer, build_shape = layers.Dense(5), (None, 7)
        elif kind == "einsum":
            layer = layers.EinsumDense(
                "btd,dnh->btnh", output_shape=(None, 2, 3), bias_axes=None
            )
            build_shape = (None, 4, 6)
        else:
            layer, build_shape = layers.Embedding(9, 4), None
        config = None
        if mode == "int4":
            config = Int4QuantizationConfig(block_size=block_size)
        layer, reference = _quantized(layer, build_shape, mode, config)
        weight = layer._quantized_weight().dequantize("float32")
        self.assertEqual(tuple(weight.shape), reference.shape)
        self.assertAllClose(weight, reference, atol=atol * 1.001, rtol=0)

    @parameterized.named_parameters(
        ("int8", "int8", None),
        ("int4_per_channel", "int4", Int4QuantizationConfig(block_size=-1)),
        ("int4_grouped", "int4", Int4QuantizationConfig(block_size=4)),
    )
    def test_encode_is_what_quantize_stores(self, mode, config):
        # `encode` is the exact quantization math behind `quantize()`: fed
        # the float kernel, it must produce the stored form byte for byte.
        layer = layers.Dense(5)
        layer.build((None, 7))
        float_kernel = ops.convert_to_numpy(layer._kernel)
        strategy = strategy_registry.get_strategy(mode)
        codes, scale, zero = strategy.encode(layer, float_kernel, config)

        layer.quantize(mode, config=config)
        self.assertDType(codes, layer._kernel.dtype)
        self.assertAllClose(codes, layer._kernel)
        self.assertAllClose(scale, layer.kernel_scale)
        if zero is None:
            self.assertIsNone(layer._quantized_weight().zero_point)
        else:
            self.assertAllClose(zero, layer.kernel_zero)

    def test_int8_projection_scale_layout(self):
        # A matmul kernel's scale is shared along its input axis; an einsum
        # kernel's is stored for the outputs and the geometry lays it out.
        layer, _ = _quantized(layers.Dense(5), (None, 7), "int8")
        view = layer._quantized_weight()
        self.assertEqual(view.axis, 0)
        self.assertIsNone(view.align_scale)

        layer = layers.EinsumDense(
            "btd,dnh->btnh", output_shape=(None, 2, 3), bias_axes=None
        )
        layer, _ = _quantized(layer, (None, 4, 6), "int8")
        view = layer._quantized_weight()
        self.assertIsNone(view.axis)
        self.assertIsNotNone(view.align_scale)

    @parameterized.named_parameters(
        ("int8", "int8", None),
        ("int4_grouped", "int4", Int4QuantizationConfig(block_size=2)),
    )
    def test_tied_reverse_view_is_the_forward_table_transposed(
        self, mode, config
    ):
        layer = layers.ReversibleEmbedding(9, 4, tie_weights=True)
        layer, _ = _quantized(layer, None, mode, config)
        strategy = strategy_registry.get_strategy(mode)
        reverse = strategy._get_reverse_lookup_quantized_weight(layer, None)
        self.assertEqual(reverse.shape, (4, 9))
        self.assertAllEqual(
            reverse.dequantize("float32"),
            ops.transpose(layer._quantized_weight().dequantize("float32")),
        )

    def test_ternary_view(self):
        layer, reference = _quantized(
            layers.TernaryDense(4), (None, 11), "ternary"
        )
        view = layer._quantized_weight()
        self.assertIsInstance(view.layout, TernaryTrits)
        self.assertEqual(view.scheme.scale_form, "multiplier")
        codes = ops.convert_to_numpy(view.unpack())
        self.assertEqual(codes.shape, (11, 4))
        self.assertTrue(np.isin(codes, [-1, 0, 1]).all())
        # BitNet b1.58: each code stands for `sign * mean(|W|)`.
        beta = np.abs(reference).mean()
        self.assertAllClose(view.dequantize("float32"), codes * beta)

    def test_modes_without_codes_have_no_view(self):
        layer = layers.Dense(3)
        layer.build((None, 4))
        self.assertIsNone(layer._quantized_weight())
        layer.quantize("float8")
        self.assertIsNone(layer._quantized_weight())


class QuantizationSummaryTest(testing.TestCase):
    def test_summary_counts_logical_parameters_exactly(self):
        # An odd output dim pads the packed int4 kernel; the summary must
        # count the 8 x 5 weights the codes stand for, not the padding.
        inputs = layers.Input([8])
        outputs = layers.Dense(5, name="d")(inputs)
        model = models.Model(inputs, outputs)
        model.quantize(
            "int4", config=Int4QuantizationConfig(block_size=4), verbose=False
        )
        summary = model.quantization_summary(verbose=False)
        self.assertIn("Quantized params : 40", summary)
        # Codes 8 x 3 (24), a 2 x 5 float32 scale (40), a 2 x 5 int8 zero
        # point (10) and an 8-entry float32 `g_idx` (32).
        self.assertIn("weight store : int8 (106 bytes)", summary)
        self.assertIn("160 bytes float32", summary)

    @parameterized.named_parameters(
        # Two 60-byte tables, each with a 10-entry float32 scale (40).
        ("int8", "int8", None, 200),
        # Two packed 30-byte tables, each with a 3 x 10 float32 scale (120)
        # and int8 zero point (30), and one shared 6-entry float32 `g_idx`
        # (24).
        ("int4", "int4", Int4QuantizationConfig(block_size=2), 384),
    )
    def test_summary_counts_both_tables_of_an_untied_lookup(
        self, mode, config, stored_bytes
    ):
        inputs = layers.Input([3], dtype="int32")
        outputs = layers.ReversibleEmbedding(10, 6, tie_weights=False)(inputs)
        model = models.Model(inputs, outputs)
        model.quantize(mode, config=config, verbose=False)
        summary = model.quantization_summary(verbose=False)
        # Two 10 x 6 tables.
        self.assertIn("Quantized params : 120", summary)
        self.assertIn(f"({stored_bytes} bytes)", summary)

    @parameterized.named_parameters(
        # Codes 16 x 4 (64) and an 8-entry float32 scale (32).
        ("int4_per_channel", "int4/-1_from_float32", "int8 (96 bytes)"),
        # Codes (64), a 2 x 8 float32 scale (64), a 2 x 8 zero point (16)
        # and a 16-entry float32 `g_idx` (64).
        ("int4_grouped", "int4/8_from_float32", "int8 (208 bytes)"),
        ("gptq", "gptq/4/8_from_float32", "uint8 (208 bytes)"),
        # The GPTQ store and 16 float32 input scales (64).
        ("awq", "awq/4/8_from_float32", "uint8 (272 bytes)"),
        # The 16 x 8 float32 kernel; not its 1024-entry amax histories.
        (
            "float8",
            "float8_from_float32",
            "float32 (512 bytes, float weight kept)",
        ),
    )
    def test_summary_counts_every_stored_tensor(self, policy, store):
        inputs = layers.Input([16])
        outputs = layers.Dense(8, use_bias=False, dtype=policy)(inputs)
        model = models.Model(inputs, outputs)
        summary = model.quantization_summary(verbose=False)
        self.assertIn(f"weight store : {store}", summary)
        self.assertIn("Quantized params : 128", summary)

    def test_summary_lists_a_layer_that_owns_a_sublayer(self):
        # A `Dense` with a layer activation owns a sub-layer; its own
        # variables still make it a quantized layer.
        model = models.Sequential(
            [
                layers.Input([16]),
                layers.Dense(8, activation=layers.ReLU(), name="d1"),
                layers.Dense(4, name="d2"),
            ]
        )
        model.quantize("int8", verbose=False)
        summary = model.quantization_summary(verbose=False)
        self.assertRegex(summary, r"Layer: \S*d1\n")
        self.assertIn("Quantized layers : 2", summary)
        self.assertIn("Quantized params : 160", summary)

    def test_summary_names_the_policy_of_a_dtype_policy_map_entry(self):
        inputs = layers.Input([6])
        outputs = layers.Dense(
            4, name="d", dtype=dtype_policies.DTypePolicyMap()
        )(inputs)
        model = models.Model(inputs, outputs)
        model.quantize("int8", verbose=False)
        summary = model.quantization_summary(verbose=False)
        self.assertIn("dtype policy : int8_from_float32", summary)
        self.assertNotIn("map_", summary)

    def test_summary_counts_largest_weight_of_a_layer_without_geometry(self):
        class OwnInt8Kernel(layers.Layer):
            # Stores its own int8 kernel and defines no quantization
            # geometry.
            def build(self, input_shape):
                self.kernel = self.add_weight(
                    shape=(input_shape[-1], 4),
                    initializer="zeros",
                    dtype="int8",
                    trainable=False,
                )
                self.scale = self.add_weight(
                    shape=(4,), initializer="ones", trainable=False
                )

            def call(self, inputs):
                kernel = ops.cast(self.kernel, self.compute_dtype)
                return ops.divide(ops.matmul(inputs, kernel), self.scale)

        inputs = layers.Input([8])
        outputs = OwnInt8Kernel(dtype="int8_from_float32")(inputs)
        model = models.Model(inputs, outputs)
        summary = model.quantization_summary(verbose=False)
        self.assertIn("weight store : int8 (32 bytes)", summary)
        self.assertIn("Quantized params : 32", summary)


class QuantizedProjectionGradientTest(testing.TestCase):
    @parameterized.named_parameters(
        ("dense_int8", "dense", "int8", -1),
        ("dense_int4_per_channel", "dense", "int4", -1),
        ("dense_int4_grouped", "dense", "int4", 4),
        ("einsum_int8", "einsum", "int8", -1),
        ("einsum_int4_per_channel", "einsum", "int4", -1),
        ("einsum_int4_grouped", "einsum", "int4", 4),
    )
    @pytest.mark.skipif(
        config.backend() != "tensorflow",
        reason="Only TensorFlow runs the eager gradient outside autocast.",
    )
    def test_eager_input_gradient_matches_graph(self, kind, mode, block_size):
        # TensorFlow eager runs the custom gradient after the autocast scope
        # closes, so the forward pass must read the scale inside it.
        import tensorflow as tf  # Only this backend runs the test.

        rng = np.random.default_rng(0)
        if kind == "dense":
            layer = layers.Dense(8, dtype="mixed_bfloat16")
            layer.build((None, 16))
            x = rng.standard_normal((3, 16))
        else:
            layer = layers.EinsumDense(
                "btd,ndh->btnh",
                output_shape=(None, 2, 4),
                dtype="mixed_bfloat16",
            )
            layer.build((None, 3, 16))
            x = rng.standard_normal((2, 3, 16))
        config = None
        if mode == "int4":
            config = Int4QuantizationConfig(block_size=block_size)
        layer.quantize(mode, config=config)
        x = tf.constant(x.astype("float32"))

        def input_gradient(inputs):
            with tf.GradientTape() as tape:
                tape.watch(inputs)
                y = tf.reduce_sum(tf.cast(layer(inputs), "float32"))
            return tape.gradient(y, inputs)

        self.assertAllEqual(input_gradient(x), tf.function(input_gradient)(x))


class GeometryDispatchTest(testing.TestCase):
    def test_untied_reversible_layer_without_codes_has_no_views(self):
        class NoCodes(Int8Strategy):
            def _get_lookup_quantized_weight(self, layer, geometry):
                return None

            def _get_reverse_lookup_quantized_weight(self, layer, geometry):
                return None

        layer = layers.ReversibleEmbedding(10, 4, tie_weights=False)
        layer.build((None,))
        self.assertEqual(NoCodes().quantized_weights(layer), ())

    @parameterized.named_parameters(
        ("build", "_build_projection"),
        ("build_false", "_build_projection", False),
        ("call", "_call_projection"),
        ("call_non_callable", "_call_projection", 123),
        ("quantize", "_quantize_projection"),
        ("quantized_weight", "_get_projection_quantized_weight"),
        ("encode", "_encode_lookup"),
        ("reverse_view", "_get_reverse_lookup_quantized_weight"),
        ("geometry_families_none", "geometry_families", None),
        (
            "encode_no_lora",
            "_encode_projection",
            None,
            {"supports_lora": False},
        ),
        (
            "encode_own_merge",
            "_encode_projection",
            None,
            {"merge_lora_delta": lambda self, layer, delta: None},
        ),
        (
            "projection_view_own_view",
            "_get_projection_quantized_weight",
            None,
            {"quantized_weight": lambda self, layer: None},
        ),
        (
            "int4_reverse_lookup",
            "_reverse_lookup",
            None,
            None,
            Int4Strategy,
        ),
        (
            "int4_reverse_view_own_views",
            "_get_reverse_lookup_quantized_weight",
            None,
            {"quantized_weights": lambda self, layer: ()},
            Int4Strategy,
        ),
    )
    def test_register_refuses_a_mode_that_lacks_a_handler(
        self, handler, value=None, overrides=None, base=Int8Strategy
    ):
        incomplete = type(
            "Incomplete",
            (base,),
            {"name": "incomplete", handler: value, **(overrides or {})},
        )
        self.addCleanup(
            strategy_registry.unregister_quantization_strategy, "incomplete"
        )
        with self.assertRaisesRegex(ValueError, f"does not define `{handler}`"):
            strategy_registry.register_quantization_strategy(incomplete)
        self.assertFalse(strategy_registry.is_registered("incomplete"))

    def test_overridden_verb_needs_no_handler(self):
        class OwnCall(Int8Strategy):
            name = "own_call"
            geometry_families = ("projection",)
            _call_projection = None

            def call(self, layer, *args, **kwargs):
                return Int8Strategy()._call_projection(layer, *args, **kwargs)

        strategy_registry.register_quantization_strategy(OwnCall)
        self.addCleanup(
            strategy_registry.unregister_quantization_strategy, "own_call"
        )
        strategy = strategy_registry.get_strategy("own_call")
        self.assertIs(type(strategy), OwnCall)
        layer = layers.Dense(4)
        layer.build((None, 3))
        x = np.ones((2, 3), dtype="float32")
        layer.quantize("int8")
        self.assertAllClose(
            strategy.call(layer, x),
            Int8Strategy().call(layer, x),
        )

    def test_overridden_views_needs_no_reverse_view_handler(self):
        class OwnViews(Int8Strategy):
            name = "own_views"
            _get_reverse_lookup_quantized_weight = None

            def quantized_weights(self, layer):
                return (self.quantized_weight(layer),)

        strategy_registry.register_quantization_strategy(OwnViews)
        self.addCleanup(
            strategy_registry.unregister_quantization_strategy, "own_views"
        )
        emb = layers.ReversibleEmbedding(8, 4, tie_weights=False)
        emb.build((None, 3))
        emb.quantize("int8")
        self.assertLen(
            strategy_registry.get_strategy("own_views").quantized_weights(emb),
            1,
        )

    @parameterized.named_parameters(
        ("no_lora", False),
        ("own_merge", True),
    )
    def test_own_conversion_needs_no_encode_handler(self, with_lora):
        class ModeDense(layers.Dense):
            @property
            def variable_serialization_spec(self):
                spec = super().variable_serialization_spec
                return {**spec, "own_conversion": spec["int8"]}

            def _quantization_geometry(self):
                return super()._quantization_geometry()

        class OwnConversionConfig(Int8QuantizationConfig):
            @property
            def mode(self):
                return "own_conversion"

        class NoLoRA(Int8Strategy):
            name = "own_conversion"
            config_cls = OwnConversionConfig
            geometry_families = ("projection",)
            supports_lora = False
            _encode_projection = None

            def _quantize_projection(self, layer, geometry, config):
                kernel_shape = layer._kernel.shape
                codes, scale, _ = Int8Strategy()._encode_projection(
                    layer, geometry, layer._kernel, config
                )
                del layer._kernel
                layer.quantized_build(kernel_shape, self.name, config)
                layer._kernel.assign(codes)
                layer.kernel_scale.assign(scale)

        class OwnMerge(NoLoRA):
            supports_lora = True

            def merge_lora_delta(self, layer, delta):
                return Int8Strategy().merge_lora_delta(layer, delta)

        strategy_cls = OwnMerge if with_lora else NoLoRA
        strategy_registry.register_quantization_strategy(strategy_cls)
        self.addCleanup(
            strategy_registry.unregister_quantization_strategy,
            "own_conversion",
        )
        self.assertTrue(strategy_registry.is_registered("own_conversion"))
        dense = ModeDense(4)
        dense.build((None, 3))
        dense.quantize("own_conversion")
        self.assertTrue(dense._is_quantized)
        self.assertEqual(dense.quantization_mode, "own_conversion")
        self.assertEqual(
            tuple(dense(np.ones((2, 3), dtype="float32")).shape), (2, 4)
        )
        if with_lora:
            codes, scale, _ = strategy_registry.get_strategy(
                "own_conversion"
            ).merge_lora_delta(dense, np.zeros((3, 4), dtype="float32"))
            self.assertEqual(tuple(codes.shape), (3, 4))
            self.assertEqual(tuple(scale.shape), (4,))
