"""int4 stores an einsum kernel along its contraction, like `Dense`."""

import numpy as np
import pytest
from absl.testing import parameterized

from keras.src import backend
from keras.src import dtype_policies
from keras.src import layers
from keras.src import ops
from keras.src import testing
from keras.src.quantizers.geometry import KernelAxes
from keras.src.quantizers.geometry import ProjectionGeometry
from keras.src.quantizers.quantization_config import Int4QuantizationConfig
from keras.src.testing.test_utils import named_product

# Each equation with the kernel permutation that puts its contracted axes
# first and every other axis after them in the kernel's order, and the
# `(rows, columns)` of the resulting matrix.
EQUATIONS = [
    # Gemma's query projection `[heads, d_model, head_dim]`.
    dict(
        testcase_name="gemma_q",
        equation="btd,ndh->btnh",
        input_shape=(None, 5, 8),
        output_shape=(None, 2, 4),
        permutation=(1, 0, 2),
        dims=(8, 8),
    ),
    # A mixture-of-experts gate `[experts, d_model, inner]`.
    dict(
        testcase_name="expert_gate",
        equation="btd,edi->btei",
        input_shape=(None, 5, 8),
        output_shape=(None, 3, 4),
        permutation=(1, 0, 2),
        dims=(8, 12),
    ),
    # A mixture-of-experts down projection `[experts, inner, d_model]`:
    # the expert axis is shared by the inputs, so it joins the columns and
    # every column belongs to one expert. With groups of 3, the last group
    # is shorter.
    dict(
        testcase_name="expert_down",
        equation="btei,eid->bted",
        input_shape=(None, 5, 3, 7),
        output_shape=(None, 3, 8),
        permutation=(1, 0, 2),
        dims=(7, 24),
    ),
    # The same down projection with the contracted axis leading.
    dict(
        testcase_name="expert_down_contracted_first",
        equation="btie,ied->bted",
        input_shape=(None, 5, 7, 3),
        output_shape=(None, 3, 8),
        permutation=(0, 1, 2),
        dims=(7, 24),
    ),
    # A free axis before a batch axis: both keep their kernel order in the
    # columns (contracted-first stays the identity permutation).
    dict(
        testcase_name="free_before_batch_contracted_first",
        equation="btde,dfe->btfe",
        input_shape=(None, 5, 7, 3),
        output_shape=(None, 4, 3),
        permutation=(0, 1, 2),
        dims=(7, 12),
    ),
    dict(
        testcase_name="free_before_batch",
        equation="btde,fde->btfe",
        input_shape=(None, 5, 7, 3),
        output_shape=(None, 4, 3),
        permutation=(1, 0, 2),
        dims=(7, 12),
    ),
    # A batch axis and no free axis: one column per head.
    dict(
        testcase_name="per_head_dot",
        equation="abc,cb->ab",
        input_shape=(None, 3, 8),
        output_shape=(3,),
        permutation=(0, 1),
        dims=(8, 3),
    ),
    # The contracted axis already leads.
    dict(
        testcase_name="contracted_first",
        equation="abc,cde->abde",
        input_shape=(None, 5, 8),
        output_shape=(5, 2, 4),
        permutation=(0, 1, 2),
        dims=(8, 8),
    ),
    dict(
        testcase_name="matmul",
        equation="ab,bc->ac",
        input_shape=(None, 8),
        output_shape=(6,),
        permutation=(0, 1),
        dims=(8, 6),
    ),
    # No contracted axis, and inputs summed over an axis of their own.
    dict(
        testcase_name="outer_product",
        equation="bt,nh->btnh",
        input_shape=(None, 5),
        output_shape=(None, 2, 3),
        permutation=(0, 1),
        dims=(1, 6),
    ),
    dict(
        testcase_name="summed_input_axis",
        equation="abc,cd->ad",
        input_shape=(None, 3, 8),
        output_shape=(4,),
        permutation=(0, 1),
        dims=(8, 4),
    ),
    dict(
        testcase_name="two_contracted_trailing",
        equation="abcd,edc->abe",
        input_shape=(None, 4, 3, 5),
        output_shape=(None, 6),
        permutation=(1, 2, 0),
        dims=(15, 6),
    ),
    dict(
        testcase_name="two_contracted_apart",
        equation="abcd,ced->abe",
        input_shape=(None, 4, 3, 5),
        output_shape=(None, 6),
        permutation=(0, 2, 1),
        dims=(15, 6),
    ),
]


def _kernel(equation, output_shape, input_shape, seed):
    layer = layers.EinsumDense(equation, output_shape=output_shape)
    layer.build(input_shape)
    shape = tuple(layer.kernel.shape)
    rng = np.random.default_rng(seed)
    kernel = rng.standard_normal(shape).astype("float32")
    # Kernel slices of different magnitudes, as trained heads and experts
    # have.
    return kernel * np.exp(rng.standard_normal(shape[:1])).astype(
        "float32"
    ).reshape((-1,) + (1,) * (len(shape) - 1))


def _quantize(layer, kernel, block_size):
    layer.kernel.assign(kernel)
    layer.quantize("int4", config=Int4QuantizationConfig(block_size=block_size))
    return layer


def _einsum(equation, output_shape, input_shape, kernel, block_size, **kw):
    layer = layers.EinsumDense(equation, output_shape=output_shape, **kw)
    layer.build(input_shape)
    return _quantize(layer, kernel, block_size)


def _dense(kernel, block_size):
    layer = layers.Dense(kernel.shape[1], use_bias=False)
    layer.build((None, kernel.shape[0]))
    return _quantize(layer, kernel, block_size)


def _dequantized(layer):
    return ops.convert_to_numpy(layer._quantized_weight().dequantize("float32"))


def _inputs(input_shape, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((2,) + tuple(input_shape[1:])).astype("float32")


class Int4EinsumLayoutTest(testing.TestCase):
    """int4 splits an einsum kernel by its equation, not its shape."""

    @parameterized.named_parameters(
        named_product(EQUATIONS, block_size=[-1, 3])
    )
    def test_stores_the_contraction_like_dense(
        self,
        equation,
        input_shape,
        output_shape,
        permutation,
        dims,
        block_size,
    ):
        rows, columns = dims
        kernel = _kernel(equation, output_shape, input_shape, seed=1)
        layer = _einsum(equation, output_shape, input_shape, kernel, block_size)
        matrix = np.transpose(kernel, permutation).reshape(dims)

        # The layer stores exactly what a `Dense` stores for the matrix
        # whose rows are the contracted axes.
        dense = _dense(matrix, block_size)
        for name in ("_kernel", "kernel_scale", "kernel_zero", "g_idx"):
            stored, expected = getattr(layer, name), getattr(dense, name)
            if expected is None:
                self.assertIsNone(stored)
            else:
                self.assertAllEqual(stored, expected)
        self.assertEqual(tuple(layer._kernel.shape), (rows, -(-columns // 2)))
        self.assertAllEqual(
            np.transpose(
                ops.convert_to_numpy(layer.kernel), permutation
            ).reshape(dims),
            ops.convert_to_numpy(dense.kernel),
        )
        self.assertAllClose(
            np.transpose(_dequantized(layer), permutation).reshape(dims),
            _dequantized(dense),
        )

        # The forward pass contracts the dequantized kernel in its own
        # layout. Use `ops.einsum` so both sides run with the same backend
        # precision (e.g. bfloat16 MXU matmuls on TPU).
        x = _inputs(input_shape, seed=2)
        self.assertAllClose(
            layer(x),
            ops.einsum(equation, x, _dequantized(layer)),
            atol=1e-5,
            rtol=1e-5,
            tpu_atol=1e-2,
            tpu_rtol=1e-2,
        )

    @parameterized.named_parameters(
        named_product(EQUATIONS, block_size=[-1, 3])
    )
    def test_round_trips_through_variables(
        self,
        equation,
        input_shape,
        output_shape,
        permutation,
        dims,
        block_size,
    ):
        del permutation, dims
        kernel = _kernel(equation, output_shape, input_shape, seed=5)
        layer = _einsum(equation, output_shape, input_shape, kernel, block_size)

        store = {}
        layer.save_own_variables(store)
        restored = layers.EinsumDense(
            equation,
            output_shape=output_shape,
            dtype=layer.dtype_policy.name,
        )
        restored.build(input_shape)
        restored.load_own_variables(store)
        self.assertAllClose(restored.kernel, layer.kernel)
        x = _inputs(input_shape, seed=6)
        self.assertAllClose(restored(x), layer(x))

    def test_many_groups_under_mixed_bfloat16(self):
        # 300 groups: indices past 256 are not exact in bfloat16, so the
        # group index must not be autocast in the forward pass.
        equation, input_shape, output_shape = (
            "btei,eid->bted",
            (None, 2, 2, 600),
            (None, 2, 4),
        )
        kernel = _kernel(equation, output_shape, input_shape, seed=7)
        x = _inputs(input_shape, seed=8)
        outputs = []
        for policy in ("float32", "mixed_bfloat16"):
            layer = _einsum(
                equation,
                output_shape,
                input_shape,
                kernel,
                block_size=2,
                dtype=dtype_policies.get(policy),
            )
            self.assertEqual(int(ops.max(layer.g_idx)), 299)
            outputs.append(ops.convert_to_numpy(ops.cast(layer(x), "float32")))
        # A misrouted group gives NaN, an index error or a wrong scale; the
        # bfloat16 compute itself stays within a few percent.
        self.assertTrue(np.all(np.isfinite(outputs[1])))
        error = np.linalg.norm(outputs[1] - outputs[0])
        self.assertLess(error / np.linalg.norm(outputs[0]), 0.05)

    @parameterized.named_parameters(
        named_product(
            [
                dict(
                    testcase_name="gemma_q",
                    equation="btd,ndh->btnh",
                    input_shape=(None, 5, 8),
                    output_shape=(None, 2, 4),
                ),
                dict(
                    testcase_name="expert_down",
                    equation="btei,eid->bted",
                    input_shape=(None, 5, 3, 7),
                    output_shape=(None, 3, 8),
                ),
                dict(
                    testcase_name="two_contracted_trailing",
                    equation="abcd,edc->abe",
                    input_shape=(None, 4, 3, 5),
                    output_shape=(None, 6),
                ),
            ],
            block_size=[-1, 3],
        )
    )
    @pytest.mark.skipif(
        not backend.SUPPORTS_GRADIENT,
        reason="Backend does not support gradients.",
    )
    def test_input_gradient_matches_dequantized_einsum(
        self, equation, input_shape, output_shape, block_size
    ):
        kernel = _kernel(equation, output_shape, input_shape, seed=9)
        layer = _einsum(equation, output_shape, input_shape, kernel, block_size)
        dequantized = ops.convert_to_tensor(_dequantized(layer))
        x = ops.convert_to_tensor(_inputs(input_shape, seed=10))

        actual = ops.grad(lambda inputs: ops.sum(layer(inputs)))(x)
        expected = ops.grad(
            lambda inputs: ops.sum(ops.einsum(equation, inputs, dequantized))
        )(x)
        self.assertAllClose(
            actual,
            expected,
            atol=1e-5,
            rtol=1e-5,
            tpu_atol=1e-2,
            tpu_rtol=1e-2,
        )

    def test_mis_declared_axes_raise(self):
        class BadAxesGeometry(ProjectionGeometry):
            @property
            def kernel_axes(self):
                # Axis 0 of the 3-D kernel has no role.
                return KernelAxes(contracted=(1,), free=(2,))

        class BadAxesProjection(layers.Layer):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.bias = None
                self.activation = None

            def build(self, input_shape):
                self.kernel_shape = (2, 8, 4)
                if self.quantization_mode:
                    self.quantized_build(
                        self.kernel_shape,
                        mode=self.quantization_mode,
                        config=self.quantization_config,
                    )
                if not self._strategy_owns_weight_storage():
                    self._kernel = self.add_weight(
                        name="kernel", shape=self.kernel_shape
                    )

            def _quantization_geometry(self):
                return BadAxesGeometry(self)

            @property
            def variable_serialization_spec(self):
                return {
                    None: ["kernel"],
                    "int4": ["kernel", "kernel_scale", "kernel_zero", "g_idx"],
                }

        # Quantizing raises with the float layer untouched.
        layer = BadAxesProjection()
        layer.build((None, 5, 8))
        kernel = ops.convert_to_numpy(layer._kernel)
        with self.assertRaisesRegex(ValueError, "partition the kernel axes"):
            layer.quantize("int4", config=Int4QuantizationConfig(block_size=4))
        self.assertIsNone(layer.quantization_mode)
        self.assertIsNone(layer.quantization_config)
        self.assertAllEqual(layer._kernel, kernel)

        # Building directly under an int4 policy (e.g. checkpoint reload) also
        # fails instead of silently allocating wrong-shaped variables.
        reloaded = BadAxesProjection(dtype="int4/4_from_float32")
        with self.assertRaisesRegex(ValueError, "partition the kernel axes"):
            reloaded.build((None, 5, 8))
