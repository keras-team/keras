"""Checks that every op follows `keras.config.x64_mode()`."""

import inspect

import numpy as np
import pytest
from absl.testing import parameterized

import keras
from keras.src import backend
from keras.src import ops
from keras.src import testing
from keras.src import tree
from keras.src.backend.common import standardize_dtype
from keras.src.testing.test_utils import named_product
from keras.src.testing.test_utils import x64_mode_scope

TO_32BIT = {"int64": "int32", "uint64": "uint32", "float64": "float32"}

# Input values, by name. Each test casts them to the dtypes under test.
ARRAYS = {
    "x2d": np.array([[1, 2, 3, 4], [5, 6, 7, 8], [2, 3, 1, 0]]),
    "y2d": np.array([[2, 1, 1, 3], [1, 2, 3, 1], [4, 1, 2, 2]]),
    "square": np.array([[4, 1, 0], [1, 3, 1], [0, 1, 2]]),
    "x1d": np.array([3, 1, 2, 0, 1]),
    "sorted1d": np.array([0, 1, 2, 3]),
    "x3": np.array([[1, 2, 3], [4, 5, 6]]),
    "ids": np.array([0, 0, 1, 2, 2]),
    "idx2d": np.array([[0, 1], [2, 3], [1, 0]]),
    "labels": np.array([0, 3, 1]),
    "nwc": np.array([[[1], [5], [2], [8], [3], [0]]]),
    "pairs": np.array([[1, 2], [3, 4]]),
    "x3d": np.arange(24).reshape((2, 3, 4)) % 5,
    "x4d": np.arange(16).reshape((1, 2, 2, 4)),
    "kernel": np.array([[[1]], [[2]]]),
    "pw_kernel": np.array([[[1]]]),
    "lengths": np.array([3, 2]),
    "labels2d": np.array([[1, 2], [3, 0]]),
    "label_lengths": np.array([2, 1]),
    "probs": np.array([[0.25, 0.5], [0.75, 0.5]]),
}


def first(*args):
    """Returns its first argument: an identity function, branch or body."""
    return args[0]


def last(*args):
    """Returns its last argument: a `fori_loop` body that keeps the value."""
    return args[-1]


def never(*args):
    """Returns False: a `while_loop` condition that stops at once."""
    return False


def pair(*args):
    """Returns its arguments: a `scan` step that keeps the carry."""
    return args


# The arguments of an op: an array name ("x2d"), a transposed array
# ("T", "y2d"), an int32 or bool array ("int32", "ids"), a list of these, or a
# Python value.
# Ops not listed in `OP_ARGS` take the first `DEFAULT_ARGS` entry they accept.
DEFAULT_ARGS = (
    (["x2d"], {}),
    (["square"], {}),
    (["x2d", "y2d"], {}),
    (["x2d", ("T", "y2d")], {}),
)
OP_ARGS = {
    "adaptive_average_pool": (["nwc", 3], {}),
    "adaptive_max_pool": (["nwc", 3], {}),
    "argpartition": (["x2d"], {"kth": 1}),
    "array_split": (["x2d", 2], {}),
    "associative_scan": ([first, "x1d"], {}),
    "average_pool": (["nwc", 2], {"strides": 2}),
    "batch_normalization": (["x2d", "sorted1d", "sorted1d", -1], {}),
    "binary_crossentropy": (["probs", "probs"], {}),
    "bincount": (["x1d"], {}),
    "broadcast_to": (["x1d", (2, 5)], {}),
    "cast": (["x2d", "float32"], {}),
    "clip": (["x2d", 1, 3], {}),
    "concatenate": ([["x2d", "y2d"]], {}),
    "conv": (["nwc", "kernel"], {}),
    "conv_transpose": (["nwc", "kernel"], {}),
    "convolve": (["x1d", "x1d"], {}),
    "correlate": (["x1d", "x1d"], {}),
    "cross": (["x3", "x3"], {}),
    "ctc_decode": (["x3d", ("int32", "lengths")], {}),
    "ctc_loss": (
        [
            ("int32", "labels2d"),
            "x3d",
            ("int32", "label_lengths"),
            ("int32", "lengths"),
        ],
        {},
    ),
    "depth_to_space": (["x4d", 2], {}),
    "depthwise_conv": (["nwc", "kernel"], {}),
    "digitize": (["x1d", "sorted1d"], {}),
    "dot": (["x2d", ("T", "y2d")], {}),
    "dot_product_attention": (["x4d", "x4d", "x4d"], {}),
    "dsplit": (["x4d", 2], {}),
    "einsum": (["ij,ij->i", "x2d", "y2d"], {}),
    "expand_dims": (["x2d", 0], {}),
    "extract_sequences": (["x2d", 2, 1], {}),
    "fft": ([["x2d", "y2d"]], {}),
    "fft2": ([["x2d", "y2d"]], {}),
    "fold": (["x3d", (2, 4), (1, 3)], {}),
    "fori_loop": ([0, 1, last, "x1d"], {}),
    "full_like": (["x2d", 1], {}),
    "get_item": (["x2d", 1], {}),
    "histogram": (["x1d"], {"bins": 3}),
    "hsplit": (["x2d", 2], {}),
    "ifft2": ([["x2d", "y2d"]], {}),
    "in_top_k": ([("int32", "labels"), "x2d", 2], {}),
    "inner": (["x1d", "x1d"], {}),
    "irfft": ([["x2d", "y2d"]], {}),
    "istft": ([["x2d", "y2d"], 4, 2, 6], {}),
    "kron": (["x3", "x3"], {}),
    "map": ([first, "x1d"], {}),
    "matmul": (["x2d", ("T", "y2d")], {}),
    "matrix_power": (["square", 2], {}),
    "max_pool": (["nwc", 2], {"strides": 2}),
    "meshgrid": (["x1d", "x1d"], {}),
    "moments": (["x2d", [0]], {}),
    "moveaxis": (["x2d", 0, 1], {}),
    "multi_hot": (["x1d", 4], {}),
    "nanpercentile": (["x2d", 50], {}),
    "nanquantile": (["x2d", 0.5], {}),
    "one_hot": (["x1d", 4], {}),
    "outer": (["x1d", "x1d"], {}),
    "pad": (["x2d", 1], {}),
    "percentile": (["x2d", 50], {}),
    "psnr": (["x2d", "y2d", 8.0], {}),
    "quantile": (["x2d", 0.5], {}),
    "rearrange": (["x2d", "a b -> b a"], {}),
    "repeat": (["x2d", 2], {}),
    "reshape": (["x2d", (12,)], {}),
    "roll": (["x2d", 1], {}),
    "saturate_cast": (["x2d", "int32"], {}),
    "scan": ([pair, "x1d", "x2d"], {}),
    "scatter": ([("int32", "idx2d"), "labels", (4, 4)], {}),
    "scatter_update": (["x2d", ("int32", "idx2d"), "labels"], {}),
    "searchsorted": (["sorted1d", "x1d"], {}),
    "segment_max": (["x1d", ("int32", "ids")], {"num_segments": 3}),
    "segment_min": (["x1d", ("int32", "ids")], {"num_segments": 3}),
    "segment_prod": (["x1d", ("int32", "ids")], {"num_segments": 3}),
    "segment_sum": (["x1d", ("int32", "ids")], {"num_segments": 3}),
    "select": ([[("bool", "x2d")], ["x2d"]], {}),
    "separable_conv": (["nwc", "kernel", "pw_kernel"], {}),
    "slice": (["x2d", (0, 1), (2, 2)], {}),
    "slice_update": (["x2d", (0, 0), "pairs"], {}),
    "solve": (["square", "square"], {}),
    "solve_triangular": (["square", "square"], {}),
    "space_to_depth": (["x4d", 2], {}),
    "sparse_categorical_crossentropy": ([("int32", "labels"), "x2d"], {}),
    "split": (["x2d", 3], {}),
    "stft": (["x1d", 4, 2, 4], {}),
    "swapaxes": (["x2d", 0, 1], {}),
    "switch": ([0, [first], "x1d"], {}),
    "take": (["x2d", ("int32", "ids")], {}),
    "take_along_axis": (["x2d", ("int32", "idx2d")], {"axis": 1}),
    "tensordot": (["x2d", ("T", "y2d")], {"axes": 1}),
    "threshold": (["x2d", 2, 0], {}),
    "tile": (["x2d", (1, 2)], {}),
    "top_k": (["x1d"], {"k": 2}),
    "unfold": (["x4d", 2], {}),
    "unique": (["x1d"], {"return_inverse": True, "return_counts": True}),
    "unravel_index": (["x1d", (2, 2)], {}),
    "vander": (["x1d"], {}),
    "vectorized_map": ([first, "x2d"], {}),
    "view_as_complex": (["pairs"], {}),
    "vsplit": (["x2d", 3], {}),
    "where": (["x2d"], {}),
    "while_loop": ([never, first, "x1d"], {}),
}
# Ops without a tensor input, function transforms, and queries that don't
# return a tensor.
SKIPPED_OPS = {
    "arange", "bartlett", "blackman", "cond", "convert_to_numpy",
    "custom_gradient", "dtype", "empty", "eye", "full", "geomspace", "grad",
    "hamming", "hanning", "identity", "is_tensor", "jvp", "kaiser", "linspace",
    "logspace", "ndim", "ones", "shape", "size", "tri", "vectorize", "zeros",
}  # fmt: skip


def op_names():
    """Returns the names of the public ops that take a tensor."""
    return [
        name
        for name, _ in inspect.getmembers(keras.ops, inspect.isfunction)
        if not name.startswith("_") and name not in SKIPPED_OPS
    ]


def is_array(arg):
    """Returns whether a template argument is an array of a tested dtype."""
    return (isinstance(arg, str) and arg in ARRAYS) or (
        isinstance(arg, tuple) and len(arg) == 2 and arg[0] == "T"
    )


def num_tested_arrays(args):
    """Returns how many arrays in `args` take the dtypes under test."""
    return sum(
        num_tested_arrays(arg) if isinstance(arg, list) else is_array(arg)
        for arg in args
    )


def output_dtypes(fn, template, dtypes):
    """Returns the op's output dtypes for inputs of `dtypes`, or the error."""
    dtypes = iter(dtypes)

    def build(arg):
        if isinstance(arg, list):
            return [build(a) for a in arg]
        if isinstance(arg, tuple) and arg[0] in ("bool", "int32"):
            return ops.convert_to_tensor(ARRAYS[arg[1]], arg[0])
        if not is_array(arg):
            return arg
        value = ARRAYS[arg[1]].T if isinstance(arg, tuple) else ARRAYS[arg]
        dtype = next(dtypes)
        # The dtype is named, so a 64-bit tensor exists even in `off`.
        return ops.convert_to_tensor(value.astype(dtype), dtype)

    args, kwargs = template
    try:
        outputs = tree.flatten(fn(*[build(arg) for arg in args], **kwargs))
    except Exception as e:  # Unsupported dtypes raise; callers compare.
        return f"error: {type(e).__name__}"
    return [standardize_dtype(x.dtype) for x in outputs if hasattr(x, "dtype")]


def find_template(fn):
    """Returns the first default template that the op accepts."""
    for template in DEFAULT_ARGS:
        for dtype in ("float32", "int32"):
            dtypes = [dtype] * num_tested_arrays(template[0])
            if not isinstance(output_dtypes(fn, template, dtypes), str):
                return template
    return None


def input_dtypes(num_arrays):
    """Returns the 64-bit input dtypes to test, one per array argument."""
    dtypes = ["int64", "float64"]
    if backend.backend() != "torch":  # PyTorch has no uint64 kernels.
        dtypes.append("uint64")
    combos = [(dtype,) * num_arrays for dtype in dtypes]
    if num_arrays == 2:
        combos += [(dtype, TO_32BIT[dtype]) for dtype in dtypes]
        if "uint64" in dtypes:
            combos.append(("int32", "uint64"))
    return combos


class X64ModeTest(testing.TestCase):
    @parameterized.named_parameters(named_product(op=op_names()))
    @pytest.mark.skipif(
        backend.backend() == "tensorflow",
        reason="TensorFlow has no `x64_mode='off'`.",
    )
    def test_off(self, op):
        # In `off`, a 64-bit input acts as its 32-bit counterpart, as in JAX.
        fn = getattr(keras.ops, op)
        with x64_mode_scope("off"):
            template = OP_ARGS.get(op) or find_template(fn)
            if template is None:
                self.skipTest(f"No argument template fits `{op}`.")
            compared = False
            for dtypes in input_dtypes(num_tested_arrays(template[0])):
                dtypes32 = [TO_32BIT.get(dtype, dtype) for dtype in dtypes]
                expected = output_dtypes(fn, template, dtypes32)
                if isinstance(expected, str):
                    continue  # The op doesn't take these dtypes at all.
                compared = True
                self.assertEqual(
                    output_dtypes(fn, template, dtypes),
                    expected,
                    f"`{op}` with {dtypes} inputs",
                )
            if not compared:
                self.skipTest(f"`{op}` takes none of the tested dtypes.")
