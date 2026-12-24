from unittest.mock import patch

import pytest
from absl.testing import parameterized

from keras.src import backend
from keras.src import ops
from keras.src.backend import config
from keras.src.backend.common import dtypes
from keras.src.backend.common import result_type
from keras.src.testing import test_case
from keras.src.testing.test_utils import named_product
from keras.src.testing.test_utils import x64_mode_scope

X64_SUPPORTED = config.backend() in config._X64_BACKENDS
ENABLE_X64_SUPPORTED = X64_SUPPORTED and config.backend() != "tensorflow"


class DtypesTest(test_case.TestCase):
    """Test the dtype to verify that the behavior matches JAX."""

    ALL_DTYPES = [
        x
        for x in dtypes.ALLOWED_DTYPES
        if x
        not in (
            "string",
            "complex128",
            "float64",
            "uint64",
            "int64",
        )
        + dtypes.FLOAT8_TYPES  # Remove float8 dtypes for the following tests
    ] + [None]
    if config.backend() == "torch":
        ALL_DTYPES = [x for x in ALL_DTYPES if x not in ("uint16", "uint32")]
    if not backend.SUPPORTS_COMPLEX_DTYPES:
        ALL_DTYPES = [x for x in ALL_DTYPES if x not in ("complex64",)]

    # The 64-bit dtypes, kept under `x64_mode="explicit_x64"`.
    X64_DTYPES = ["int64", "float64"]
    if config.backend() != "torch":  # No uint64 kernels in torch.
        X64_DTYPES += ["uint64"]
    if backend.SUPPORTS_COMPLEX_DTYPES:
        X64_DTYPES += ["complex128"]
    EXPLICIT_X64_DTYPES = ALL_DTYPES + X64_DTYPES

    def assert_result_type_matches_jax(self, *dtypes):
        """Checks `result_type` against `jnp.result_type` for tensor inputs."""
        import jax.numpy as jnp

        tensors = [ops.ones((1,), dtype=dtype) for dtype in dtypes]
        jax_tensors = [jnp.ones((1,), dtype=dtype) for dtype in dtypes]
        out = result_type(*(x.dtype for x in tensors))
        self.assertEqual(out, jnp.result_type(*jax_tensors).name)

    def assert_scalar_result_type_matches_jax(self, dtype, scalar_type):
        """Checks `result_type` against `jnp.result_type` for a scalar type."""
        import jax.numpy as jnp

        out = result_type(dtype, scalar_type)
        self.assertEqual(out, jnp.result_type(dtype, scalar_type).name)

    @parameterized.named_parameters(
        named_product(dtype1=ALL_DTYPES, dtype2=[bool, int, float])
    )
    def test_result_type_with_python_scalar_types(self, dtype1, dtype2):
        self.assert_scalar_result_type_matches_jax(dtype1, dtype2)

    @parameterized.named_parameters(
        named_product(dtype1=ALL_DTYPES, dtype2=ALL_DTYPES)
    )
    def test_result_type_with_tensor(self, dtype1, dtype2):
        self.assert_result_type_matches_jax(dtype1, dtype2)

    @parameterized.named_parameters(
        named_product(dtype1=EXPLICIT_X64_DTYPES, dtype2=[bool, int, float])
    )
    @pytest.mark.skipif(not X64_SUPPORTED, reason="Unsupported backend.")
    def test_result_type_with_python_scalar_types_explicit_x64(
        self, dtype1, dtype2
    ):
        with x64_mode_scope("explicit_x64"):
            self.assert_scalar_result_type_matches_jax(dtype1, dtype2)

    @parameterized.named_parameters(
        named_product(dtype1=EXPLICIT_X64_DTYPES, dtype2=EXPLICIT_X64_DTYPES)
    )
    @pytest.mark.skipif(not X64_SUPPORTED, reason="Unsupported backend.")
    def test_result_type_with_tensor_explicit_x64(self, dtype1, dtype2):
        with x64_mode_scope("explicit_x64"):
            self.assert_result_type_matches_jax(dtype1, dtype2)

    @parameterized.named_parameters(
        named_product(dtype1=EXPLICIT_X64_DTYPES, dtype2=[bool, int, float])
    )
    @pytest.mark.skipif(not ENABLE_X64_SUPPORTED, reason="No enable_x64.")
    def test_result_type_with_python_scalar_types_enable_x64(
        self, dtype1, dtype2
    ):
        with x64_mode_scope("enable_x64"):
            self.assert_scalar_result_type_matches_jax(dtype1, dtype2)

    @parameterized.named_parameters(
        named_product(dtype1=EXPLICIT_X64_DTYPES, dtype2=EXPLICIT_X64_DTYPES)
    )
    @pytest.mark.skipif(not ENABLE_X64_SUPPORTED, reason="No enable_x64.")
    def test_result_type_with_tensor_enable_x64(self, dtype1, dtype2):
        with x64_mode_scope("enable_x64"):
            self.assert_result_type_matches_jax(dtype1, dtype2)

    def test_result_type_with_none(self):
        import jax.numpy as jnp

        self.assertEqual(result_type(None), jnp.result_type(None).name)

    def test_result_type_empty_list(self):
        self.assertEqual(result_type(), "float32")

    def test_result_type_two_arg_fast_path_x64_capping(self):
        if backend.backend() != "tensorflow":
            with x64_mode_scope("off"):
                self.assertEqual(result_type("float64", "float64"), "float32")
                self.assertEqual(result_type("int64", "int64"), "int32")
        with x64_mode_scope("explicit_x64"):
            self.assertEqual(result_type("float64", "float64"), "float64")
            self.assertEqual(result_type("int64", "int64"), "int64")

    def test_respect_weak_type_for_bool(self):
        self.assertEqual(dtypes._respect_weak_type("bool", True), "bool")

    def test_respect_weak_type_for_int(self):
        self.assertEqual(dtypes._respect_weak_type("int32", True), "int")

    def test_respect_weak_type_for_float(self):
        self.assertEqual(dtypes._respect_weak_type("float32", True), "float")

    def test_resolve_weak_type_for_bfloat16(self):
        self.assertEqual(dtypes._resolve_weak_type("bfloat16"), "float32")

    def test_resolve_weak_type_for_bfloat16_with_precision(self):
        self.assertEqual(
            dtypes._resolve_weak_type("bfloat16", precision="64"), "float64"
        )

    def test_respect_weak_type_for_complex64(self):
        self.assertEqual(
            dtypes._respect_weak_type("complex64", True), "complex"
        )

    def test_respect_weak_type_for_complex128(self):
        self.assertEqual(
            dtypes._respect_weak_type("complex128", True), "complex"
        )

    def test_invalid_dtype_for_keras_promotion(self):
        with self.assertRaisesRegex(
            ValueError, "is not a valid dtype for Keras type promotion."
        ):
            dtypes._least_upper_bound("invalid_dtype")

    def test_resolve_weak_type_for_invalid_dtype(self):
        with self.assertRaisesRegex(
            ValueError, "Invalid value for argument `dtype`. Expected one of"
        ):
            dtypes._resolve_weak_type("invalid_dtype")

    def test_resolve_weak_type_for_invalid_precision(self):
        with self.assertRaisesRegex(
            ValueError,
            "Invalid value for argument `precision`. Expected one of",
        ):
            dtypes._resolve_weak_type("int32", precision="invalid_precision")

    def test_cycle_detection_in_make_lattice_upper_bounds(self):
        original_lattice_function = dtypes._type_promotion_lattice

        def mock_lattice():
            lattice = original_lattice_function()
            lattice["int32"].append("float32")
            lattice["float32"].append("int32")
            return lattice

        dtypes._type_promotion_lattice = mock_lattice

        with self.assertRaisesRegex(
            ValueError, "cycle detected in type promotion lattice for node"
        ):
            dtypes._make_lattice_upper_bounds()

        dtypes._type_promotion_lattice = original_lattice_function

    def test_respect_weak_type_for_invalid_dtype(self):
        with self.assertRaisesRegex(
            ValueError, "Invalid value for argument `dtype`. Expected one of"
        ):
            dtypes._respect_weak_type("invalid_dtype", True)

    def test_invalid_dtype_in_least_upper_bound(self):
        invalid_dtype = "non_existent_dtype"
        with self.assertRaisesRegex(
            ValueError, "is not a valid dtype for Keras type promotion"
        ):
            dtypes._least_upper_bound(invalid_dtype)

    def test_empty_lub_in_least_upper_bound(self):
        dtype1 = "float32"
        dtype2 = "int32"
        dtypes._least_upper_bound.cache_clear()
        with patch.dict(
            dtypes.LATTICE_UPPER_BOUNDS,
            {"float32": set(), "int32": set()},
            clear=True,
        ):
            with self.assertRaisesRegex(
                ValueError, "no available implicit dtype promotion path"
            ):
                dtypes._least_upper_bound(dtype1, dtype2)
        dtypes._least_upper_bound.cache_clear()

    def test_valid_dtype_leading_to_single_lub_element(self):
        self.assertEqual(
            dtypes._least_upper_bound("float32", "int32"), "float32"
        )

    def test_valid_dtype_leading_to_keyerror_and_valueerror(self):
        invalid_dtype = "non_existent_dtype"
        with self.assertRaisesRegex(
            ValueError, "is not a valid dtype for Keras type promotion"
        ):
            dtypes._least_upper_bound(invalid_dtype)

    def test_resolve_weak_type_bool(self):
        self.assertEqual(dtypes._resolve_weak_type("bool"), "bool")

    def test_resolve_weak_type_int(self):
        self.assertEqual(
            dtypes._resolve_weak_type("int32", precision="32"), "int32"
        )
        self.assertEqual(
            dtypes._resolve_weak_type("int64", precision="64"), "int64"
        )

    def test_resolve_weak_type_uint(self):
        self.assertEqual(
            dtypes._resolve_weak_type("uint32", precision="32"), "uint32"
        )
        self.assertEqual(
            dtypes._resolve_weak_type("uint64", precision="64"), "uint64"
        )

    def test_resolve_weak_type_float(self):
        self.assertEqual(
            dtypes._resolve_weak_type("float32", precision="32"), "float32"
        )
        self.assertEqual(
            dtypes._resolve_weak_type("float64", precision="64"), "float64"
        )

    def test_least_upper_bound_ensure_order_independence(self):
        # Test to ensure _least_upper_bound is order-independent.
        result1 = dtypes._least_upper_bound("float32", "int32")
        result2 = dtypes._least_upper_bound("int32", "float32")
        self.assertEqual(result1, result2)

    def test_least_upper_bound_single_element(self):
        dtypes.LATTICE_UPPER_BOUNDS["test_dtype"] = {"test_dtype"}
        self.assertEqual(dtypes._least_upper_bound("test_dtype"), "test_dtype")

    def test_least_upper_bound_no_element(self):
        dtypes.LATTICE_UPPER_BOUNDS["test_dtype"] = set()
        with self.assertRaisesRegex(
            ValueError, "no available implicit dtype promotion path"
        ):
            dtypes._least_upper_bound("test_dtype")

    def test_least_upper_bound_with_no_common_upper_bound(self):
        with patch.dict(
            dtypes.LATTICE_UPPER_BOUNDS,
            {"test_dtype1": set(), "test_dtype2": set()},
            clear=True,
        ):
            with self.assertRaisesRegex(
                ValueError, "no available implicit dtype promotion path"
            ):
                dtypes._least_upper_bound("test_dtype1", "test_dtype2")

    def test_invalid_float8_dtype(self):
        with self.assertRaisesRegex(
            ValueError, "There is no implicit conversions from float8 dtypes"
        ):
            result_type("float8_e4m3fn", "bfloat16")
        with self.assertRaisesRegex(
            ValueError, "There is no implicit conversions from float8 dtypes"
        ):
            result_type("float8_e5m2", "bfloat16")

    @parameterized.named_parameters(named_product(dtype=ALL_DTYPES))
    def test_standardize_dtype(self, dtype):
        x = backend.ops.convert_to_tensor(0.0, dtype)
        actual = dtypes.standardize_dtype(x.dtype)
        if dtype is None:
            self.assertEqual(actual, config.floatx())
        else:
            self.assertEqual(actual, dtype)

    @parameterized.named_parameters(named_product(dtype=X64_DTYPES))
    @pytest.mark.skipif(not X64_SUPPORTED, reason="Needs `explicit_x64`.")
    def test_standardize_dtype_x64(self, dtype):
        with x64_mode_scope("explicit_x64"):
            x = backend.ops.convert_to_tensor(0.0, dtype)
            actual = dtypes.standardize_dtype(x.dtype)
            self.assertEqual(actual, dtype)

    def test_standardize_dtype_int(self):
        # TensorFlow keeps int32 variables on the CPU.
        expected = "int64" if config.backend() == "tensorflow" else "int32"
        self.assertEqual(dtypes.standardize_dtype(int), expected)
        self.assertEqual(dtypes.standardize_dtype("int"), expected)

    @pytest.mark.skipif(not ENABLE_X64_SUPPORTED, reason="No enable_x64.")
    def test_standardize_dtype_python_types_enable_x64(self):
        # As in JAX with `jax_enable_x64`.
        with x64_mode_scope("enable_x64"):
            self.assertEqual(dtypes.standardize_dtype(int), "int64")
            self.assertEqual(dtypes.standardize_dtype("int"), "int64")
            self.assertEqual(dtypes.standardize_dtype(float), "float64")
            self.assertEqual(dtypes.standardize_dtype(complex), "complex128")

    def test_result_type_weak_float_under_bfloat16_floatx(self):
        config.set_floatx("bfloat16")
        try:
            self.assertEqual(result_type(float), "bfloat16")
            self.assertEqual(result_type("int32", float), "bfloat16")
            self.assertEqual(dtypes.promote_to_float_dtype("int32"), "bfloat16")
        finally:
            config.set_floatx(None)

    @parameterized.named_parameters(
        ("int32", "int32", "float32", "float32", "float32"),
        ("int64", "int64", "float32", "float64", "float64"),
        ("uint64", "uint64", "float32", "float64", "float64"),
        ("float16", "float16", "float16", "float16", "float16"),
        ("float64", "float64", "float32", "float64", "float64"),
        # Python `int` is int64 in `enable_x64`, as in JAX.
        ("python_int", int, "float32", "float32", "float64"),
    )
    @pytest.mark.skipif(not ENABLE_X64_SUPPORTED, reason="Needs every mode.")
    def test_promote_to_float_dtype(self, dtype, off, explicit_x64, enable_x64):
        with x64_mode_scope("off"):
            self.assertEqual(dtypes.promote_to_float_dtype(dtype), off)
        with x64_mode_scope("explicit_x64"):
            self.assertEqual(dtypes.promote_to_float_dtype(dtype), explicit_x64)
        # `floatx` is float64 there, but ints up to 32 bits give float32.
        with x64_mode_scope("enable_x64"):
            self.assertEqual(dtypes.promote_to_float_dtype(dtype), enable_x64)

    @parameterized.named_parameters(
        ("bool", "bool", "int32", "int64"),
        ("int8", "int8", "int32", "int64"),
        ("int16", "int16", "int32", "int64"),
        ("int32", "int32", "int32", "int64"),
        ("uint8", "uint8", "uint32", "uint64"),
        ("uint16", "uint16", "uint32", "uint64"),
        ("uint32", "uint32", "uint32", "uint64"),
        ("int64", "int64", "int64", "int64"),
        ("uint64", "uint64", "uint64", "uint64"),
        ("float32", "float32", "float32", "float32"),
    )
    def test_accumulator_dtype(self, dtype, expected, expected_int64):
        if config.backend() == "torch" and expected == "uint32":
            # PyTorch accumulates unsigned integers in the signed intx.
            expected, expected_int64 = "int32", "int64"
        self.assertEqual(dtypes.accumulator_dtype(dtype), expected)
        with patch.object(config, "_INTX", "int64"):
            self.assertEqual(dtypes.accumulator_dtype(dtype), expected_int64)

    @parameterized.named_parameters(
        ("int8", "int8", "int8"),
        ("int64", "int64", "int32"),
        ("uint64", "uint64", "uint32"),
        ("float64", "float64", "float32"),
        ("complex128", "complex128", "complex64"),
    )
    @pytest.mark.skipif(
        not X64_SUPPORTED or config.backend() == "tensorflow",
        reason="Needs `off` and `explicit_x64`.",
    )
    def test_canonicalize_dtype(self, dtype, off):
        with x64_mode_scope("off"):
            self.assertEqual(dtypes.canonicalize_dtype(dtype), off)
        with x64_mode_scope("explicit_x64"):
            self.assertEqual(dtypes.canonicalize_dtype(dtype), dtype)

    @pytest.mark.skipif(
        not X64_SUPPORTED or config.backend() == "tensorflow",
        reason="Needs `off`.",
    )
    def test_result_type_with_mixed_widths_in_off(self):
        # As in JAX, a 64-bit input acts as its 32-bit counterpart before the
        # promotion, so `uint64` with `int32` gives `int32`, not `float32`.
        with x64_mode_scope("off"):
            self.assertEqual(result_type("int32", "uint64"), "int32")
            self.assertEqual(result_type("int8", "uint64"), "int32")
            self.assertEqual(result_type("int64", "float32"), "float32")
