import unittest
from unittest import mock

import jax.numpy as jnp
import numpy as np
import pytest

from keras.src import backend
from keras.src import ops
from keras.src import saving
from keras.src import testing
from keras.src.backend import config
from keras.src.backend.common import KerasTensor
from keras.src.backend.common import standardize_dtype
from keras.src.ops import numpy as knp
from keras.src.ops.operation import Operation
from keras.src.testing import op_test_case
from keras.src.testing.op_test_case import X
from keras.src.testing.op_test_case import named_dtype_combinations
from keras.src.testing.test_utils import x64_mode_scope


class Square(Operation):
    """Squares `x`. The subclasses below break one of its properties."""

    def call(self, x):
        return ops.square(x)


class WrongRank(Square):
    def compute_output_spec(self, x):
        return KerasTensor(x.shape + (1,), dtype=x.dtype)


class WrongDtype(Square):
    def compute_output_spec(self, x):
        return KerasTensor(x.shape, dtype="float32")


class NeedsStaticShape(Square):
    def call(self, x):
        if None in x.shape:
            raise ValueError("Needs a static shape")
        return super().call(x)

    def compute_output_spec(self, x):
        if None in x.shape:
            raise ValueError("Needs a static shape")
        return KerasTensor(x.shape, dtype=x.dtype)


class CastsToInt32(Square):
    def call(self, x):
        return ops.cast(ops.square(x), "int32")


class TupleOfOne(Square):
    """Returns a tuple of one tensor eagerly, but one tensor symbolically."""

    def call(self, x):
        return (ops.square(x),)

    def compute_output_spec(self, x):
        return KerasTensor(x.shape, dtype=x.dtype)


class WrongForUint8(Square):
    """Returns `x` itself, not its square, for uint8 inputs."""

    def call(self, x):
        if standardize_dtype(x.dtype) == "uint8":
            return x
        return ops.square(x)


class SquareInBfloat16(Square):
    """Squares in bfloat16, which rounds 27 ** 2 = 729 to 728."""

    def call(self, x):
        return ops.cast(ops.square(x), "bfloat16")


class DataDependent(Square):
    """Branches on a value of `x`, which no compiler can trace."""

    def call(self, x):
        if float(ops.sum(x)) > 0:
            return ops.square(x)
        return x


@saving.register_keras_serializable(package="op_test_case_test")
class NeedsTuple(Operation):
    """Sums over `axis`, which must be a tuple: JSON turns it into a list."""

    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def call(self, x):
        if not isinstance(self.axis, tuple):
            raise TypeError(f"`axis` must be a tuple, got {type(self.axis)}")
        return ops.sum(x, axis=self.axis)


def needs_tuple(x, axis):
    return NeedsTuple(axis)(x)


class RejectsList(Square):
    """Rejects a Python list, as an op that reads `x.dtype` first does."""

    def __call__(self, x):
        if isinstance(x, list):
            raise TypeError("Expected an array or tensor, got a list")
        return super().__call__(x)


class NanGradient(Square):
    """Adds `sqrt` of an exact zero: the value is 0, its gradient is nan."""

    def call(self, x):
        return ops.add(ops.square(x), ops.sqrt(x - x))


class IgnoresDtype(Square):
    """Accepts `dtype=`, but ignores it and returns the input dtype."""

    def __call__(self, x, dtype=None):
        return super().__call__(x)


class IgnoresFloatx(Square):
    """Promotes to `float32`, ignoring `config.floatx()`."""

    def call(self, x):
        return ops.cast(ops.square(x), "float32")

    def compute_output_spec(self, x):
        return KerasTensor(x.shape, dtype="float32")


class Float32Arange(knp.Arange):
    """Claims a float32 output, while `arange(3)` returns int32."""

    def compute_output_spec(self, start, stop=None, step=None):
        return KerasTensor((start,), dtype="float32")


def methods_of(cls):
    return sorted(n for n in dir(cls) if n.startswith("test"))


def outcomes(cls):
    """Runs the tests of `cls`: `{name: passed / skipped: … / failed: …}`."""
    tests = list(unittest.TestLoader().loadTestsFromTestCase(cls))
    result = unittest.TestResult()
    unittest.TestSuite(tests).run(result)
    out = {test._testMethodName: "passed" for test in tests}
    for test, traceback in result.failures + result.errors:
        error = traceback.strip().rsplit("\n", 1)[-1]
        out[test._testMethodName] = f"failed: {error}"
    for test, reason in result.skipped:
        out[test._testMethodName] = f"skipped: {reason}"
    return out


class SquareTest(op_test_case.UnaryOpTest):
    op, op_class = ops.square, Square
    reference_fn, jax_fn = np.square, jnp.square


class OpTestTest(testing.TestCase):
    def test_inherited_tests(self):
        names = methods_of(SquareTest)
        self.assertEqual(
            [n for n in names if "input_dtypes" not in n],
            [
                "test_dtype_argument",
                "test_eager",
                "test_eager_class",
                "test_floatx_bfloat16",
                "test_floatx_float16",
                "test_functional_model",
                "test_gradients",
                "test_input_variants",
                "test_jit",
                "test_serialization",
                "test_symbolic_dynamic",
                "test_symbolic_static",
                "test_tf_graph",
            ],
        )
        self.assertLen([n for n in names if "input_dtypes" in n], 13)
        failed = {
            k: v for k, v in outcomes(SquareTest).items() if "failed" in v
        }
        self.assertEqual(failed, {})

        class Add(op_test_case.BinaryOpTest):
            op, reference_fn, jax_fn = ops.add, np.add, jnp.add

        names = methods_of(Add)
        self.assertLen(
            [n for n in names if "input_dtypes" in n],
            len(named_dtype_combinations(2)),
        )
        self.assertIn("test_python_scalar_types_int8_left", names)
        self.assertIn("test_floatx_python_float_bfloat16", names)
        self.assertIn("test_incompatible_shapes", names)

        class Sum(op_test_case.ReductionOpTest):
            op, reference_fn, jax_fn = ops.sum, np.sum, jnp.sum

        self.assertLen(Sum.cases, 12)
        self.assertEqual(outcomes(Sum)["test_eager"], "passed")

    def test_base_classes_are_not_collected(self):
        for cls in (
            op_test_case.OpTest,
            op_test_case.UnaryOpTest,
            op_test_case.BinaryOpTest,
            op_test_case.ReductionOpTest,
            op_test_case.CreationOpTest,
        ):
            self.assertFalse(cls.__test__)
        self.assertTrue(SquareTest.__test__)

    def test_op_test_marker(self):
        self.assertEqual([m.name for m in SquareTest.pytestmark], ["op_test"])

    def test_override_by_name(self):
        class Case(SquareTest):
            def test_input_dtypes_int8(self):
                self.skipTest("overridden")

        out = outcomes(Case)
        self.assertEqual(out["test_input_dtypes_int8"], "skipped: overridden")
        self.assertEqual(out["test_input_dtypes_uint8"], "passed")

    def test_functions_are_unbound(self):
        case = SquareTest("test_eager")
        self.assertAllClose(case.op(X), case.reference_fn(X))
        self.assertAllClose(case.jax_fn(X), np.square(X))

    def test_16_bit_outputs_use_their_dtype_tolerance(self):
        case = SquareTest("test_eager")
        inputs = (np.array([27], dtype="int32"),)
        case.check_eager(SquareInBfloat16(), np.square, inputs, {})
        with mock.patch.dict(op_test_case._TOLERANCES, clear=True):
            with self.assertRaisesRegex(AssertionError, "Unexpected eager"):
                case.check_eager(SquareInBfloat16(), np.square, inputs, {})

    def test_no_op_class_and_no_arrays(self):
        class Ones(op_test_case.OpTest):
            op, reference_fn = ops.ones, np.ones
            inputs = ((2, 3),)

        no_jit = config.backend() not in ("jax", "torch", "tensorflow")
        self.assertEqual(
            outcomes(Ones),
            {
                "test_eager": "passed",
                "test_eager_class": "skipped: No `op_class`",
                "test_symbolic_static": (
                    "skipped: No array inputs, so no symbolic path"
                ),
                "test_symbolic_dynamic": (
                    "skipped: No array inputs, so no symbolic path"
                ),
                "test_jit": (
                    f"skipped: No JIT compiler on the {config.backend()} "
                    "backend"
                    if no_jit
                    else "passed"
                ),
                "test_functional_model": (
                    "skipped: No array inputs, so no model inputs"
                ),
                "test_serialization": (
                    "skipped: No array inputs, so no model inputs"
                ),
                "test_input_variants": (
                    "skipped: No array inputs, so no input variants"
                ),
                "test_gradients": (
                    "skipped: No array inputs, so no gradients"
                    if backend.SUPPORTS_GRADIENT
                    else f"skipped: No gradients on the {config.backend()} "
                    "backend"
                ),
                "test_dtype_argument": "passed",
                "test_tf_graph": (
                    "skipped: No array inputs, so no unknown dimensions"
                    if config.backend() == "tensorflow"
                    else "skipped: TensorFlow only"
                ),
                "test_floatx_bfloat16": "passed",
                "test_floatx_float16": "passed",
            },
        )

    def test_data_dependent_op_fails_jit(self):
        class Case(op_test_case.OpTest):
            op, reference_fn, inputs = DataDependent(), np.square, (X,)

        out = outcomes(Case)
        self.assertEqual(out["test_eager"], "passed")
        if config.backend() not in ("jax", "torch", "tensorflow"):
            self.assertRegex(out["test_jit"], "^skipped: No JIT compiler")
        else:
            self.assertRegex(out["test_jit"], "^failed: ")

    def test_tuple_argument_lost_in_json_fails(self):
        class Case(op_test_case.OpTest):
            op, op_class, reference_fn = needs_tuple, NeedsTuple, np.sum
            inputs, kwargs = (X,), {"axis": (0,)}

        out = outcomes(Case)
        self.assertEqual(out["test_eager"], "passed")
        self.assertEqual(out["test_eager_class"], "passed")
        self.assertRegex(out["test_serialization"], "^failed: ")

    def test_list_rejected_fails_input_variants(self):
        class Case(op_test_case.OpTest):
            op, reference_fn, inputs = RejectsList(), np.square, (X,)

        out = outcomes(Case)
        self.assertEqual(out["test_eager"], "passed")
        self.assertRegex(
            out["test_input_variants"],
            "^failed: TypeError: Expected an array or tensor, got a list",
        )

    def test_nan_gradient_fails(self):
        class Case(op_test_case.OpTest):
            op, reference_fn, inputs = NanGradient(), np.square, (X,)

        out = outcomes(Case)
        self.assertEqual(out["test_eager"], "passed")
        if not backend.SUPPORTS_GRADIENT:
            self.assertRegex(out["test_gradients"], "^skipped: No gradients")
            return
        self.assertRegex(out["test_gradients"], "^failed: ")
        with self.assertRaisesRegex(
            AssertionError,
            r"Non-finite gradient of input 0 for inputs float32\[2, 3\]",
        ):
            Case("test_eager").check_gradients((X,), {})

    def test_dtype_argument_ignored_fails(self):
        self.assertEqual(
            outcomes(SquareTest)["test_dtype_argument"],
            "skipped: No `dtype` argument",
        )

        class Case(op_test_case.OpTest):
            op, reference_fn, inputs = IgnoresDtype(), np.square, (X,)

        out = outcomes(Case)
        self.assertEqual(out["test_eager"], "passed")
        self.assertRegex(out["test_dtype_argument"], "^failed: ")
        with self.assertRaisesRegex(
            AssertionError, "Received: x.dtype=int32 and dtype=float16"
        ):
            Case("test_eager").check_dtype_argument((X,), {})

    def test_static_shape_required_fails_tf_graph(self):
        class Case(op_test_case.OpTest):
            op, reference_fn, inputs = NeedsStaticShape(), np.square, (X,)

        out = outcomes(Case)
        self.assertEqual(out["test_eager"], "passed")
        if config.backend() == "tensorflow":
            self.assertEqual(out["test_jit"], "passed")
            self.assertRegex(
                out["test_tf_graph"],
                "ValueError: Needs a static shape",
            )
        else:
            self.assertEqual(out["test_tf_graph"], "skipped: TensorFlow only")

    def test_floatx_ignored_fails(self):
        class Case(op_test_case.OpTest):
            op, reference_fn, inputs = IgnoresFloatx(), np.square, (X,)

        out = outcomes(Case)
        self.assertEqual(out["test_eager"], "passed")
        self.assertEqual(out["test_symbolic_static"], "passed")
        self.assertRegex(out["test_floatx_bfloat16"], "^failed: ")
        self.assertRegex(out["test_floatx_float16"], "^failed: ")
        with self.assertRaisesRegex(
            AssertionError, "Float output under floatx=bfloat16"
        ):
            Case("test_eager").check_floatx("bfloat16", (X,), {})
        self.assertEqual(config.floatx(), "float32")

    @pytest.mark.skipif(
        config.backend() not in config._X64_BACKENDS,
        reason="Needs `explicit_x64`.",
    )
    def test_intx_ignored_fails(self):
        class Case(op_test_case.OpTest, op_test_case.IntxOpTest):
            op, reference_fn, inputs = CastsToInt32(), np.square, (X,)

        case = Case("test_intx")
        self.addCleanup(case.doCleanups)  # Restores `intx`.
        # `off` doesn't allow `intx="int64"`.
        with x64_mode_scope("explicit_x64"):
            with self.assertRaisesRegex(AssertionError, "int64"):
                case.test_intx()

    def test_backend_agnostic_variants(self):
        class Case(SquareTest):
            has_backend_agnostic = True

            def test_flag(self):
                self.assertFalse(config._use_backend_agnostic_ops())

            def test_eager_backend_agnostic(self):
                self.assertTrue(config._use_backend_agnostic_ops())
                self.skipTest("overridden")

        out = outcomes(Case)
        self.assertEqual(out["test_flag"], "passed")
        self.assertRegex(out["test_flag_backend_agnostic"], "^failed: ")
        self.assertEqual(out["test_eager"], "passed")
        self.assertEqual(
            out["test_eager_backend_agnostic"], "skipped: overridden"
        )
        self.assertIn("test_input_dtypes_int8_backend_agnostic", out)
        self.assertNotIn("test_serialization_backend_agnostic", out)
        self.assertFalse(config._use_backend_agnostic_ops())

    def test_op_model(self):
        model = op_test_case._op_model(ops.add, (X, X[:1]), {})
        self.assertLen(model.inputs, 2)
        self.assertEqual(model.inputs[1].shape, (1, 3))
        self.assertEqual(model.inputs[1].dtype, "int32")
        self.assertEqual(model.output.shape, (2, 3))
        self.assertAllClose(model([X, X[:1]]), X + X[:1])

    def test_disabled_dynamic_checks_are_skipped(self):
        class Case(op_test_case.OpTest):
            op, reference_fn = NeedsStaticShape(), np.square
            inputs = (X,)
            run_dynamic_shape_checks = False

        out = outcomes(Case)
        self.assertEqual(out["test_symbolic_static"], "passed")
        self.assertEqual(
            out["test_symbolic_dynamic"], "skipped: Disabled by the test"
        )

    def test_wrong_symbolic_rank_fails(self):
        class Case(op_test_case.OpTest):
            op, op_class = WrongRank(), WrongRank
            reference_fn = np.square
            inputs = (X,)

        out = outcomes(Case)
        self.assertEqual(out["test_eager"], "passed")
        self.assertEqual(out["test_eager_class"], "passed")
        self.assertRegex(
            out["test_symbolic_static"],
            r"^failed: AssertionError: Output differs: "
            r"symbolic=int\d\d\[2, 3, 1\], eager=int\d\d\[2, 3\] "
            r"for inputs int32\[2, 3\], kwargs \{\}$",
        )
        # The failing symbolic shapes are added to the error.
        self.assertEqual(
            out["test_symbolic_dynamic"],
            "failed: Symbolic input shapes: [(None, None)]",
        )

    def test_unknown_dim_shapes(self):
        shapes = [(2, 3), (2,)]
        self.assertEqual(
            op_test_case._all_dims_unknown(shapes), [(None, None), (None,)]
        )
        self.assertEqual(
            op_test_case._one_dim_unknown(shapes),
            [
                [(None, 3), (2,)],
                [(2, None), (2,)],
                [(2, 3), (None,)],
            ],
        )

    def test_structure_mismatch_fails(self):
        class Case(op_test_case.OpTest):
            op, reference_fn = TupleOfOne(), np.square
            inputs = (X,)

        out = outcomes(Case)
        self.assertRegex(out["test_eager"], "^failed: ")  # Tuple vs array.
        self.assertRegex(out["test_symbolic_static"], "^failed: ")

    def test_symbolic_dtype_mismatch_fails(self):
        class Case(op_test_case.OpTest):
            op, reference_fn = WrongDtype(), np.square
            inputs = (X,)

        self.assertRegex(
            outcomes(Case)["test_symbolic_static"],
            "^failed: AssertionError: Output differs: symbolic=float32",
        )


class CheckInputDtypesTest(testing.TestCase):
    def test_dtype_mismatch_vs_jax_fails(self):
        class Case(op_test_case.UnaryOpTest):
            op, reference_fn, jax_fn = CastsToInt32(), np.square, jnp.square

        self.assertRegex(
            outcomes(Case)["test_input_dtypes_uint8"],
            r"Output dtype differs from JAX for inputs uint8\[2, 3\]",
        )

    @pytest.mark.skipif(
        config.backend() == "tensorflow",
        reason="TensorFlow has no `x64_mode='off'`",
    )
    def test_capped_op_fails_only_in_explicit_x64(self):
        class Case(op_test_case.UnaryOpTest):
            op, reference_fn, jax_fn = CastsToInt32(), np.square, jnp.square

        with x64_mode_scope("off"):
            off = outcomes(Case)["test_input_dtypes_int64"]
        with x64_mode_scope("explicit_x64"):
            explicit = outcomes(Case)["test_input_dtypes_int64"]
        self.assertNotIn("failed", off)  # JAX also computes in 32 bits.
        self.assertRegex(
            explicit, r"Output dtype differs from JAX for inputs int64\[2, 3\]"
        )

    def test_wrong_values_for_one_dtype_fail(self):
        class Case(op_test_case.UnaryOpTest):
            op, reference_fn, jax_fn = WrongForUint8(), np.square, jnp.square

        case = Case("test_eager")
        case.check_input_dtypes(("int8",))
        with self.assertRaisesRegex(AssertionError, "Unexpected eager output"):
            case.check_input_dtypes(("uint8",))

    def test_inputs_must_fit_the_dtype(self):
        case = SquareTest("test_eager")
        inputs = (np.array([-1, 6]),)
        case.check_input_dtypes(("int8",), inputs, {})
        with self.assertRaisesRegex(AssertionError, r"\[-1, 6\] do not fit"):
            case.check_input_dtypes(("uint8",), inputs, {})
        with self.assertRaisesRegex(AssertionError, "do not fit float16"):
            case.check_input_dtypes(("float16",), (np.array([1e5]),), {})

    def test_skipped_dtype_has_reason(self):
        skipped = {config.backend(): {"int8": "no int8 here"}}
        with mock.patch.dict(op_test_case._SKIPPED_DTYPES, skipped):
            self.assertEqual(
                outcomes(SquareTest)["test_input_dtypes_int8"],
                "skipped: int8: no int8 here",
            )

    def test_dtype_count_mismatch_raises(self):
        case = SquareTest("test_eager")
        with self.assertRaises(ValueError):
            case.check_input_dtypes(("int8",), (X, X), {})

    def test_python_scalar_input(self):
        class Add(op_test_case.BinaryOpTest):
            op, reference_fn, jax_fn = ops.add, np.add, jnp.add

        out = outcomes(Add)
        self.assertEqual(out["test_python_scalar_types_int8_left"], "passed")
        self.assertEqual(out["test_python_scalar_types_int8_right"], "passed")

    def test_creation_op_input_dtypes(self):
        class ArangeTest(op_test_case.CreationOpTest):
            op, op_class = knp.arange, knp.Arange
            reference_fn, jax_fn = np.arange, jnp.arange
            inputs = (3,)

        class WrongSpecTest(ArangeTest):
            op_class = Float32Arange

        self.assertEqual(outcomes(ArangeTest)["test_input_dtypes"], "passed")
        self.assertRegex(
            outcomes(WrongSpecTest)["test_input_dtypes"],
            r"Output differs: symbolic=float32\[3\], eager=int32\[3\]",
        )


class NamedDtypeCombinationsTest(testing.TestCase):
    POOL = (
        "bool",
        "int8",
        "int16",
        "int32",
        "uint8",
        "uint16",
        "uint32",
        "bfloat16",
        "float16",
        "float32",
    )

    def test_shared_pool_counts(self):
        self.assertLen(named_dtype_combinations(1, dtypes=self.POOL), 10)
        self.assertLen(named_dtype_combinations(2, dtypes=self.POOL), 55)
        self.assertLen(
            named_dtype_combinations(2, ordered=True, dtypes=self.POOL), 100
        )

    def test_names_and_values(self):
        cases = named_dtype_combinations(2, dtypes=self.POOL)
        names = [name for name, _ in cases]
        self.assertLen(set(names), len(names))
        self.assertIn("int8_uint32", names)
        self.assertNotIn("uint32_int8", names)
        self.assertIn(("int8_int8", ("int8", "int8")), cases)

    def test_per_input_pools(self):
        pools = [self.POOL, self.POOL[:3]]
        cases = named_dtype_combinations(2, dtypes=pools)
        self.assertLen(cases, 30)
        self.assertEqual(cases, named_dtype_combinations(2, True, pools))
        for _, dtypes in cases:
            self.assertIn(dtypes[1], self.POOL[:3])

    def test_per_input_pools_length_mismatch(self):
        with self.assertRaisesRegex(ValueError, "Expected 2 dtype pools"):
            named_dtype_combinations(2, dtypes=[self.POOL] * 3)

    def test_default_pool(self):
        self.assertLen(named_dtype_combinations(1), 13)
        self.assertLen(named_dtype_combinations(2), 91)
