import functools
import inspect
import itertools

import ml_dtypes
import numpy as np
import pytest
from absl.testing import parameterized

from keras.src import backend
from keras.src import layers
from keras.src import models
from keras.src import ops
from keras.src import tree
from keras.src.backend import config
from keras.src.backend.common import KerasTensor
from keras.src.backend.common import is_float_dtype
from keras.src.backend.common import is_int_dtype
from keras.src.backend.common import standardize_dtype
from keras.src.backend.common.dtypes import canonicalize_dtype
from keras.src.models.model import model_from_json
from keras.src.testing.test_case import TestCase
from keras.src.testing.test_utils import jax_x64_scope
from keras.src.testing.test_utils import named_product

# Input dtypes of the dtype tests, the same in every `x64_mode`.
DEFAULT_INPUT_DTYPES = (
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "bfloat16",
    "float16",
    "float32",
    "float64",
)

# Input dtypes the dtype tests skip per backend, with the reason.
_SKIPPED_DTYPES = {
    "torch": {
        "uint16": "Not supported by the torch backend",
        "uint32": "Not supported by the torch backend",
        "uint64": "Not supported by the torch backend",
    },
}

# Tolerance of the value checks when an output or its reference is a 16-bit
# float, whose 8 (bfloat16) or 11 (float16) significant bits round early.
_TOLERANCES = {"bfloat16": 1e-2, "float16": 1e-3}

_IMPLEMENTATION_INDEPENDENT_TESTS = (
    "test_symbolic_dynamic",
    "test_functional_model",
    "test_serialization",
)

# Standard op test inputs: small non-negative ints fit every dtype. `Z`
# broadcasts against `X`.
X = np.array([[1, 2, 3], [3, 2, 1]], dtype="int32")
Y = np.array([[4, 5, 6], [3, 2, 1]], dtype="int32")
Z = np.array([[[1, 2, 3], [3, 2, 1]]], dtype="int32")


def named_dtype_combinations(num_inputs, ordered=False, dtypes=None):
    """Returns `(name, dtypes)` pairs of input dtype combinations.

    `dtypes` is one pool shared by all inputs (default:
    `DEFAULT_INPUT_DTYPES`), giving unordered combinations with same-dtype
    pairs, or every ordered combination if `ordered`; or a list of one pool
    per input, giving their product. Names are the joined dtypes, e.g.
    `"int8_uint32"`. The pairs are valid `named_parameters` entries.
    """
    if dtypes is None:
        dtypes = DEFAULT_INPUT_DTYPES
    if isinstance(dtypes[0], str):
        if ordered:
            combos = itertools.product(dtypes, repeat=num_inputs)
        else:
            combos = itertools.combinations_with_replacement(dtypes, num_inputs)
    elif len(dtypes) != num_inputs:
        raise ValueError(
            f"Expected {num_inputs} dtype pools, one per input. "
            f"Received: {len(dtypes)}."
        )
    else:
        combos = itertools.product(*dtypes)
    return [("_".join(combo), combo) for combo in combos]


class OpTest(TestCase):
    """Standard tests of an op, driven by class attributes.

    A subclass sets the attributes below and inherits the tests:

    - `test_eager`: for every case, the eager outputs equal `reference_fn`.
    - `test_eager_class`: the same, through `op_class(**kwargs)`.
    - `test_symbolic_static`: for every case, the symbolic outputs have the
      structure, dtypes and shapes of the eager outputs.
    - `test_symbolic_dynamic`: the same with every input dimension unknown,
      then with one unknown dimension at a time.
    - `test_jit`: for every case, the op compiled by the backend's JIT gives
      `reference_fn`'s outputs. Skipped on backends without a JIT.
    - `test_functional_model`: for every case, a functional `Model` built
      from `Input`s shaped like the arrays and the op gives `reference_fn`'s
      outputs.
    - `test_serialization`: for every case, the functional `Model` gives
      `reference_fn`'s outputs after a `to_json` / `model_from_json` round
      trip.
    - `test_input_variants`: for every case, the op accepts NumPy arrays,
      `Variable`s and Python lists and gives `reference_fn`'s outputs.
    - `test_gradients`: the gradients of the first case's summed output with
      respect to its arrays, cast to float32, are finite. Skipped on
      backends without autodiff.
    - `test_dtype_argument`: for every case, `dtype=` is honored as a `str`,
      NumPy, `ml_dtypes` and backend dtype. Skipped when the op has no `dtype`
      parameter.
    - `test_tf_graph`: for every case, the op inside `tf.function` with every
      input dimension unknown gives `reference_fn`'s outputs. TensorFlow only.
    - `test_floatx_bfloat16`, `test_floatx_float16`: for every case, under a
      non-default `floatx`, the eager outputs equal `reference_fn`'s, the
      symbolic outputs match the eager ones, and without float inputs, float
      outputs have dtype `floatx`. Skipped in `enable_x64`, where `floatx` is
      float64.

    `UnaryOpTest`, `BinaryOpTest` and `ReductionOpTest` also set the standard
    inputs of their category and add one test per input dtype combination,
    `test_input_dtypes_<dtypes>`: with the arrays of the first case cast to
    `dtypes`, the eager outputs equal `reference_fn`'s, their dtypes equal
    `jax_fn`'s and the symbolic output dtypes equal the eager ones.
    `BinaryOpTest` adds `test_python_scalar_types_<dtype>_<side>` and
    `test_floatx_python_float_<floatx>` for a Python scalar operand, and
    `test_incompatible_shapes`: operands that don't broadcast raise a
    `ValueError`.
    `CreationOpTest`, for an op without array inputs, adds one
    `test_input_dtypes` that checks every case. `IntxOpTest` adds `test_intx`
    for an op whose integer outputs use `keras.config.intx()`.
    Subclass one of them, or `OpTest` for an op that fits neither. Every
    test of a subclass carries the `op_test` mark: `pytest -m op_test`.

    Tensors under test go in `inputs`. `kwargs` are static arguments: they
    are passed unchanged to the op and to both references. A test defined
    on a subclass replaces the inherited one, e.g. to skip one dtype
    combination with a reason.

    With `has_backend_agnostic`, every test also runs as
    `<test>_backend_agnostic`, with the backend-agnostic implementation
    forced, except `test_symbolic_dynamic`, `test_functional_model` and
    `test_serialization`, which would repeat `test_symbolic_static` and
    `test_eager_class`. A `<test>_backend_agnostic` defined on a subclass
    replaces that variant.

    Attributes:
        op: Function form of the op, e.g. `knp.add`.
        op_class: `Operation` class, e.g. `knp.Add`. `None` skips its test.
        reference_fn: NumPy reference, e.g. `np.add`.
        jax_fn: JAX reference for the output dtypes.
        inputs: Tuple of NumPy arrays and Python scalars passed to the op.
        kwargs: Static keyword arguments of the op.
        cases: `{name: (inputs, kwargs)}` to test several inputs instead.
        atol: Absolute tolerance of the eager tests.
        rtol: Relative tolerance of the eager tests.
        run_dynamic_shape_checks: Disable for ops that need static sizes.
        has_backend_agnostic: Also test the backend-agnostic implementation.
    """

    __test__ = False  # Not collected by pytest; subclasses that set `op` are.
    pytestmark = [pytest.mark.op_test]
    op = None
    op_class = None
    reference_fn = None
    jax_fn = None
    inputs = ()
    kwargs = {}
    cases = None
    atol = 1e-6
    rtol = 1e-6
    run_dynamic_shape_checks = True
    has_backend_agnostic = False

    def __init_subclass__(cls, **class_kwargs):
        super().__init_subclass__(**class_kwargs)
        cls.__test__ = cls.op is not None
        for name in ("op", "reference_fn", "jax_fn"):
            fn = cls.__dict__.get(name)
            if callable(fn) and not isinstance(fn, staticmethod):
                # A function stored on a class binds `self` when read from
                # an instance; `staticmethod` keeps `self.op` a plain call.
                setattr(cls, name, staticmethod(fn))
        if cls.has_backend_agnostic:
            for name in dir(cls):
                if (
                    name.startswith("test")
                    and not name.endswith("_backend_agnostic")
                    and name not in _IMPLEMENTATION_INDEPENDENT_TESTS
                ):
                    variant = f"{name}_backend_agnostic"
                    test = cls.__dict__.get(variant, getattr(cls, name))
                    setattr(cls, variant, _with_backend_agnostic(test))

    def _cases(self):
        return self.cases or {"": (self.inputs, self.kwargs)}

    def _first_case(self):
        return next(iter(self._cases().values()))

    def test_eager(self):
        for inputs, kwargs in self._cases().values():
            self.check_eager(self.op, self.reference_fn, inputs, kwargs)

    def test_eager_class(self):
        if self.op_class is None:
            self.skipTest("No `op_class`")
        for inputs, kwargs in self._cases().values():
            op = self.op_class(**kwargs)
            reference_fn = functools.partial(self.reference_fn, **kwargs)
            self.check_eager(op, reference_fn, inputs, {})

    def test_symbolic_static(self):
        for inputs, kwargs in self._cases().values():
            self.check_symbolic(inputs, kwargs)

    def test_symbolic_dynamic(self):
        if not self.run_dynamic_shape_checks:
            self.skipTest("Disabled by the test")
        for inputs, kwargs in self._cases().values():
            shapes = [x.shape for x in _arrays(inputs)]
            variants = [_all_dims_unknown(shapes)] + _one_dim_unknown(shapes)
            for symbolic_shapes in variants:
                try:
                    self.check_symbolic(inputs, kwargs, symbolic_shapes)
                except Exception as e:
                    e.add_note(f"Symbolic input shapes: {symbolic_shapes}")
                    raise

    def test_jit(self):
        if config.backend() not in ("jax", "tensorflow", "torch"):
            self.skipTest(f"No JIT compiler on the {config.backend()} backend")
        for inputs, kwargs in self._cases().values():
            self.check_jit(inputs, kwargs)

    def test_functional_model(self):
        for inputs, kwargs in self._cases().values():
            self.check_functional_model(inputs, kwargs)

    def test_serialization(self):
        for inputs, kwargs in self._cases().values():
            self.check_serialization(inputs, kwargs)

    def test_input_variants(self):
        for inputs, kwargs in self._cases().values():
            self.check_input_variants(inputs, kwargs)

    def test_gradients(self):
        if not backend.SUPPORTS_GRADIENT:
            self.skipTest(f"No gradients on the {config.backend()} backend")
        self.check_gradients(*self._first_case())

    def test_dtype_argument(self):
        if "dtype" not in inspect.signature(self.op).parameters:
            self.skipTest("No `dtype` argument")
        for inputs, kwargs in self._cases().values():
            self.check_dtype_argument(inputs, kwargs)

    def test_tf_graph(self):
        if config.backend() != "tensorflow":
            self.skipTest("TensorFlow only")
        for inputs, kwargs in self._cases().values():
            self.check_tf_graph(inputs, kwargs)

    @parameterized.named_parameters(
        ("bfloat16", "bfloat16"), ("float16", "float16")
    )
    def test_floatx(self, floatx):
        for inputs, kwargs in self._cases().values():
            self.check_floatx(floatx, inputs, kwargs)

    def assertOutputsClose(self, outputs, expected, msg):
        """Asserts `outputs` have the structure and values of `expected`.

        The tolerance is `atol` and `rtol`, or that of `_TOLERANCES` when an
        output or its reference is a 16-bit float and it is looser.
        """
        tree.assert_same_structure(outputs, expected)
        for output, expected_output in zip(
            tree.flatten(outputs), tree.flatten(expected)
        ):
            dtype_tolerance = max(
                _TOLERANCES.get(standardize_dtype(output.dtype), 0),
                _TOLERANCES.get(
                    standardize_dtype(np.asarray(expected_output).dtype), 0
                ),
            )
            self.assertAllClose(
                output,
                expected_output,
                atol=max(self.atol, dtype_tolerance),
                rtol=max(self.rtol, dtype_tolerance),
                msg=msg,
            )

    def check_eager(self, op, reference_fn, inputs, kwargs):
        """Checks the structure and values of the eager outputs.

        `reference_fn` gets the arrays in the dtypes the op computes in, e.g.
        uint64 as uint32 in `"off"`, so both wrap around alike.
        """
        outputs = op(*_map_arrays(_to_tensor_with_dtype, inputs), **kwargs)
        expected = reference_fn(*_map_arrays(_as_computed, inputs), **kwargs)
        self.assertOutputsClose(
            outputs,
            expected,
            f"Unexpected eager output for {_describe(inputs, kwargs)}",
        )

    def check_jit(self, inputs, kwargs):
        """Checks the compiled op against `reference_fn`."""
        fn = _array_function(self.op, inputs, kwargs)
        tensors = [_to_tensor_with_dtype(x) for x in _arrays(inputs)]
        self.assertOutputsClose(
            _jit(fn)(*tensors),
            self.reference_fn(*inputs, **kwargs),
            f"Compiled output differs for {_describe(inputs, kwargs)}",
        )

    def check_functional_model(self, inputs, kwargs):
        """Checks the op inside a functional `Model` against `reference_fn`."""
        arrays = _arrays(inputs)
        if not arrays:
            self.skipTest("No array inputs, so no model inputs")
        model = _op_model(self.op, inputs, kwargs)
        self.assertOutputsClose(
            model(arrays),
            self.reference_fn(*inputs, **kwargs),
            f"Unexpected model output for {_describe(inputs, kwargs)}",
        )

    def check_serialization(self, inputs, kwargs):
        """Checks a functional `Model` of the op survives `to_json`."""
        arrays = _arrays(inputs)
        if not arrays:
            self.skipTest("No array inputs, so no model inputs")
        model = _op_model(self.op, inputs, kwargs)
        revived = model_from_json(model.to_json())
        self.assertEqual(revived.to_json(), model.to_json())
        self.assertOutputsClose(
            revived(arrays),
            self.reference_fn(*inputs, **kwargs),
            f"Output changed by JSON for {_describe(inputs, kwargs)}",
        )

    def check_input_variants(self, inputs, kwargs):
        """Checks the op on NumPy arrays, `Variable`s and Python lists."""
        if not _arrays(inputs):
            self.skipTest("No array inputs, so no input variants")
        expected = self.reference_fn(*inputs, **kwargs)
        for variant in (np.asarray, _as_variable, np.ndarray.tolist):
            variant_inputs = _map_arrays(variant, inputs)
            self.assertOutputsClose(
                self.op(*variant_inputs, **kwargs),
                expected,
                f"Unexpected output for {variant.__name__} inputs, "
                f"{_describe(inputs, kwargs)}",
            )

    def check_gradients(self, inputs, kwargs):
        """Checks the gradients with respect to the arrays are finite.

        The arrays are cast to float32 and the summed output is
        differentiated with respect to each of them.
        """
        arrays = [x.astype("float32") for x in _arrays(inputs)]
        if not arrays:
            self.skipTest("No array inputs, so no gradients")
        inputs = _with_arrays(inputs, arrays)
        fn = _array_function(self.op, inputs, kwargs)
        tensors = [_to_tensor_with_dtype(x) for x in arrays]
        if not any(map(is_float_dtype, _dtypes_of(fn(*tensors)))):
            self.skipTest("No float outputs, so no gradients")
        grads = ops.grad(fn, argnums=tuple(range(len(arrays))))(*tensors)
        for i, grad in enumerate(grads):
            grad = ops.convert_to_numpy(grad)
            self.assertTrue(
                np.isfinite(grad).all(),
                f"Non-finite gradient of input {i} for "
                f"{_describe(inputs, kwargs)}: {grad.tolist()}. If the op is "
                "not differentiable there, put a differentiable case first: "
                "`test_gradients` uses the first case.",
            )

    def check_dtype_argument(self, inputs, kwargs):
        """Checks `dtype=` as a str, NumPy, `ml_dtypes` and backend dtype."""
        tensors = _map_arrays(_to_tensor_with_dtype, inputs)
        backend_float16 = ops.convert_to_tensor(0, dtype="float16").dtype
        for dtype in (
            "float16",
            np.float16,
            ml_dtypes.bfloat16,
            backend_float16,
        ):
            outputs = self.op(*tensors, **kwargs, dtype=dtype)
            for out in tree.flatten(outputs):
                self.assertDType(out, dtype)
            if _arrays(inputs):
                self.check_symbolic(inputs, {**kwargs, "dtype": dtype})

    def check_tf_graph(self, inputs, kwargs):
        """Checks the op in `tf.function` with every input dimension unknown."""
        import tensorflow as tf

        arrays = _arrays(inputs)
        if not arrays:
            self.skipTest("No array inputs, so no unknown dimensions")
        fn = _array_function(self.op, inputs, kwargs)
        tensors = [_to_tensor_with_dtype(x) for x in arrays]
        signature = [
            tf.TensorSpec((None,) * len(t.shape), t.dtype) for t in tensors
        ]
        compiled = tf.function(fn, input_signature=signature)
        self.assertOutputsClose(
            compiled(*tensors),
            self.reference_fn(*inputs, **kwargs),
            f"TF graph output differs for {_describe(inputs, kwargs)}",
        )

    def check_floatx(self, floatx, inputs, kwargs):
        """Checks the op under a non-default `floatx`.

        The eager outputs must equal `reference_fn`'s and the symbolic ones.
        Without float array inputs, float outputs must have dtype `floatx`.
        """
        if config.x64_mode() == "enable_x64":
            self.skipTest("`floatx` is float64 in `enable_x64`")
        config.set_floatx(floatx)
        try:
            self.check_eager(self.op, self.reference_fn, inputs, kwargs)
            if _arrays(inputs):
                self.check_symbolic(inputs, kwargs)
            if not any(is_float_dtype(x.dtype) for x in _arrays(inputs)):
                outputs = self.op(
                    *_map_arrays(_to_tensor_with_dtype, inputs), **kwargs
                )
                for dtype in filter(is_float_dtype, _dtypes_of(outputs)):
                    self.assertEqual(
                        dtype,
                        floatx,
                        f"Float output under floatx={floatx} for "
                        f"{_describe(inputs, kwargs)}",
                    )
        finally:
            config.set_floatx(None)

    def check_symbolic(self, inputs, kwargs, symbolic_shapes=None):
        """Checks the symbolic outputs against the eager ones.

        `symbolic_shapes` has one shape per array input, with `None` for the
        unknown dimensions; by default the arrays' shapes. The symbolic
        outputs must have the structure and dtypes of the eager outputs, and
        their known dimensions. Without array inputs, the symbolic outputs
        come from `op_class`'s `compute_output_spec`.
        """
        arrays = _arrays(inputs)
        if arrays:
            if symbolic_shapes is None:
                symbolic_shapes = [x.shape for x in arrays]
            tensors = [_to_tensor_with_dtype(x) for x in arrays]
            keras_tensors = [  # With the dtypes Keras gave the arrays.
                KerasTensor(shape, dtype=standardize_dtype(t.dtype))
                for shape, t in zip(symbolic_shapes, tensors, strict=True)
            ]
            symbolic_inputs = _with_arrays(inputs, keras_tensors)
            symbolic = self.op(*symbolic_inputs, **kwargs)
            eager = self.op(*_with_arrays(inputs, tensors), **kwargs)
        elif self.op_class is not None:  # No tensor to trace: ask the spec.
            symbolic_inputs = inputs
            symbolic = self.op_class(**kwargs).compute_output_spec(*inputs)
            eager = self.op(*inputs, **kwargs)
        else:
            self.skipTest("No array inputs, so no symbolic path")
        msg = (
            f"Output differs: symbolic={_format_specs(symbolic)}, "
            f"eager={_format_specs(eager)} "
            f"for {_describe(symbolic_inputs, kwargs)}"
        )
        tree.assert_same_structure(symbolic, eager)
        for symbolic_output, eager_output in zip(
            tree.flatten(symbolic), tree.flatten(eager)
        ):
            if not _symbolic_matches(symbolic_output, eager_output):
                self.fail(msg)

    def check_input_dtypes(
        self, dtypes, inputs=None, kwargs=None, expected_dtypes=None
    ):
        """Checks the op with the array inputs cast to `dtypes`.

        `inputs` and `kwargs` default to the first case. The inputs must fit
        `dtypes`. The eager outputs must equal `reference_fn`'s, and the
        symbolic output dtypes must equal the eager ones. The output dtypes
        must equal `expected_dtypes`, by default those of `jax_fn` run in the
        JAX mode matching `keras.config.x64_mode()`. Pass `expected_dtypes`
        where JAX contradicts its own promotion rules.
        """
        if inputs is None:
            inputs, kwargs = self._first_case()
        skipped = _SKIPPED_DTYPES.get(config.backend(), {})
        for dtype in dtypes:
            if dtype in skipped:
                self.skipTest(f"{dtype}: {skipped[dtype]}")
        for x, dtype in zip(_arrays(inputs), dtypes, strict=True):
            self.assertTrue(
                _fits(x, dtype),
                f"Input values in [{x.min()}, {x.max()}] do not fit {dtype}",
            )
        arrays = [x.astype(d) for x, d in zip(_arrays(inputs), dtypes)]
        inputs = _with_arrays(inputs, arrays)
        self.check_eager(self.op, self.reference_fn, inputs, kwargs)
        outputs = self.op(*_map_arrays(_to_tensor_with_dtype, inputs), **kwargs)
        if expected_dtypes is None:
            with jax_x64_scope(config.x64_mode()):
                jax_outputs = self.jax_fn(
                    *_map_arrays(_to_jax_array_with_dtype, inputs), **kwargs
                )
            expected_dtypes = _dtypes_of(jax_outputs)
        self.assertEqual(
            _dtypes_of(outputs),
            list(expected_dtypes),
            f"Output dtype differs from JAX for {_describe(inputs, kwargs)}",
        )
        if _arrays(inputs) or self.op_class is not None:  # Else no spec.
            self.check_symbolic(inputs, kwargs)


class UnaryOpTest(OpTest):
    """`OpTest` of an elementwise unary op, on the standard input `X`."""

    inputs = (X,)

    @parameterized.named_parameters(named_dtype_combinations(1))
    def test_input_dtypes(self, dtypes):
        self.check_input_dtypes(dtypes)


class BinaryOpTest(OpTest):
    """`OpTest` of an elementwise binary op: broadcasting, Python scalars."""

    cases = {"same_shape": ((X, Y), {}), "broadcast": ((X, Z), {})}

    @parameterized.named_parameters(named_dtype_combinations(2))
    def test_input_dtypes(self, dtypes):
        self.check_input_dtypes(dtypes)

    @parameterized.named_parameters(
        named_product(dtype=DEFAULT_INPUT_DTYPES, scalar_side=["left", "right"])
    )
    def test_python_scalar_types(self, dtype, scalar_side):
        (x, _), kwargs = self._first_case()
        for scalar in (1, 1.0):
            inputs = (scalar, x) if scalar_side == "left" else (x, scalar)
            self.check_input_dtypes((dtype,), inputs, kwargs)

    @parameterized.named_parameters(
        ("bfloat16", "bfloat16"), ("float16", "float16")
    )
    def test_floatx_python_float(self, floatx):
        (x, _), kwargs = self._first_case()
        for inputs in ((x, 1.0), (1.0, x)):
            self.check_floatx(floatx, inputs, kwargs)

    def test_incompatible_shapes(self):
        with self.assertRaises(ValueError):
            self.op(KerasTensor((2, 3)), KerasTensor((2, 3, 4)))


class ReductionOpTest(UnaryOpTest):
    """`OpTest` of a reduction over `axis`, with and without `keepdims`."""

    cases = {
        f"{name}_keepdims" if keepdims else name: (
            (X,),
            {"axis": axis, "keepdims": keepdims},
        )
        for name, axis in [
            ("all", None),
            ("axis0", 0),
            ("axis1", 1),
            ("last", -1),
            ("axes01", (0, 1)),
            ("no_axis", ()),  # Reduces over no axis: the output is the input.
        ]
        for keepdims in (False, True)
    }


class CreationOpTest(OpTest):
    """`OpTest` of an op without array inputs, e.g. `arange`."""

    def test_input_dtypes(self):
        # The Python arguments of each case set its output dtype.
        for inputs, kwargs in self._cases().values():
            self.check_input_dtypes((), inputs, kwargs)


class IntxOpTest:
    """Adds `test_intx` to the `OpTest` of an op whose integers use `intx`.

    It is not a `TestCase` by itself: list it after the `OpTest` base, as in
    `class SumTest(ReductionOpTest, IntxOpTest)`.

    `test_intx`: for every case, under `keras.config.set_intx("int64")`, the
    symbolic outputs match the eager ones and the integer outputs are int64.
    Skipped in `"off"`, which doesn't allow `intx="int64"`; the
    `explicit_x64` op tests cover it.
    """

    def test_intx(self):
        if config.x64_mode() == "off":
            self.skipTest("`off` doesn't allow `intx='int64'`")
        self.addCleanup(config.set_intx, None)
        config.set_intx("int64")
        for inputs, kwargs in self._cases().values():
            self.check_symbolic(inputs, kwargs)
            outputs = self.op(
                *_map_arrays(_to_tensor_with_dtype, inputs), **kwargs
            )
            for dtype in filter(is_int_dtype, _dtypes_of(outputs)):
                self.assertEqual(dtype, "int64", _describe(inputs, kwargs))


def _with_backend_agnostic(test):
    """`test` run with the backend-agnostic implementation forced."""

    @functools.wraps(test)
    def wrapper(self):
        self.addCleanup(
            config._set_use_backend_agnostic_ops,
            config._use_backend_agnostic_ops(),
        )
        config._set_use_backend_agnostic_ops(True)
        test(self)

    return wrapper


def _arrays(inputs):
    """The NumPy arrays among `inputs`; the other inputs are Python scalars."""
    return [x for x in inputs if isinstance(x, np.ndarray)]


def _map_arrays(fn, inputs):
    """Applies `fn` to the arrays among `inputs`; scalars pass through."""
    return tuple(fn(x) if isinstance(x, np.ndarray) else x for x in inputs)


def _to_tensor_with_dtype(x):
    """`x` as a tensor of its own dtype, named so JAX keeps 64 bits."""
    return ops.convert_to_tensor(x, dtype=standardize_dtype(x.dtype))


def _as_computed(x):
    """`x` in the dtype ops compute it in, e.g. uint32 for uint64 in `off`."""
    return x.astype(canonicalize_dtype(x.dtype))


def _to_jax_array_with_dtype(x):
    """`x` as a JAX array of its own dtype, named so JAX keeps 64 bits."""
    import jax.numpy as jnp

    return jnp.asarray(x, dtype=x.dtype)


def _fits(x, dtype):
    """Whether the values of `x` are within the limits of `dtype`."""
    kind = np.dtype(dtype).kind
    if kind == "b":  # Every value casts to a bool.
        return True
    # `ml_dtypes.finfo` also covers bfloat16, whose NumPy kind is "V".
    info = np.iinfo(dtype) if kind in "iu" else ml_dtypes.finfo(dtype)
    return info.min <= x.min() and x.max() <= info.max


def _array_function(op, inputs, kwargs):
    """`op` as a function of the arrays among `inputs`; the rest is fixed."""

    def fn(*arrays):
        return op(*_with_arrays(inputs, arrays), **kwargs)

    return fn


def _jit(fn):
    """`fn` compiled by the backend's JIT, with no fallback to eager."""
    if config.backend() == "jax":
        import jax

        return jax.jit(fn)
    if config.backend() == "tensorflow":
        import tensorflow as tf

        return tf.function(fn, jit_compile=True)
    if config.backend() == "torch":
        import torch

        torch._dynamo.reset()  # Every case compiles anew; the cache holds 8.
        return torch.compile(fn, fullgraph=True)
    raise ValueError(f"Unsupported backend for JIT: {config.backend()}")


def _op_model(op, inputs, kwargs):
    """A functional `Model` applying `op` to `Input`s shaped like the arrays."""
    model_inputs = [
        layers.Input(batch_shape=x.shape, dtype=x.dtype)
        for x in _arrays(inputs)
    ]
    outputs = op(*_with_arrays(inputs, model_inputs), **kwargs)
    return models.Model(model_inputs, outputs)


def _as_variable(x):
    """`x` as a `Variable`, non-trainable so torch accepts integer dtypes."""
    return backend.Variable(x, trainable=False)


def _with_arrays(inputs, arrays):
    """`inputs` with its arrays replaced by `arrays`, in order."""
    arrays = iter(arrays)
    return tuple(
        next(arrays) if isinstance(x, np.ndarray) else x for x in inputs
    )


def _dtypes_of(outputs):
    return [standardize_dtype(x.dtype) for x in tree.flatten(outputs)]


def _symbolic_matches(symbolic, eager):
    """Whether a `KerasTensor` has the dtype and known dims of a tensor."""
    return (
        isinstance(symbolic, KerasTensor)
        and symbolic.dtype == standardize_dtype(eager.dtype)
        and len(symbolic.shape) == len(eager.shape)
        and all(s in (None, e) for s, e in zip(symbolic.shape, eager.shape))
    )


def _all_dims_unknown(shapes):
    return [(None,) * len(shape) for shape in shapes]


def _one_dim_unknown(shapes):
    """Every way of making one dimension of one of `shapes` unknown."""
    variants = []
    for i, shape in enumerate(shapes):
        for d in range(len(shape)):
            unknown = shape[:d] + (None,) + shape[d + 1 :]
            variants.append(shapes[:i] + [unknown] + shapes[i + 1 :])
    return variants


def _format_specs(values):
    """Describes inputs or outputs for messages, e.g. `int32[2, 3], 1.0`."""
    return ", ".join(
        f"{standardize_dtype(x.dtype)}{list(x.shape)}"
        if hasattr(x, "shape")
        else repr(x)
        for x in tree.flatten(values)
    )


def _describe(inputs, kwargs):
    return f"inputs {_format_specs(inputs)}, kwargs {kwargs}"
