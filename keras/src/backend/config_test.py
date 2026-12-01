import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest
from absl.testing import parameterized

from keras.src import ops
from keras.src import testing
from keras.src import tree
from keras.src.backend import config
from keras.src.backend.common import KerasTensor
from keras.src.backend.common import result_type
from keras.src.backend.common import standardize_dtype
from keras.src.testing.test_utils import x64_mode_scope

X64_SUPPORTED = config.backend() in config._X64_BACKENDS
FLOATS = np.array([[3.0, 1.0, 2.0], [0.0, 5.0, 4.0]], "float32")
BOOLS = np.array([True, False, True])
INT8S = np.array([[1, 2], [3, 4]], "int8")
INT32S = np.array([1, 2, 2, 0], "int32")


class X64ModeTest(testing.TestCase):
    def test_default_mode(self):
        is_tf = config.backend() == "tensorflow"
        self.assertEqual(config.x64_mode(), "explicit_x64" if is_tf else "off")

    @pytest.mark.skipif(not X64_SUPPORTED, reason="Unsupported backend.")
    def test_set_and_restore(self):
        default = config.x64_mode()
        with x64_mode_scope("explicit_x64"):
            self.assertEqual(config.x64_mode(), "explicit_x64")
        self.assertEqual(config.x64_mode(), default)

    @pytest.mark.skipif(
        config.backend() != "tensorflow", reason="TensorFlow only."
    )
    def test_off_raises_on_tensorflow(self):
        with self.assertRaisesRegex(ValueError, "not supported on the tensor"):
            config.set_x64_mode("off")
        self.assertEqual(config.x64_mode(), "explicit_x64")

    def test_unknown_mode_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown `x64_mode`"):
            config.set_x64_mode("bogus")

    def test_enable_x64_is_not_supported_yet(self):
        with self.assertRaisesRegex(ValueError, "not supported yet"):
            config.set_x64_mode("enable_x64")

    @pytest.mark.skipif(X64_SUPPORTED, reason="Supported backend.")
    def test_unsupported_backend_raises(self):
        with self.assertRaisesRegex(ValueError, "not supported on the"):
            config.set_x64_mode("explicit_x64")
        self.assertEqual(config.x64_mode(), "off")

    @pytest.mark.skipif(config.backend() != "jax", reason="JAX only.")
    def test_explicit_x64_sets_jax_flag(self):
        import jax

        previous = jax.config.jax_explicit_x64_dtypes
        try:
            config.set_x64_mode("explicit_x64")
            self.assertEqual(jax.config.jax_explicit_x64_dtypes.name, "ALLOW")
        finally:
            jax.config.update("jax_explicit_x64_dtypes", previous)
            config.set_x64_mode("off")

    @pytest.mark.skipif(config.backend() != "jax", reason="JAX only.")
    def test_matching_jax_flag_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*does not match")
            # The scope sets JAX's flag first, like a user who sets it
            # before calling `set_x64_mode`.
            with x64_mode_scope("explicit_x64"):
                config.set_x64_mode("explicit_x64")

    @parameterized.named_parameters(
        ("allow_off", "jax_explicit_x64_dtypes", "allow", "off", "int32"),
        ("enable_off", "jax_enable_x64", True, "off", "int32"),
        ("enable_explicit", "jax_enable_x64", True, "explicit_x64", "int64"),
    )
    @pytest.mark.skipif(config.backend() != "jax", reason="JAX only.")
    def test_mismatched_jax_flag_warns(self, flag, value, mode, expected):
        import jax

        previous = getattr(jax.config, flag)
        jax.config.update(flag, value)
        try:
            with self.assertWarnsRegex(UserWarning, f"`jax.config.{flag}`"):
                config.set_x64_mode(mode)
            # Keras keeps its own mode and does not follow JAX's flags.
            self.assertEqual(config.x64_mode(), mode)
            self.assertEqual(result_type("int64", "int64"), expected)
        finally:
            jax.config.update(flag, previous)
            config.set_x64_mode("off")


class IntxTest(testing.TestCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(config.set_intx, config.intx())

    def test_default(self):
        self.assertEqual(config.intx(), "int32")

    def test_set_intx(self):
        config.set_intx("int64")
        self.assertEqual(config.intx(), "int64")

    def test_unknown_value_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown `intx` value"):
            config.set_intx("int16")

    @pytest.mark.skipif(not X64_SUPPORTED, reason="Unsupported backend.")
    def test_keras_json(self):
        keras_home = self.get_temp_dir()
        with open(os.path.join(keras_home, "keras.json"), "w") as f:
            json.dump(
                {
                    "backend": config.backend(),
                    "intx": "int64",
                    "x64_mode": "explicit_x64",
                },
                f,
            )
        env = {**os.environ, "KERAS_HOME": keras_home}
        env.pop("KERAS_X64_MODE", None)  # It takes precedence over the file.
        code = (
            "from keras.src.backend import config; "
            "print(config.intx(), config.x64_mode())"
        )
        output = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        self.assertEqual(output.split()[-2:], ["int64", "explicit_x64"])

    @parameterized.named_parameters(
        ("argmax", ops.argmax, (FLOATS,), {}, ["int64"]),
        ("argmin", ops.argmin, (FLOATS,), {}, ["int64"]),
        ("argsort", ops.argsort, (FLOATS,), {}, ["int64"]),
        ("bincount", ops.bincount, (INT32S,), {}, ["int64"]),
        ("count_nonzero", ops.count_nonzero, (FLOATS,), {}, ["int64"]),
        ("cumprod", ops.cumprod, (BOOLS,), {}, ["int64"]),
        ("cumsum", ops.cumsum, (BOOLS,), {}, ["int64"]),
        ("matrix_rank", ops.matrix_rank, (FLOATS[:, :2],), {}, ["int64"]),
        ("nanargmax", ops.nanargmax, (FLOATS,), {}, ["int64"]),
        ("nanargmin", ops.nanargmin, (FLOATS,), {}, ["int64"]),
        ("nancumprod", ops.nancumprod, (BOOLS,), {}, ["int64"]),
        ("nancumsum", ops.nancumsum, (BOOLS,), {}, ["int64"]),
        ("nanprod", ops.nanprod, (INT8S,), {}, ["int64"]),
        ("nansum", ops.nansum, (INT8S,), {}, ["int64"]),
        # 1-D, because PyTorch returns the indices as one tensor.
        ("nonzero", ops.nonzero, (FLOATS[0],), {}, ["int64"]),
        ("prod", ops.prod, (INT8S,), {}, ["int64"]),
        ("sum", ops.sum, (INT8S,), {}, ["int64"]),
        ("trace", ops.trace, (INT8S,), {}, ["int64"]),
        (
            "unique",
            ops.unique,
            (INT32S,),
            {
                "return_index": True,
                "return_inverse": True,
                "return_counts": True,
            },
            ["int32", "int64", "int64", "int64"],
        ),
    )
    @pytest.mark.skipif(not X64_SUPPORTED, reason="Unsupported backend.")
    def test_ops_use_intx(self, op, args, kwargs, expected):
        config.set_intx("int64")
        # JAX computes in 32 bits in `off`.
        with x64_mode_scope("explicit_x64"):
            eager = op(*args, **kwargs)
            specs = [KerasTensor(x.shape, x.dtype) for x in args]
            symbolic = op(*specs, **kwargs)
        eager_dtypes = [standardize_dtype(x.dtype) for x in tree.flatten(eager)]
        self.assertEqual(eager_dtypes, expected)
        self.assertEqual([x.dtype for x in tree.flatten(symbolic)], expected)
