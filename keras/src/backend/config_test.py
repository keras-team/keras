import importlib.util
import os
import subprocess
import sys
import warnings
from unittest import mock

import pytest
from absl.testing import parameterized

from keras.src import testing
from keras.src.backend import config
from keras.src.backend.common import result_type
from keras.src.testing.test_utils import x64_mode_scope

X64_SUPPORTED = config.backend() in config._X64_BACKENDS
ENABLE_X64_SUPPORTED = X64_SUPPORTED and config.backend() != "tensorflow"


class CheckBackendInstalledTest(testing.TestCase):
    @parameterized.parameters(
        ("jax", "`jax`", "jax"),
        ("numpy", "`scipy` and `jax`", "scipy jax"),
        ("tensorflow", "`tensorflow`", "tensorflow"),
        ("torch", "`torch`", "torch"),
    )
    def test_missing_packages_raise(self, name, names, packages):
        with mock.patch.object(config, "_is_installed", return_value=False):
            with self.assertRaisesRegex(
                ImportError,
                f"The {name} backend needs {names},.*"
                f"`pip install {packages}`.*`KERAS_BACKEND`",
            ):
                config._check_backend_installed(name)

    def test_only_missing_packages_are_named(self):
        with mock.patch.object(
            config, "_is_installed", lambda package: package != "jax"
        ):
            with self.assertRaisesRegex(
                ImportError, "needs `jax`,.*`pip install jax`"
            ):
                config._check_backend_installed("numpy")

    def test_pluggable_backend_is_not_checked(self):
        with mock.patch.object(config, "_is_installed") as is_installed:
            config._check_backend_installed("mlx")
        is_installed.assert_not_called()

    def test_is_installed(self):
        name = "keras_test_fake_package"
        with mock.patch.object(importlib.util, "find_spec", return_value=None):
            self.assertFalse(config._is_installed(name))
        with mock.patch.dict(sys.modules, {name: None}):
            self.assertFalse(config._is_installed(name))
        # A loaded module without `__spec__` makes `find_spec` raise.
        with mock.patch.dict(sys.modules, {name: mock.Mock(__spec__=None)}):
            self.assertTrue(config._is_installed(name))

    def test_import_keras_without_backend(self):
        # A `None` entry in `sys.modules` makes `torch` look uninstalled.
        code = "import sys; sys.modules['torch'] = None; import keras"
        env = dict(
            os.environ, KERAS_BACKEND="torch", KERAS_HOME=self.get_temp_dir()
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            "ImportError: The torch backend needs `torch`", result.stderr
        )


class X64ModeTest(testing.TestCase):
    def setUp(self):
        super().setUp()
        # keras.json may set floatx, which `enable_x64` rejects.
        self.enterContext(mock.patch.multiple(config, _FLOATX=None, _INTX=None))

    def test_default_mode(self):
        is_tf = config.backend() == "tensorflow"
        self.assertEqual(config.x64_mode(), "explicit_x64" if is_tf else "off")

    @pytest.mark.skipif(not X64_SUPPORTED, reason="Unsupported backend.")
    def test_set_and_restore(self):
        default = config.x64_mode()
        with x64_mode_scope("explicit_x64"):
            self.assertEqual(config.x64_mode(), "explicit_x64")
        self.assertEqual(config.x64_mode(), default)

    @parameterized.named_parameters(
        ("off", "off"), ("enable_x64", "enable_x64")
    )
    @pytest.mark.skipif(
        config.backend() != "tensorflow", reason="TensorFlow only."
    )
    def test_raises_on_tensorflow(self, mode):
        with self.assertRaisesRegex(ValueError, "not supported on the tensor"):
            config.set_x64_mode(mode)
        self.assertEqual(config.x64_mode(), "explicit_x64")

    def test_unknown_mode_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown `x64_mode`"):
            config.set_x64_mode("bogus")

    @pytest.mark.skipif(not ENABLE_X64_SUPPORTED, reason="No enable_x64.")
    def test_floatx_and_intx_in_enable_x64(self):
        with x64_mode_scope("enable_x64"):
            self.assertEqual(config.floatx(), "float64")
            self.assertEqual(config.intx(), "int64")
        self.assertEqual(config.floatx(), "float32")
        self.assertEqual(config.intx(), "int32")

    @pytest.mark.skipif(not ENABLE_X64_SUPPORTED, reason="No enable_x64.")
    def test_setters_in_enable_x64(self):
        with x64_mode_scope("enable_x64"):
            with self.assertRaisesRegex(ValueError, "allow `floatx='float32'`"):
                config.set_floatx("float32")
            with self.assertRaisesRegex(ValueError, "allow `intx='int32'`"):
                config.set_intx("int32")
            config.set_floatx("float64")
            config.set_intx("int64")
        # The scope restores them.
        self.assertEqual(config.floatx(), "float32")
        self.assertEqual(config.intx(), "int32")

    @pytest.mark.skipif(config.backend() == "tensorflow", reason="No `off`.")
    def test_setters_in_off(self):
        with x64_mode_scope("off"):
            with self.assertRaisesRegex(ValueError, "allow `floatx='float64'`"):
                config.set_floatx("float64")
            with self.assertRaisesRegex(ValueError, "allow `intx='int64'`"):
                config.set_intx("int64")

    @pytest.mark.skipif(not ENABLE_X64_SUPPORTED, reason="No enable_x64.")
    def test_set_x64_mode_checks_floatx_and_intx(self):
        with x64_mode_scope("explicit_x64"):
            config.set_floatx("float64")
            config.set_x64_mode("enable_x64")
            # Keras doesn't replace the user's float64: it raises.
            with self.assertRaisesRegex(ValueError, "allow `floatx='float64'`"):
                config.set_x64_mode("off")
            self.assertEqual(config.x64_mode(), "enable_x64")
            config.set_floatx(None)
            config.set_x64_mode("off")
            self.assertEqual(config.floatx(), "float32")
            config.set_intx("int32")
            with self.assertRaisesRegex(ValueError, "allow `intx='int32'`"):
                config.set_x64_mode("enable_x64")

    @pytest.mark.skipif(not ENABLE_X64_SUPPORTED, reason="No enable_x64.")
    def test_error_says_where_the_value_comes_from(self):
        with x64_mode_scope("explicit_x64"):
            config.set_floatx("float64")
            with self.assertRaisesRegex(
                ValueError, r"\(from `keras.config.set_floatx\(\)`\)"
            ):
                config.set_x64_mode("off")
            # As if read from keras.json at import.
            with mock.patch.multiple(
                config, _INTX="int32", _INTX_SOURCE="from `keras.json`"
            ):
                with self.assertRaisesRegex(
                    ValueError, r"`intx='int32'` \(from `keras.json`\)"
                ):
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
    def test_enable_x64_sets_jax_flag(self):
        import jax

        previous = jax.config.jax_enable_x64
        try:
            config.set_x64_mode("enable_x64")
            self.assertTrue(jax.config.jax_enable_x64)
        finally:
            jax.config.update("jax_enable_x64", previous)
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
        (
            "allow_enable",
            "jax_explicit_x64_dtypes",
            "allow",
            "enable_x64",
            "int64",
        ),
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

    @parameterized.named_parameters(
        ("no_flag", {}, "off"),
        ("allow", {"jax_explicit_x64_dtypes": "allow"}, "explicit_x64"),
        ("enable", {"jax_enable_x64": True}, "enable_x64"),
        (
            "both",
            {"jax_enable_x64": True, "jax_explicit_x64_dtypes": "allow"},
            "enable_x64",
        ),
    )
    @pytest.mark.skipif(config.backend() != "jax", reason="JAX only.")
    def test_reconcile_jax_x64_options(self, flags, expected):
        # With no Keras mode set, Keras follows JAX's flags at import.
        import jax

        previous = {flag: getattr(jax.config, flag) for flag in flags}
        try:
            for flag, value in flags.items():
                jax.config.update(flag, value)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertEqual(
                    config._reconcile_jax_x64_options(None), expected
                )
            messages = [str(w.message) for w in caught]
            self.assertEqual(
                any("is not set, so Keras uses" in m for m in messages),
                bool(flags),
            )
        finally:
            for flag, value in previous.items():
                jax.config.update(flag, value)


class IntxTest(testing.TestCase):
    def test_default(self):
        self.assertEqual(config.intx(), "int32")

    @pytest.mark.skipif(not X64_SUPPORTED, reason="Needs `explicit_x64`.")
    def test_set_intx(self):
        # `off` doesn't allow `intx="int64"`. The scope restores it.
        with x64_mode_scope("explicit_x64"):
            config.set_intx("int64")
            self.assertEqual(config.intx(), "int64")

    def test_unknown_value_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown `intx` value"):
            config.set_intx("int16")
