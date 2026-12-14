import warnings

import pytest
from absl.testing import parameterized

from keras.src import testing
from keras.src.backend import config
from keras.src.testing.test_utils import x64_mode_scope

X64_SUPPORTED = config.backend() in config._X64_BACKENDS
ENABLE_X64_SUPPORTED = X64_SUPPORTED and config.backend() != "tensorflow"
# JAX's 64-bit flags, as a user sets them.
ALLOW = {"jax_explicit_x64_dtypes": "allow"}
ENABLE = {"jax_enable_x64": True}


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
        self.addCleanup(config.set_floatx, config.floatx())
        config.set_floatx("bfloat16")
        with x64_mode_scope("enable_x64"):
            self.assertEqual(config.floatx(), "float64")
            self.assertEqual(config.intx(), "int64")
        # The override applies again outside `enable_x64`.
        self.assertEqual(config.floatx(), "bfloat16")
        self.assertEqual(config.intx(), "int32")

    @pytest.mark.skipif(not ENABLE_X64_SUPPORTED, reason="No enable_x64.")
    def test_setters_in_enable_x64(self):
        self.addCleanup(config.set_floatx, config.floatx())
        self.addCleanup(config.set_intx, config.intx())
        with x64_mode_scope("enable_x64"):
            with self.assertRaisesRegex(ValueError, "`floatx` is 'float64'"):
                config.set_floatx("float32")
            with self.assertRaisesRegex(ValueError, "`intx` is 'int64'"):
                config.set_intx("int32")
            config.set_floatx("float64")
            config.set_intx("int64")
        # They changed nothing outside `enable_x64`.
        self.assertEqual(config.floatx(), "float32")
        self.assertEqual(config.intx(), "int32")

    @pytest.mark.skipif(X64_SUPPORTED, reason="Supported backend.")
    def test_unsupported_backend_raises(self):
        with self.assertRaisesRegex(ValueError, "not supported on the"):
            config.set_x64_mode("explicit_x64")
        self.assertEqual(config.x64_mode(), "off")

    @parameterized.named_parameters(
        # JAX's flags, Keras's mode, JAX's mode afterwards, warning.
        ("no_mode", {}, None, "off", None),
        ("no_mode_allow", ALLOW, None, "explicit_x64", "not set"),
        ("no_mode_enable", ENABLE, None, "enable_x64", "not set"),
        ("no_mode_both", {**ALLOW, **ENABLE}, None, "enable_x64", "not set"),
        ("matching", ALLOW, "explicit_x64", "explicit_x64", None),
        ("sets_allow", {}, "explicit_x64", "explicit_x64", None),
        ("sets_enable", {}, "enable_x64", "enable_x64", None),
        ("allow_off", ALLOW, "off", "explicit_x64", "not match"),
        ("enable_off", ENABLE, "off", "enable_x64", "not match"),
        ("enable_explicit", ENABLE, "explicit_x64", "enable_x64", "not match"),
        ("allow_enable", ALLOW, "enable_x64", "explicit_x64", "not match"),
    )
    @pytest.mark.skipif(config.backend() != "jax", reason="JAX only.")
    def test_reconcile_jax_x64_options(self, flags, mode, jax_mode, warning):
        import jax

        for name in ("jax_enable_x64", "jax_explicit_x64_dtypes"):
            self.addCleanup(jax.config.update, name, getattr(jax.config, name))
        for name, value in flags.items():
            jax.config.update(name, value)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # Keras uses its own mode if set, else the one JAX's flags select.
            self.assertEqual(
                config._reconcile_jax_x64_options(mode), mode or jax_mode
            )
        messages = [str(w.message) for w in caught]
        if warning:
            self.assertLen(messages, 1)
            self.assertIn(warning, messages[0])
        else:
            self.assertEmpty(messages)
        # Keras turns on the flag for its mode only when none is on, and
        # never turns one off.
        allow = jax.config.jax_explicit_x64_dtypes.name == "ALLOW"
        enable = jax.config.jax_enable_x64
        self.assertEqual(
            "enable_x64" if enable else "explicit_x64" if allow else "off",
            jax_mode,
        )


class IntxTest(testing.TestCase):
    def test_default(self):
        self.assertEqual(config.intx(), "int32")

    def test_set_intx(self):
        self.addCleanup(config.set_intx, config.intx())
        config.set_intx("int64")
        self.assertEqual(config.intx(), "int64")

    def test_unknown_value_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown `intx` value"):
            config.set_intx("int16")
