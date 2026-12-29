"""Conformance of every quantizable layer to every mode it supports.

`SUPPORTED` is the written (mode, layer) table: a change to the support
matrix is a change to this table. Every supported pair runs the same
stages: the life cycle (including `.keras`, `.weights.h5`, and
`from_config` with `set_weights` round trips), LoRA, the dtype policy
setter, the input gradient, and the TF SavedModel export. The reversible
lookups also run the reverse call with a soft cap. The calibration modes
refuse `quantize` on one layer, which stays float, and also run through
`Model.quantize`. Every other pair is refused before the layer changes.

The table holds the third-party layers of `quantization_test_utils`: a
layer outside Keras that follows the quantization protocol runs every
stage with every mode it lists whose geometry the mode handles, and the
calibration modes also run on it through `Model.quantize`. The ternary
mode handles only a 2-D kernel, so it refuses `Pointwise1D` before the
layer changes. `ReleasedProtocolLayer` covers a layer on the per-layer
protocol of Keras 3.12-3.15.
"""

import os
import random

import numpy as np
import pytest
from absl.testing import parameterized

from keras.src import backend
from keras.src import dtype_policies
from keras.src import export
from keras.src import layers
from keras.src import models
from keras.src import ops
from keras.src import saving
from keras.src import testing
from keras.src.backend.common import standardize_dtype
from keras.src.quantizers import strategy_registry
from keras.src.quantizers.quantization_config import Int4QuantizationConfig
from keras.src.quantizers.quantization_config import Int8QuantizationConfig
from keras.src.quantizers.quantization_test_utils import CALIBRATION_MODES
from keras.src.quantizers.quantization_test_utils import CUSTOM_OBJECTS
from keras.src.quantizers.quantization_test_utils import LAYERS
from keras.src.quantizers.quantization_test_utils import ReleasedProtocolLayer
from keras.src.quantizers.quantization_test_utils import assert_calibrated
from keras.src.quantizers.quantization_test_utils import build_layer
from keras.src.quantizers.quantization_test_utils import calibrate_layer
from keras.src.quantizers.quantization_test_utils import calibration_config
from keras.src.quantizers.quantization_test_utils import input_gradient
from keras.src.quantizers.quantization_test_utils import layer_inputs
from keras.src.quantizers.quantization_test_utils import policy_built
from keras.src.quantizers.quantization_test_utils import tiny_calibration_model
from keras.src.quantizers.quantization_test_utils import token_dataset
from keras.src.quantizers.quantizers import abs_max_quantize
from keras.src.testing import test_utils


class ModeCase:
    """One row of the mode table.

    Args:
        policy: The expected policy fragment before `_from_<source>` (e.g.
            `"int4/4"`, `"awq/4/4"`). The registered mode is the segment
            before the first `"/"`.
        make_config: Returns the config to quantize with.
        max_error: The largest relative output error against the float
            layer, or `None` for no bound.
    """

    def __init__(self, policy, make_config, max_error):
        self.mode = policy.partition("/")[0]
        self.policy_name = f"{policy}_from_float32"
        self.make_config = make_config
        self.max_error = max_error


MODES = {
    "int8": ModeCase("int8", lambda: None, 0.05),
    "int8_weight_only": ModeCase(
        "int8",
        lambda: Int8QuantizationConfig(activation_quantizer=None),
        0.05,
    ),
    "int4_per_channel": ModeCase(
        "int4/-1", lambda: Int4QuantizationConfig(block_size=-1), 0.3
    ),
    "int4_grouped": ModeCase(
        "int4/4", lambda: Int4QuantizationConfig(block_size=4), 0.3
    ),
    "float8": ModeCase("float8", lambda: None, 0.2),
    "ternary": ModeCase("ternary", lambda: None, None),
    "gptq": ModeCase(
        "gptq/4/4", lambda: calibration_config("gptq", group_size=4), 0.3
    ),
    "awq": ModeCase(
        "awq/4/4",
        lambda: calibration_config("awq", group_size=4, num_grid_points=5),
        0.3,
    ),
}

PROJECTIONS = ["dense", "einsum", "einsum_permuted", "einsum_batched"]
LOOKUPS = ["embedding", "reversible_tied", "reversible_untied"]
THIRD_PARTY_PROJECTIONS = ["permuted_dense", "pointwise"]
THIRD_PARTY_LOOKUPS = ["token_table"]
ALL_PROJECTIONS = PROJECTIONS + THIRD_PARTY_PROJECTIONS
ALL_LOOKUPS = LOOKUPS + THIRD_PARTY_LOOKUPS

# The support matrix, written out.
SUPPORTED = {
    "int8": ALL_PROJECTIONS + ALL_LOOKUPS,
    "int8_weight_only": ALL_PROJECTIONS + ALL_LOOKUPS,
    "int4_per_channel": ALL_PROJECTIONS + ALL_LOOKUPS,
    "int4_grouped": ALL_PROJECTIONS + ALL_LOOKUPS,
    "float8": ALL_PROJECTIONS,
    # `pointwise` lists ternary, but its kernel is 3-D.
    "ternary": ["dense", "ternary_dense", "permuted_dense"],
    "gptq": ALL_PROJECTIONS,
    "awq": ALL_PROJECTIONS,
}


def _pairs(keep=None, *, supported=True):
    return [
        dict(
            testcase_name=f"{mode_name}_{kind}", mode_name=mode_name, kind=kind
        )
        for mode_name in MODES
        for kind in LAYERS
        if (kind in SUPPORTED[mode_name]) == supported
        and (keep is None or keep(mode_name, kind))
    ]


PAIRS = _pairs()
REFUSED = _pairs(supported=False)
CALIBRATED_PAIRS = _pairs(lambda m, k: MODES[m].mode in CALIBRATION_MODES)
# `int8_weight_only` shares the `int8_from_float32` policy name with W8A8
# `int8`, so assigning that policy string cannot select weight-only mode.
POLICY_PAIRS = _pairs(
    lambda m, k: (
        MODES[m].mode not in CALIBRATION_MODES and m != "int8_weight_only"
    )
)
LORA_PAIRS = _pairs(
    lambda m, k: (
        MODES[m].mode not in ("float8", "ternary") and k != "ternary_dense"
    )
)
LORA_REFUSED_PAIRS = _pairs(
    lambda m, k: MODES[m].mode in ("float8", "ternary") and k != "ternary_dense"
)
PROJECTION_PAIRS = _pairs(lambda m, k: not LAYERS[k].is_lookup)
REVERSIBLE_PAIRS = _pairs(lambda m, k: k.startswith("reversible"))


def _skip_known_gaps(test, mode_name, kind):
    """Skips a pair with a known defect."""
    if (
        mode_name == "int8"
        and kind == "einsum_batched"
        and backend.backend() == "jax"
        and not testing.jax_uses_tpu()
    ):
        test.skipTest(
            "`jnp.einsum` on int8 operands with "
            "`preferred_element_type=int32` gives wrong values on XLA:CPU "
            "and XLA:GPU for an equation with a batch axis."
        )


def _quantize(layer, case, x):
    """Quantizes `layer` with `case`, calibrating it on `x` if needed."""
    config = case.make_config()
    if case.mode in CALIBRATION_MODES:
        calibrate_layer(layer, config, x)
    else:
        layer.quantize(case.mode, config=config)


def _twin(kind, layer):
    """A float layer of row `kind` with `layer`'s weights."""
    twin = build_layer(kind)
    twin.set_weights(layer.get_weights())
    return twin


def _numpy(x):
    return ops.convert_to_numpy(x)


def _relative_error(y, reference):
    return np.linalg.norm(y - reference) / np.linalg.norm(reference)


def _snapshot(layer):
    """The layer's variables and their values."""
    return [(v, _numpy(v).copy()) for v in layer.weights]


def _store(layer):
    store = {}
    layer.save_own_variables(store)
    return {key: _numpy(value) for key, value in store.items()}


def _variable_table(layer):
    return sorted(
        (v.name, tuple(v.shape), standardize_dtype(v.dtype))
        for v in layer.weights
    )


def _int8_reference_inputs(x):
    """Inputs rounded and dequantized with default per-row int8 abs-max."""
    codes, scale = abs_max_quantize(x, axis=-1)
    return ops.divide(ops.cast(codes, "float32"), scale)


def _set_lora_factors(layer, weight_name, scale):
    rng = np.random.default_rng(1)
    factors = []
    for factor in ("a", "b"):
        variable = getattr(layer, f"lora_{weight_name}_{factor}")
        value = (scale * rng.standard_normal(variable.shape)).astype(
            standardize_dtype(variable.dtype)
        )
        variable.assign(value)
        factors.append(value)
    return tuple(factors)


def _dequantized(strategy, layer):
    """The real-valued weight that the layer's codes store."""
    return _numpy(strategy.quantized_weights(layer)[0].dequantize("float32"))


def _assert_round_trips(test, layer, x, y, name):
    """`layer` reloads from `.keras`, `.weights.h5`, and `set_weights`."""
    model = models.Sequential([layer])
    model(x)
    temp_dir = test.get_temp_dir()
    path = os.path.join(temp_dir, "model.keras")
    model.save(path)
    loaded = saving.load_model(path, custom_objects=CUSTOM_OBJECTS)
    test.assertEqual(loaded.layers[0].dtype_policy.name, name)
    test.assertAllClose(loaded(x), y)
    path = os.path.join(temp_dir, "model.weights.h5")
    model.save_weights(path)
    fresh = models.Sequential([policy_built(layer)])
    fresh(x)
    fresh.load_weights(path)
    test.assertAllClose(fresh(x), y)
    from_weights = policy_built(layer)
    from_weights.set_weights(layer.get_weights())
    test.assertAllClose(from_weights(x), y)
    if layer.variable_serialization_spec is not None:
        for reloaded in (loaded.layers[0], fresh.layers[0], from_weights):
            test_utils.assert_serialized_variables_equal(test, layer, reloaded)


@pytest.mark.skipif(
    testing.tensorflow_uses_gpu(), reason="Segfault on Tensorflow GPU"
)
class QuantizationConformanceTest(testing.TestCase):
    def setUp(self):
        super().setUp()
        # Keras initializers draw default seeds from Python's `random` module.
        self.addCleanup(random.setstate, random.getstate())
        random.seed(123)

    def _assert_unchanged(self, layer, before):
        """`layer` holds the variables of `before`, with the same values."""
        self.assertEqual(len(layer.weights), len(before))
        for variable, (expected, value) in zip(layer.weights, before):
            self.assertIs(variable, expected)
            self.assertAllEqual(variable, value)

    def test_table_covers_every_registered_mode(self):
        self.assertEqual(set(SUPPORTED), set(MODES))
        self.assertEqual(set().union(*SUPPORTED.values()), set(LAYERS))
        modes = {case.mode for case in MODES.values()}
        self.assertEqual(modes, set(strategy_registry.registered_modes()))
        for mode in modes:
            strategy = strategy_registry.get_strategy(mode)
            self.assertEqual(strategy.owns_weight_storage, mode != "float8")
            self.assertEqual(
                strategy.supports_lora, mode not in ("float8", "ternary")
            )

    @parameterized.named_parameters(PAIRS)
    def test_life_cycle(self, mode_name, kind):
        _skip_known_gaps(self, mode_name, kind)
        case = MODES[mode_name]
        weight_name = LAYERS[kind].weight_name
        strategy = strategy_registry.get_strategy(case.mode)
        rng = np.random.default_rng(0)
        layer = build_layer(kind)
        float_shape = tuple(getattr(layer, f"_{weight_name}").shape)
        needs_twin = case.mode != "float8" and kind != "ternary_dense"
        float_weights = layer.get_weights() if needs_twin else None
        x = layer_inputs(kind, rng)
        y_float = _numpy(layer(x))

        _quantize(layer, case, x)
        self.assertEqual(layer.quantization_mode, case.mode)
        # The policy name matches the expected fragment and parses back.
        name = case.policy_name
        self.assertEqual(layer.dtype_policy.name, name)
        self.assertEqual(dtype_policies.get(name).name, name)
        if case.mode in CALIBRATION_MODES:
            # The policy name gives the bit width and the group size, so a
            # calibrated layer keeps no config, in memory or serialized.
            assert_calibrated(self, layer, case.mode)
            self.assertIsNone(layer.get_config()["quantization_config"])
        if mode_name == "int8_weight_only" and (
            not LAYERS[kind].is_lookup or kind.startswith("reversible")
        ):
            self.assertIsNone(layer.inputs_quantizer)

        y = _numpy(layer(x))
        self.assertEqual(y.shape, y_float.shape)
        if case.max_error is not None:
            self.assertLess(_relative_error(y, y_float), case.max_error)
        if kind == "ternary_dense":
            # Quantizing freezes the forward value of the ternary kernel.
            self.assertAllClose(y, y_float, atol=1e-5, rtol=1e-5)

        views = strategy.quantized_weights(layer)
        if case.mode != "float8":
            self.assertLen(views, 2 if kind == "reversible_untied" else 1)
            dequantized = [view.dequantize("float32") for view in views]
            for view, value in zip(views, dequantized):
                self.assertEqual(tuple(value.shape), view.shape)
            self.assertEqual(views[0].shape, float_shape)
            if needs_twin:
                twin = build_layer(kind)
                twin.set_weights(float_weights)
                getattr(twin, f"_{weight_name}").assign(dequantized[0])
                # A lookup never quantizes its integer inputs.
                ref_x = (
                    _int8_reference_inputs(x)
                    if mode_name == "int8" and not LAYERS[kind].is_lookup
                    else x
                )
                self.assertAllClose(
                    y, twin(ref_x), atol=1e-5, rtol=1e-5, tpu_atol=1e-2
                )
        else:
            self.assertEqual(views, ())

        # The store is positional, in the spec's order.
        store = _store(layer)
        stored = test_utils.serialized_variable_names(layer)
        self.assertEqual(list(store), [str(i) for i in range(len(stored))])
        for index, entry in enumerate(stored):
            self.assertAllEqual(
                store[str(index)],
                test_utils.serialized_variable(layer, entry),
                msg=entry,
            )

        # A layer built under the policy holds the same variables and
        # reads the store back.
        restored = policy_built(layer)
        self.assertEqual(restored.dtype_policy.name, name)
        self.assertEqual(_variable_table(restored), _variable_table(layer))
        restored.load_own_variables(store)
        test_utils.assert_serialized_variables_equal(self, layer, restored)
        self.assertAllClose(restored(x), y)

        _assert_round_trips(self, layer, x, y, name)

    @parameterized.named_parameters(LORA_PAIRS)
    def test_lora(self, mode_name, kind):
        _skip_known_gaps(self, mode_name, kind)
        case = MODES[mode_name]
        weight_name = LAYERS[kind].weight_name
        strategy = strategy_registry.get_strategy(case.mode)
        rng = np.random.default_rng(0)
        layer = build_layer(kind)
        x = layer_inputs(kind, rng)
        twin = _twin(kind, layer)
        _quantize(layer, case, x)

        # Use a non-unit lora_alpha / lora_rank ratio (1.5) and compare
        # against adding the explicit update to the float twin.
        rank, alpha = 2, 3
        before = _numpy(layer(x))
        layer.enable_lora(rank, lora_alpha=alpha)
        a, b = _set_lora_factors(layer, weight_name, scale=0.3)
        delta = _numpy(layer(x)) - before
        self.assertGreater(np.abs(delta).max(), 0)

        update = (alpha / rank) * (a @ b)
        before_twin = _numpy(twin(x))
        getattr(twin, f"_{weight_name}").assign_add(update)
        self.assertAllClose(
            delta,
            _numpy(twin(x)) - before_twin,
            atol=1e-5,
            rtol=1e-5,
            tpu_atol=1e-2,
        )

        # A merged save loads into a layer without LoRA, and its weight
        # carries the update. A calibration mode rounds onto its calibrated
        # grid, which clips the update at the range of each group; this
        # update is large against a group of 4, so the save warns.
        weight = _dequantized(strategy, layer)
        merged = policy_built(layer)
        if case.mode in CALIBRATION_MODES:
            with self.assertWarnsRegex(UserWarning, "clipped"):
                store = _store(layer)
        else:
            store = _store(layer)
        merged.load_own_variables(store)
        self.assertFalse(merged.lora_enabled)
        error = _dequantized(strategy, merged) - weight - update
        if case.mode in CALIBRATION_MODES:
            # The merged weight is still closer to the quantized weight
            # plus the update than the quantized weight is.
            self.assertLess(np.linalg.norm(error), np.linalg.norm(update))
        else:
            # The merge encodes the merged weight with a fresh scale, so
            # each entry is within half a code step of it.
            step = _numpy(strategy.quantized_weights(merged)[0].step_size())
            atol = 1e-2 if testing.uses_tpu() else 1e-5
            self.assertLessEqual(np.max(np.abs(error) - 0.5 * step), atol)

    @parameterized.named_parameters(LORA_REFUSED_PAIRS)
    def test_lora_refused(self, mode_name, kind):
        _skip_known_gaps(self, mode_name, kind)
        case = MODES[mode_name]
        rng = np.random.default_rng(0)
        x = layer_inputs(kind, rng)
        # Refused in either order, before the layer changes.
        message = f"lora is not currently supported with {case.mode.upper()}"
        lora_first = build_layer(kind)
        lora_first.enable_lora(2)
        before = _snapshot(lora_first)
        with self.assertRaisesRegex(NotImplementedError, message):
            _quantize(lora_first, case, x)
        self.assertIsNone(lora_first.quantization_mode)
        self._assert_unchanged(lora_first, before)

        layer = build_layer(kind)
        _quantize(layer, case, x)
        before = _snapshot(layer)
        with self.assertRaisesRegex(NotImplementedError, message):
            layer.enable_lora(2)
        self.assertFalse(layer.lora_enabled)
        self._assert_unchanged(layer, before)

    @parameterized.named_parameters(REFUSED)
    def test_unsupported_pair_is_refused_before_any_change(
        self, mode_name, kind
    ):
        case = MODES[mode_name]
        layer = build_layer(kind)
        before = _snapshot(layer)
        with self.assertRaises(NotImplementedError):
            layer.quantize(case.mode, config=case.make_config())
        self.assertIsNone(layer.quantization_mode)
        self.assertIsNone(layer.quantization_config)
        self._assert_unchanged(layer, before)

    @parameterized.named_parameters(REVERSIBLE_PAIRS)
    def test_reverse_call_and_soft_cap(self, mode_name, kind):
        case = MODES[mode_name]
        strategy = strategy_registry.get_strategy(case.mode)
        rng = np.random.default_rng(0)
        capped = build_layer(kind, logit_soft_cap=2.0)
        plain = build_layer(kind)
        plain.set_weights(capped.get_weights())
        hidden = (5.0 * rng.standard_normal((4, 8))).astype("float32")
        y_float = _numpy(plain(hidden, reverse=True))
        _quantize(capped, case, None)
        _quantize(plain, case, None)

        logits = _numpy(plain(hidden, reverse=True))
        self.assertAllClose(
            capped(hidden, reverse=True),
            2.0 * np.tanh(logits / 2.0),
            atol=1e-5,
            rtol=1e-5,
        )
        views = strategy.quantized_weights(plain)
        if kind == "reversible_untied":
            table = _numpy(views[1].dequantize("float32"))
        else:
            table = _numpy(views[0].dequantize("float32")).T
        ref_hidden = (
            _numpy(_int8_reference_inputs(hidden))
            if mode_name == "int8"
            else hidden
        )
        self.assertAllClose(
            logits, ref_hidden @ table, atol=1e-4, rtol=1e-5, tpu_atol=1e-2
        )
        self.assertEqual(logits.shape, y_float.shape)
        self.assertLess(_relative_error(logits, y_float), case.max_error)

    @parameterized.named_parameters(POLICY_PAIRS)
    def test_policy_setter(self, mode_name, kind):
        _skip_known_gaps(self, mode_name, kind)
        case = MODES[mode_name]
        rng = np.random.default_rng(0)
        layer = build_layer(kind)
        twin = _twin(kind, layer)
        x = layer_inputs(kind, rng)
        _quantize(layer, case, x)
        name = case.policy_name

        # Setting the policy on a built float layer quantizes it with the
        # policy's parameters.
        twin.dtype_policy = name
        self.assertEqual(twin.quantization_mode, case.mode)
        self.assertEqual(twin.dtype_policy.name, name)
        if case.mode == "int4":
            view = twin._quantized_weight()
            expected_group = 4 if mode_name == "int4_grouped" else None
            self.assertEqual(view.scheme.group_size, expected_group)
            if expected_group is None:
                self.assertIsNone(view.zero_point)
        store, twin_store = _store(layer), _store(twin)
        self.assertEqual(list(twin_store), list(store))
        for key, value in store.items():
            self.assertAllEqual(twin_store[key], value, msg=key)
        self.assertAllClose(twin(x), layer(x))

    @parameterized.named_parameters(CALIBRATED_PAIRS)
    def test_policy_setter_refuses_calibration_modes(self, mode_name, kind):
        # Assigning a calibration policy raises and leaves the layer float,
        # with its existing weight variables, values, policy and mode
        # unchanged.
        case = MODES[mode_name]
        layer = build_layer(kind)
        before = _snapshot(layer)
        with self.assertRaisesRegex(ValueError, "Implicitly enabling"):
            layer.dtype_policy = case.policy_name
        self._assert_unchanged(layer, before)
        self.assertEqual(layer.dtype_policy.name, "float32")
        self.assertIsNone(layer.quantization_mode)

    @parameterized.named_parameters(CALIBRATED_PAIRS)
    def test_layer_quantize_refuses_calibration_modes(self, mode_name, kind):
        # A calibration mode needs the run of `Model.quantize`; one layer
        # on its own is refused and stays float.
        case = MODES[mode_name]
        layer = build_layer(kind)
        before = _snapshot(layer)
        with self.assertRaisesRegex(ValueError, r"model\.quantize"):
            layer.quantize(case.mode, config=case.make_config())
        self.assertIsNone(layer.quantization_mode)
        self.assertIsNone(layer.quantization_config)
        self._assert_unchanged(layer, before)

    @parameterized.named_parameters(PROJECTION_PAIRS)
    @pytest.mark.requires_trainable_backend
    def test_input_gradient(self, mode_name, kind):
        _skip_known_gaps(self, mode_name, kind)
        case = MODES[mode_name]
        if case.mode == "float8" and backend.backend() == "tensorflow":
            self.skipTest(
                "The float8 custom gradient fails under an eager TensorFlow "
                "gradient tape."
            )
        strategy = strategy_registry.get_strategy(case.mode)
        rng = np.random.default_rng(0)
        layer = build_layer(kind)
        reference = _twin(kind, layer)
        x = layer_inputs(kind, rng)
        upstream = ops.convert_to_tensor(
            rng.choice([-1.0, 1.0], size=tuple(reference(x).shape)).astype(
                "float32"
            )
        )

        def gradient_of(target):
            return input_gradient(
                lambda v: ops.multiply(target(v), upstream), x
            )

        _quantize(layer, case, x)
        gradient = gradient_of(layer)

        if case.mode != "float8" and kind != "ternary_dense":
            # The gradient flows through the dequantized weight, whatever
            # the forward pass does with the inputs.
            weight = strategy.quantized_weights(layer)[0]
            reference._kernel.assign(weight.dequantize("float32"))
        elif case.mode == "float8":
            # Default float8 scales are 1.0 and ±1 upstream values are exact
            # in float8_e5m2, so only the kernel's e4m3fn rounding differs.
            reference._kernel.assign(
                ops.cast(
                    ops.cast(reference._kernel, "float8_e4m3fn"), "float32"
                )
            )
        tpu_atol = None if kind == "ternary_dense" else 1e-2
        self.assertAllClose(
            gradient,
            gradient_of(reference),
            atol=1e-5,
            rtol=1e-5,
            tpu_atol=tpu_atol,
        )

    @parameterized.named_parameters(PAIRS)
    @pytest.mark.skipif(
        backend.backend() != "tensorflow",
        reason="The TF SavedModel export needs TensorFlow.",
    )
    def test_tf_saved_model_export(self, mode_name, kind):
        _skip_known_gaps(self, mode_name, kind)
        case = MODES[mode_name]
        rng = np.random.default_rng(0)
        layer = build_layer(kind)
        x = layer_inputs(kind, rng)
        _quantize(layer, case, x)
        # The export signature takes its dtype from the input.
        inputs = layers.Input(x.shape[1:], dtype=str(x.dtype))
        model = models.Sequential([inputs, layer])
        y = model(x)
        path = os.path.join(self.get_temp_dir(), "exported_model")
        model.export(path, format="tf_saved_model")
        reloaded = export.TFSMLayer(path)
        self.assertAllClose(reloaded(x), y)

    @parameterized.named_parameters(CALIBRATED_PAIRS)
    @pytest.mark.requires_trainable_backend
    def test_calibration_through_model_quantize(self, mode_name, kind):
        case = MODES[mode_name]
        input_shape = LAYERS[kind].input_shape
        sequence_length = input_shape[1] if len(input_shape) == 3 else 3
        layer = LAYERS[kind].make()
        # Every layer of the table has 6 outputs per position.
        model, structure = tiny_calibration_model(
            [layer, layers.Reshape((sequence_length, 6))],
            sequence_length=sequence_length,
            embed_dim=input_shape[-1],
        )
        rng = np.random.default_rng(0)
        dataset = token_dataset(4, sequence_length, 48, rng)
        x = np.concatenate(dataset, axis=0)
        y_float = _numpy(model(x))
        config = case.make_config()
        config.dataset = dataset
        config.tokenizer = lambda text: text
        config.num_samples = 4
        config.sequence_length = sequence_length
        config.quantization_layer_structure = structure

        model.quantize(case.mode, config=config, verbose=False)
        assert_calibrated(self, layer, case.mode)
        # Calibrated: the layer holds codes, not its float kernel.
        self.assertIsNotNone(layer._quantized_weight())
        y = _numpy(model(x))
        self.assertLess(_relative_error(y, y_float), case.max_error)
        path = os.path.join(self.get_temp_dir(), "model.keras")
        model.save(path)
        loaded = saving.load_model(path, custom_objects=CUSTOM_OBJECTS)
        self.assertAllClose(loaded(x), y)


@pytest.mark.skipif(
    testing.tensorflow_uses_gpu(), reason="Segfault on Tensorflow GPU"
)
class ReleasedProtocolTest(testing.TestCase):
    """A layer that implements `quantize` itself, as released layers do."""

    def test_quantize_call_setter_save_load(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((4, 8)).astype("float32")
        layer = ReleasedProtocolLayer()
        layer.build((None, 8))
        y_float = _numpy(layer(x))

        layer.quantize("int8")
        self.assertTrue(layer._is_quantized)
        self.assertEqual(layer.quantization_mode, "int8")
        self.assertEqual(layer.dtype_policy.name, "int8_from_float32")
        # The forward pass is the layer's own `quantized_call`.
        layer.scale.assign(np.array([1.0, 2.0, 3.0], "float32"))
        y = _numpy(layer(x))
        self.assertAllClose(y, y_float * np.array([1.0, 2.0, 3.0]))
        with self.assertRaisesRegex(ValueError, "already quantized"):
            layer.quantize("int8")

        # The dtype policy setter quantizes a built float layer.
        other = ReleasedProtocolLayer()
        other.build((None, 8))
        other.dtype_policy = "int8_from_float32"
        self.assertTrue(other._is_quantized)
        self.assertEqual(other.quantization_mode, "int8")
        self.assertLen(other.weights, 2)

        # A layer built from the policy reads the store, and the saved
        # model files load.
        restored = policy_built(layer)
        restored.load_own_variables(_store(layer))
        self.assertAllClose(restored(x), y)
        _assert_round_trips(self, layer, x, y, "int8_from_float32")

        # `Model.quantize` calls the layer's own `quantize`.
        model = models.Sequential([layers.Input((8,)), ReleasedProtocolLayer()])
        report = model.quantize("int8", verbose=False)
        self.assertEqual(model.layers[0].quantization_mode, "int8")
        self.assertLen(report.quantized, 1)
