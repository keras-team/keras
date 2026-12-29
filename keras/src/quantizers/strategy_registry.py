"""Registry of quantization strategies, one per mode.

A layer's dtype policy names its quantization mode: `"int4/128_from_float32"`
is mode `"int4"` with a block size of 128. The registry maps each mode to one
`QuantizationStrategy`. `Layer.quantize`, `Layer.quantized_build` and
`Layer.quantized_call` look up the strategy of the layer's mode and delegate
to it. The strategy reads the layer through its quantization geometry
(`Layer._quantization_geometry()`, `keras.src.quantizers.geometry`), and int8
and int4 then call their handler for the geometry's family
(`GeometryDispatchStrategy` in `keras.src.quantizers.modes.common`). A mode
that stores integer codes reads them back through a `QuantizedWeight`
(`keras.src.quantizers.quantized_weight`). The registry is internal API
(`keras.src.quantizers`), and its set of modes is closed:
`keras.src.quantizers.modes` registers the built-in modes, and Keras supports
no other modes. Layers stay open: a layer, built-in or custom, opts in to the
built-in modes through `_quantization_geometry()` and
`variable_serialization_spec`. The spec lists the modes the layer supports
and, for each mode, the variables it stores in checkpoint order.
`keras.src.quantizers.geometry` ("Making a layer quantizable") lists what such
a layer defines.

This module is the single dispatch point for quantization behavior. Each
quantization mode (`"int8"`, `"int4"`, `"float8"`, `"ternary"`,
`"gptq"`, `"awq"`) is implemented by one `QuantizationStrategy` that
owns:

- the mode's config class and default-config resolution,
- the policy-string codec: routing a `"int4/128"`-style string to its
  dtype-policy class, and naming policies after quantization (each policy
  class parses its own grammar),
- the mode's math: the `build`/`call`/`quantize` methods create the mode's
  variables, run its forward pass, and compute its quantized values against
  the layer's quantization geometry (`keras.src.quantizers.geometry`);
  `encode` turns a float weight into the stored form, and
  `quantized_weight` reads the stored variables back through a
  `QuantizedWeight` (`keras.src.quantizers.quantized_weight`),
- per-layer hyperparameter resolution (block size, weight bits, group size),
- the model-level run (`model_run`: the calibration run of GPTQ and AWQ).

A policy string names a mode only through the grammar
`<mode>[/<params>]_from_<source>`, so a mode name never captures a plain
dtype policy name such as `"int8"`.

`keras.src.dtype_policies` imports this module on first use, because the
mode modules import the policy classes. `keras.src.layers.layer` imports
this module at module level, so this module must not import layers.
"""

from collections.abc import Collection

from keras.src import ops

_MODE_TO_STRATEGY = {}  # mode -> QuantizationStrategy, in registration order.


class QuantizationStrategy:
    """Implementation of one quantization mode.

    Subclasses set `name`, `config_cls` and `geometry_families` and
    implement `build`, `call` and `quantize` against the layer's
    quantization geometry (`Layer._quantization_geometry()`), which
    describes the layer's quantizable structure without the layer knowing
    about any mode. A mode that stores integer codes also implements
    `quantized_weight`; a mode that supports a LoRA-merged save also
    implements `encode`, or overrides `merge_lora_delta`.
    """

    # The mode identifier, e.g. `"int8"`. Also the root of the policy-string
    # grammar (`"int8_from_float32"`, `"int4/128_from_float32"`).
    name = None

    # The `QuantizationConfig` subclass for this mode.
    config_cls = None

    # Whether `build` creates the layer's weight storage itself, replacing
    # the float weight. Modes that keep the float weight and only add
    # auxiliary variables (float8) set this to False, so the layer's `build`
    # still creates the float weight.
    owns_weight_storage = True

    # Whether a layer quantized with this mode can use LoRA. `enable_lora`
    # and `Layer.quantize` check it, so a mode that sets it to False refuses
    # LoRA in either order, before the layer changes.
    supports_lora = True

    # The geometry families (`QuantizationGeometry.family`) this mode's math
    # handles. A layer of another family is refused before it changes.
    geometry_families = ()

    # --- Config resolution ------------------------------------------------

    def default_config(self):
        """Returns the config used when `quantize(mode)` is called bare.

        A mode that needs an explicit config (the calibration modes need a
        dataset) raises `ValueError` instead.
        """
        return self.config_cls()

    def validate_config(self, config):
        """Validates a user-provided config object for this mode."""
        del config

    def config_from_policy(self, policy):
        """Builds the config equivalent to a quantized dtype policy.

        Used by the `Layer.dtype_policy` setter to forward the policy's full
        parameters into `quantize()`. A mode may instead raise to refuse
        policy-triggered quantization outright.
        """
        del policy
        return self.default_config()

    # --- Per-layer hyperparameter resolution ------------------------------

    # Mode-specific `resolve_*` helpers live on the concrete strategies.
    # `Int4Strategy.resolve_block_size` reads the config, then the policy,
    # then falls back to per-channel. The calibration modes read the
    # policy, then the config of the run (`resolve_weight_bits`,
    # `resolve_group_size`).

    # --- Policy-string codec ----------------------------------------------

    def policy_from_string(self, mode_str, source_name):
        """Builds the dtype policy for a `<mode>_from_<source>` string.

        The default is the generic `QuantizedDTypePolicy`; a mode with a
        dedicated policy class (`Int4DTypePolicy`, `GPTQDTypePolicy`, ...)
        overrides this to build it.
        """
        from keras.src.dtype_policies.dtype_policy import QuantizedDTypePolicy

        return QuantizedDTypePolicy(mode_str, source_name)

    def policy_suffix(self, layer, config):
        """The mode fragment used to name the policy after quantization.

        E.g. `"int8"`, `"int4/128"`, `"gptq/4/128"`; `quantize()` appends
        `_from_<source>` to it.
        """
        del layer, config
        return self.name

    # --- Layer capability -------------------------------------------------

    def require_geometry(self, layer):
        """Returns `layer`'s quantization geometry, raising if it has none.

        The built-in strategies read the layer through its geometry, so a layer
        that does not define one, or whose geometry family the mode does
        not handle (`geometry_families`), is refused here with a clear
        error rather than failing deeper inside the mode.

        Args:
            layer: The layer being quantized.

        Returns:
            The layer's `QuantizationGeometry`.
        """
        geometry = layer._quantization_geometry()
        if geometry is None:
            raise NotImplementedError(
                f"Layer {layer.__class__.__name__} does not define a "
                f"quantization geometry, so mode '{self.name}' cannot be "
                "applied to it."
            )
        if geometry.family not in self.geometry_families:
            raise NotImplementedError(
                f"Quantization mode '{self.name}' does not support the "
                f"'{geometry.family}' quantization geometry of layer "
                f"{layer.__class__.__name__}."
            )
        return geometry

    def check_quantizable(self, layer):
        """Raises `NotImplementedError` if this mode cannot quantize `layer`.

        `Layer.quantize` calls it before the layer changes, so a refused
        layer stays as it was. The default requires a quantization
        geometry.

        Args:
            layer: The layer about to be quantized.
        """
        self.require_geometry(layer)

    # --- Mode math --------------------------------------------------------

    def build(self, layer, input_shape, config):
        """Creates the mode's variables on `layer`."""
        raise NotImplementedError(
            f"Quantization mode '{self.name}' does not implement `build`."
        )

    def call(self, layer, *args, **kwargs):
        """Runs the mode's forward pass on `layer`."""
        raise NotImplementedError(
            f"Quantization mode '{self.name}' does not implement `call`."
        )

    def quantize(self, layer, config):
        """Computes quantized values and swaps `layer`'s variables.

        A mode whose values arrive later from training (float8) only
        builds its variables here. Either way it builds them through
        `layer.quantized_build(shape, self.name, config)`, which also marks
        the layer quantized. The calibration modes raise: their values
        come from the run of `Model.quantize`.
        """
        raise NotImplementedError(
            f"Quantization mode '{self.name}' does not implement `quantize`."
        )

    def encode(self, layer, weight, config=None):
        """Quantizes a float `weight` into this mode's stored form.

        Returns `(codes, scale, zero_point)` exactly as the mode's variables
        hold them (packed and oriented for storage), ready to assign.
        The default `merge_lora_delta` uses it to re-quantize a merged
        weight.
        `zero_point` is `None` for a symmetric scheme.
        """
        raise NotImplementedError(
            f"Quantization mode '{self.name}' does not implement `encode`."
        )

    def merge_lora_delta(self, layer, delta):
        """Folds a LoRA update into `layer`'s stored weight, for saving.

        `delta` is the scaled LoRA update in the weight's shape. Returns
        `(codes, scale, zero_point)` as `encode` does. The default
        dequantizes the stored weight in the layer's variable dtype, adds
        the delta and encodes the sum with a fresh scale.
        """
        merged = ops.add(
            self.quantized_weight(layer).dequantize(layer.variable_dtype),
            delta,
        )
        return self.encode(layer, merged, layer.quantization_config)

    # --- Quantized weight view --------------------------------------------

    def quantized_weight(self, layer):
        """Returns the `QuantizedWeight` view of `layer`'s weight, or `None`.

        `None` means the mode holds no integer codes for the layer: it keeps
        the float weight (float8).
        """
        del layer
        return None

    def quantized_weights(self, layer):
        """All `QuantizedWeight` views of `layer`'s quantized weights.

        Most layers hold one; an untied `ReversibleEmbedding` also holds its
        reverse table. Empty when the mode holds no integer codes.
        """
        quantized_weight = self.quantized_weight(layer)
        return () if quantized_weight is None else (quantized_weight,)

    # --- Registration contract --------------------------------------------

    def _is_implemented(self, name, base_cls):
        """Whether `name` is callable and not the stub defined on `base_cls`."""
        attr = getattr(self, name, None)
        return callable(attr) and getattr(
            attr, "__func__", attr
        ) is not getattr(base_cls, name)

    def _inherits(self, name, base_cls):
        """Whether `name` resolves to the implementation on `base_cls`."""
        attr = getattr(self, name, None)
        return callable(attr) and getattr(attr, "__func__", attr) is getattr(
            base_cls, name
        )

    def _get_missing_definitions(self):
        """Returns the names this mode must define and does not.

        `register_quantization_strategy` refuses a strategy for which the
        list is not empty, so a mode that lacks one fails when it registers,
        not when a layer first needs it. A mode sets `config_cls` (a class)
        and `geometry_families` (a non-empty collection of non-empty strings)
        and implements callable `build`, `call` and `quantize`. A mode with
        a `QuantizedWeight` view that supports LoRA also implements
        `encode`, or overrides `merge_lora_delta`, which the save of a layer
        with LoRA calls. A subclass that requires more extends the list.
        """
        missing = []
        if not isinstance(self.config_cls, type):
            missing.append("config_cls")
        families = self.geometry_families
        if (
            isinstance(families, (str, bytes))
            or not isinstance(families, Collection)
            or not families
            or not all(isinstance(f, str) and f for f in families)
        ):
            missing.append("geometry_families")
        for verb in ("build", "call", "quantize"):
            if not self._is_implemented(verb, QuantizationStrategy):
                missing.append(verb)
        for name in ("quantized_weight", "quantized_weights"):
            if not callable(getattr(self, name, None)):
                missing.append(name)
        has_view = self._is_implemented(
            "quantized_weight", QuantizationStrategy
        )
        if self.supports_lora:
            if not callable(getattr(self, "merge_lora_delta", None)):
                missing.append("merge_lora_delta")
            elif (
                has_view
                and self._inherits("merge_lora_delta", QuantizationStrategy)
                and not self._is_implemented("encode", QuantizationStrategy)
            ):
                missing.append("encode")
        return missing

    # --- Model-level orchestration ----------------------------------------

    def model_run(self, model, config):
        """The run that quantizes `model`'s layers together, or `None`.

        `Model.quantize` calls it before it changes any layer. With `None`,
        the walk quantizes each layer on its own (`Layer.quantize`). A mode
        whose values come from calibration data returns its run, which
        refuses here what it can refuse. The walk then asks the run whether
        it `covers` each layer and hands it the layers to quantize (`add`).
        `run()` quantizes them, and `quantized` lists the layers that
        changed, also when `run()` raises.
        """
        del model, config
        return None


def register_quantization_strategy(strategy):
    """Registers a `QuantizationStrategy`.

    Accepts an instance or a class (instantiated with no arguments), and
    returns its argument unchanged so it can also be used as a class
    decorator. Registration order is observable (validation errors render
    the registered names), so the built-in modes register explicitly in
    `keras.src.quantizers.modes` instead, where the order is written down
    rather than left to the import order. The function accepts other
    strategies too, and the tests register some to exercise the registry's
    dispatch, but Keras neither supports nor documents modes beyond the
    built-in ones.

    The strategy is validated at registration time, not at first use:
    the name must be a non-empty string, must not be registered already,
    and must not contain the policy-grammar separators ("/" and "_from_").
    The strategy must also set `config_cls` and `geometry_families` and
    implement the methods its mode needs
    (`QuantizationStrategy._get_missing_definitions`).
    """
    instance = strategy() if isinstance(strategy, type) else strategy
    name = instance.name
    if not isinstance(name, str) or not name:
        raise ValueError(
            "A quantization strategy must define a non-empty string `name`. "
            f"Received: name={name!r}"
        )
    if name in _MODE_TO_STRATEGY:
        raise ValueError(
            f"A quantization mode named '{name}' is already registered."
        )
    if "/" in name or "_from_" in name:
        raise ValueError(
            f"Cannot register quantization mode '{name}': its name must "
            "not contain '/' or '_from_', which are the policy-string "
            "grammar separators."
        )
    missing = instance._get_missing_definitions()
    if missing:
        raise ValueError(
            f"Cannot register quantization mode '{name}': it does not "
            f"define {', '.join(f'`{m}`' for m in missing)}. A strategy "
            "sets `config_cls` and `geometry_families` and implements the "
            "methods its mode needs (see `QuantizationStrategy`)."
        )
    _MODE_TO_STRATEGY[name] = instance
    # Return the argument, not the strategy: as a class decorator this
    # must leave the class bound to its name, still subclassable.
    return strategy


def unregister_quantization_strategy(mode):
    """Removes the strategy registered for `mode` (intended for tests)."""
    _MODE_TO_STRATEGY.pop(mode, None)


def get_strategy(mode):
    """Returns the strategy registered for `mode`, or `None`."""
    return _MODE_TO_STRATEGY.get(mode)


def is_registered(mode):
    """Whether a strategy is registered for `mode`."""
    return mode in _MODE_TO_STRATEGY


def registered_modes():
    """All registered modes, as a tuple, in registration order."""
    return tuple(_MODE_TO_STRATEGY)
