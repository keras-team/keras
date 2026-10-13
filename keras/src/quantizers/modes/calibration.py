"""The calibration-based quantization modes, GPTQ and AWQ.

GPTQ and AWQ allocate the same family of variables, run the same
dequantize-and-contract forward pass, and speak the same three-part policy
grammar. They differ in the code bit-width (which fixes how the kernel is
packed), in the calibrator class, and in one extra AWQ variable of input
scales that the quantized weight divides out. `GPTQStrategy` and
`AWQStrategy`, at the end of this module, declare these differences as
class attributes.

A LoRA update trains against the dequantized weight, as it does for int8
and int4: the forward pass adds it to the contraction, the calibrators
quantize the base kernel so the update stays a separate term, and a
merged save rounds the merged weight onto the calibrated grid
(`merge_lora_delta`).
"""

import math
import warnings

from keras.src import ops
from keras.src.dtype_policies.dtype_policy import AWQDTypePolicy
from keras.src.dtype_policies.dtype_policy import GPTQDTypePolicy
from keras.src.quantizers.awq import AWQCalibrator
from keras.src.quantizers.awq_config import AWQConfig
from keras.src.quantizers.calibration_run import CalibrationRun
from keras.src.quantizers.gptq import GPTQCalibrator
from keras.src.quantizers.gptq_config import GPTQConfig
from keras.src.quantizers.modes.common import apply_bias_activation
from keras.src.quantizers.quantized_weight import Int2Quads
from keras.src.quantizers.quantized_weight import Int4Pairs
from keras.src.quantizers.quantized_weight import NoPack
from keras.src.quantizers.quantized_weight import QuantizedWeight
from keras.src.quantizers.quantized_weight import WeightScheme
from keras.src.quantizers.strategy_registry import QuantizationStrategy

# Fraction of the codes a LoRA-merged save may clip to the calibrated range
# before it warns.
_LORA_MERGE_MAX_CLIPPED_FRACTION = 0.01
# Share of the LoRA update that the codes of a merged save must keep, or it
# warns.
_LORA_MERGE_MIN_RETAINED_FRACTION = 0.5


class CalibrationStrategy(QuantizationStrategy):
    """A post-training strategy whose values arrive from a calibration pass."""

    geometry_families = ("projection",)
    # The mode's dedicated dtype policy class.
    policy_cls = None

    def quantize(self, layer, config):
        del config
        raise ValueError(
            f"{self.name.upper()} computes the quantized weight of layer "
            f"'{layer.name}' from calibration data, so the layer cannot be "
            "quantized on its own. Use "
            f"`model.quantize('{self.name}', config=...)` with a "
            "quantization layer structure that covers the layer."
        )

    def _get_missing_definitions(self):
        missing = super()._get_missing_definitions()
        missing += [
            name
            for name in ("policy_cls", "calibrator_cls")
            if getattr(self, name) is None
        ]
        return missing

    def check_quantizable(self, layer):
        super().check_quantizable(layer)
        # The calibrators read the float weight from `_kernel`, so a layer
        # without one is refused before calibration runs.
        if not hasattr(layer, "_kernel"):
            raise NotImplementedError(
                f"{self.name.upper()} reads the float weight of layer "
                f"'{layer.name}' from `_kernel`, which "
                f"`{layer.__class__.__name__}` does not define."
            )
        # A layer whose contraction has no view is refused before it
        # changes, as a layer without support is.
        self.require_geometry(layer).contraction_view()

    # --- Config and policy-string surface ---------------------------------

    def policy_from_string(self, mode_str, source_name):
        return self.policy_cls(mode_str, source_name)

    def config_from_policy(self, policy):
        name = self.name.upper()
        raise ValueError(
            f"Implicitly enabling {name} quantization by setting "
            f"`dtype_policy` to '{policy.name}' is not supported. "
            f"{name} requires a calibration dataset and a config object "
            f"(`{self.config_cls.__name__}`).\n\n"
            f"Please use `model.quantize('{self.name}', config=...)` "
            "instead."
        )

    def default_config(self):
        # The calibration dataset comes only from an explicit config.
        raise ValueError(
            f"For {self.name.upper()}, the `config` argument must be of "
            f"type `{self.config_cls.__name__}`."
        )

    def validate_config(self, config):
        if not isinstance(config, self.config_cls):
            raise ValueError(
                f"Mode '{self.name}' requires a valid `config` argument "
                f"of type `{self.config_cls.__name__}`. "
                f"Received: {type(config)}"
            )

    def policy_suffix(self, layer, config):
        del layer
        return config.dtype_policy_string()

    def resolve_group_size(self, layer, config):
        """Determine the group size from the dtype policy or the config."""
        return self._resolve_from_policy_or_config(layer, config, "group_size")

    def resolve_weight_bits(self, layer, config):
        """Determine the weight bits from the dtype policy or the config."""
        return self._resolve_from_policy_or_config(layer, config, "weight_bits")

    def _resolve_from_policy_or_config(self, layer, config, attr):
        """Resolves a storage parameter with policy-over-config precedence.

        A layer of this mode holds no config, so its policy name gives the
        bit width and the group size. Only the swap of a calibrated float
        layer, whose policy names no mode yet, reads them from the config
        of the run.
        """
        policy = layer._own_dtype_policy
        if policy.quantization_mode == self.name:
            return getattr(policy, attr)
        if isinstance(config, self.config_cls):
            return getattr(config, attr)
        raise ValueError(
            f"For {self.name.upper()} quantization, the {attr} must be "
            "specified either through a `dtype_policy` of type "
            f"`{self.policy_cls.__name__}` or the `config` argument. "
            f"Received: dtype_policy={policy!r}"
        )

    # --- Calibration run --------------------------------------------------

    # The `Calibrator` class that solves this mode for one layer.
    calibrator_cls = None

    def model_run(self, model, config):
        structure = config.quantization_layer_structure
        if structure is None:
            structure = model.get_quantization_layer_structure(self.name)
        if structure is None:
            raise ValueError(
                f"For mode='{self.name}', a valid quantization structure "
                "must be provided either via "
                "`config.quantization_layer_structure` or by overriding "
                "`model.get_quantization_layer_structure(mode)`. The "
                "structure should be a dictionary with keys "
                "'pre_block_layers' and 'sequential_blocks'."
            )
        return CalibrationRun(self, config, structure)

    # --- Variables --------------------------------------------------------

    # Name of the variable of per-input-row scales that multiplied the
    # weights before quantization, or `None`. The quantized weight divides
    # them back out (`QuantizedWeight.input_scales`).
    input_scales_name = None

    def build(self, layer, input_shape, config):
        """Allocates the quantized kernel and quantization parameters.

        `write_back` assigns them from a calibration; a layer built under
        the mode's policy loads them from a checkpoint.
        """
        geometry = self.require_geometry(layer)
        # The layer keeps no config: its policy names the bit width and the
        # group size, and the rest of a config describes a calibration run.
        # This also drops a config deserialized with the layer.
        layer.quantization_config = None

        view = geometry.contraction_view()
        rows = view.batch * view.rows
        columns = view.columns

        bits = self.resolve_weight_bits(layer, config)
        kernel_columns = self._get_pack_layout(bits, columns).packed_length(
            columns
        )
        group_size = self.resolve_group_size(layer, config)
        n_groups = view.batch * (
            1 if group_size == -1 else math.ceil(view.rows / group_size)
        )

        # Stored as the view's `(batch * rows, columns)` matrix in `[in,
        # out]` orientation (the view's axis order, which may permute the
        # kernel's), packed along the output axis like the int4 layout, so
        # the forward pass unpacks and dequantizes without a transpose of
        # its own. The problems of a batch axis stack along the rows, each
        # with its own groups.
        layer.quantized_kernel = layer.add_weight(
            name="kernel",
            shape=(rows, kernel_columns),
            initializer="zeros",
            dtype="uint8",
            trainable=False,
        )
        layer.kernel_scale = layer.add_weight(
            name="kernel_scale",
            shape=(n_groups, columns),
            initializer="ones",
            trainable=False,
        )
        layer.kernel_zero = layer.add_weight(
            name="zero_point",
            shape=(n_groups, columns),
            initializer="zeros",
            dtype="uint8",
            trainable=False,
        )
        if self.input_scales_name is not None:
            setattr(
                layer,
                self.input_scales_name,
                layer.add_weight(
                    name=self.input_scales_name,
                    shape=(rows,),
                    initializer="ones",
                    trainable=False,
                ),
            )
        # `g_idx` is stored as `float32` because TF has no GPU kernel for
        # int32 resource variables (would pin the variable to CPU and break
        # jit_compile on GPU); consumers cast to int32 on-device.
        # Not autocast: bfloat16 holds integers exactly only up to 256.
        layer.g_idx = layer.add_weight(
            name="g_idx",
            shape=(rows,),
            initializer="zeros",
            dtype="float32",
            trainable=False,
            autocast=False,
        )

    # --- Calibration state ------------------------------------------------

    def write_back(
        self,
        layer,
        config,
        codes,
        scale,
        zero_point,
        g_idx,
        input_scales=None,
    ):
        """Swaps a float layer's kernel for its calibrated values.

        `config` is the config of the run that computed the values. The
        swap builds the mode's variables from it, assigns the values,
        deletes the float kernel and names the policy after `config`.
        `codes` are the unpacked codes in the kernel's `[in, out]`
        orientation; they are packed here as `build` lays out the variable.
        `input_scales` go to the `input_scales_name` variable of a mode
        that has one.
        """

        def swap(layer, config):
            geometry = self.require_geometry(layer)
            layer.quantized_build(geometry.weight_shape, self.name, config)
            bits = self.resolve_weight_bits(layer, config)
            packed = self._get_pack_layout(bits, codes.shape[-1]).pack(
                ops.cast(codes, layer.quantized_kernel.dtype)
            )
            layer.quantized_kernel.assign(packed)
            layer.kernel_scale.assign(scale)
            layer.kernel_zero.assign(zero_point)
            layer.g_idx.assign(g_idx)
            if self.input_scales_name is not None:
                getattr(layer, self.input_scales_name).assign(input_scales)
            # Last, so a swap that raises keeps the float kernel.
            del layer._kernel

        layer._swap_quantized(self, config, swap)

    # --- LoRA merge -------------------------------------------------------

    def merge_lora_delta(self, layer, delta):
        """Rounds the merged weight onto the calibrated grid.

        The scale, zero point, group index and AWQ's `awq_scales` are the
        calibration's result and stay as they are. Only the codes change:
        the merged weight is rounded to the nearest code under those
        parameters, in `float32`, so a zero delta keeps every code and an
        update smaller than half a code step of its group is rounded away.
        A weight the delta pushes past its group's range clips to it. A
        merge that clips more than `_LORA_MERGE_MAX_CLIPPED_FRACTION` of
        the codes warns; otherwise, a merge whose codes keep less than
        `_LORA_MERGE_MIN_RETAINED_FRACTION` of the update warns.
        """
        quantized_weight = self.quantized_weight(layer)
        packed, clipped_fraction, retained_fraction = (
            quantized_weight.merge_delta(delta)
        )
        self._warn_lora_merge_loss(layer, clipped_fraction, retained_fraction)
        return packed, quantized_weight.scale, quantized_weight.zero_point

    def _warn_lora_merge_loss(self, layer, clipped_fraction, retained_fraction):
        """Warns when a merged save clips codes or loses most of the delta."""
        remedy = (
            "To keep the whole update, keep the adapter separate (save the "
            "LoRA factors, e.g. with keras-hub's `save_lora_weights`) or "
            "merge it into the float model and calibrate again."
        )
        if clipped_fraction > _LORA_MERGE_MAX_CLIPPED_FRACTION:
            warnings.warn(
                f"Merging the LoRA update into layer '{layer.name}' clipped "
                f"{clipped_fraction:.1%} of its {self.name.upper()} codes to "
                "the range its calibrated scale and zero point cover, so the "
                f"saved weights lose that part of the update. {remedy}"
            )
        elif retained_fraction < _LORA_MERGE_MIN_RETAINED_FRACTION:
            warnings.warn(
                f"Merging the LoRA update into layer '{layer.name}' kept "
                f"{max(retained_fraction, 0.0):.0%} of the update in its "
                f"{self.name.upper()} codes. A merged save rounds and clips "
                "the merged weight onto the calibrated grid, so updates "
                "smaller than half a code step of their group are rounded "
                f"away and out-of-range updates are clipped. {remedy}"
            )

    @staticmethod
    def _get_pack_layout(bits, columns):
        """How `columns` codes of `bits` bits pack along the output axis."""
        if bits == 4:
            return Int4Pairs(axis=-1, orig_len=columns)
        if bits == 2:
            return Int2Quads(axis=-1, orig_len=columns)
        # 3-bit codes are not packed densely (3 does not divide 8) and
        # 8-bit codes need no packing: one code per byte.
        return NoPack()

    # --- Quantized weight view --------------------------------------------

    def quantized_weight(self, layer):
        geometry = self.require_geometry(layer)
        bits = self.resolve_weight_bits(layer, None)
        group_size = self.resolve_group_size(layer, None)
        view = geometry.contraction_view()
        return QuantizedWeight(
            codes=layer.quantized_kernel,
            scale=layer.kernel_scale,
            zero_point=layer.kernel_zero,
            g_idx=layer.g_idx,
            layout=self._get_pack_layout(bits, view.columns),
            scheme=WeightScheme(
                code_range=(0, 2**bits - 1),
                scale_form="multiplier",
                has_zero_point=True,
                # `-1` means one group spanning every input row of a
                # problem.
                group_size=view.rows if group_size == -1 else group_size,
            ),
            shape=geometry.weight_shape,
            axis=0,
            permutation=view.kernel_permutation,
            input_scales=(
                getattr(layer, self.input_scales_name)
                if self.input_scales_name is not None
                else None
            ),
        )

    # --- Forward pass -----------------------------------------------------

    def call(self, layer, inputs, training=False):
        geometry = self.require_geometry(layer)
        view = self.quantized_weight(layer)

        @ops.custom_gradient
        def contract_with_inputs_gradient(inputs, *tensors):
            quantized_weight = view.with_tensors(tensors)

            def grad_fn(*args, upstream=None):
                if upstream is None:
                    (upstream,) = args
                float_kernel = quantized_weight.dequantize(layer.compute_dtype)
                inputs_grad = geometry.contract_grad(upstream, float_kernel)
                return (inputs_grad,) + (None,) * len(tensors)

            float_kernel = quantized_weight.dequantize(layer.compute_dtype)
            return geometry.contract(inputs, float_kernel), grad_fn

        # Read inside the autocast scope: on TensorFlow eager the gradient
        # runs after it, and the scale variable would then read float32.
        y = contract_with_inputs_gradient(inputs, *view.read_tensors())
        y = geometry.add_lora_delta(inputs, y)
        return apply_bias_activation(layer, y)


class GPTQStrategy(CalibrationStrategy):
    """GPTQ post-training quantization (calibration-based, 2/3/4/8-bit).

    GPTQ quantizes the kernel one column at a time and corrects the columns
    still to come with the inverse Hessian of the layer's inputs.
    """

    name = "gptq"
    config_cls = GPTQConfig
    policy_cls = GPTQDTypePolicy
    calibrator_cls = GPTQCalibrator


class AWQStrategy(CalibrationStrategy):
    """AWQ post-training quantization (activation-aware, 4-bit).

    AWQ uses 4-bit quantization with per-channel AWQ scales that protect
    salient weights based on activation magnitudes.
    """

    name = "awq"
    config_cls = AWQConfig
    policy_cls = AWQDTypePolicy
    calibrator_cls = AWQCalibrator
    # Per-input-row scales from the activation magnitudes.
    input_scales_name = "awq_scales"
