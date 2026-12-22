import numbers
from collections.abc import Collection

from keras.src.api_export import keras_export
from keras.src.quantizers.quantization_config import QuantizationConfig


@keras_export("keras.quantizers.AWQConfig")
class AWQConfig(QuantizationConfig):
    """Configuration class for AWQ (Activation-aware Weight Quantization).

    AWQ is a post-training quantization method that identifies and protects
    salient weights based on activation magnitudes. It applies per-channel
    scaling before quantization to minimize accuracy loss.

    Methodology:
    1. Collects activation statistics from calibration data
    2. Identifies salient weight channels based on activation magnitudes
    3. Searches for optimal per-channel scaling factors via grid search
    4. Applies scaling before quantization to protect important weights

    References:
    - Original AWQ paper: "AWQ: Activation-aware Weight Quantization for
      LLM Compression and Acceleration" (https://arxiv.org/abs/2306.00978)
    - Reference implementation: https://github.com/mit-han-lab/llm-awq

    Args:
        dataset: The calibration dataset. It can be an iterable that yields
            strings or pre-tokenized numerical tensors (e.g., a list of
            strings, a generator, or a NumPy array). This data is used to
            analyze activation patterns.
        tokenizer: A tokenizer instance (or a similar callable) that is used
            to process the `dataset`.
        weight_bits: The number of bits for weight quantization. AWQ presently
            only supports 4-bit quantization. Defaults to 4.
        num_samples: The number of calibration data samples to use from the
            dataset. Defaults to 128.
        calibration_batch_size: The number of calibration samples to run
            through each block per forward pass during calibration. Larger
            values reduce the number of forward passes (and therefore
            wall-clock calibration time) at the cost of higher peak
            activation memory. Batching changes the order in which the
            activation statistics accumulate, and because the scale and
            clipping searches pick discrete grid points, some codes can
            differ from calibrating one sample at a time. Set it to 1 to
            reproduce one-sample-at-a-time results. Defaults to 8.
        sequence_length: The sequence length to use for each calibration
            sample. Defaults to 512.
        group_size: The size of weight groups to quantize together. A
            `group_size` of -1 indicates per-channel quantization.
            Defaults to 128.
        num_grid_points: The number of grid search points for finding optimal
            per-channel scales, `ratio = i / num_grid_points` for `i` below
            it. Higher values may find better scales but take longer.
            Defaults to 20, as in the reference implementations.
        apply_clip: Whether to run the reference clipping search after the
            scale search. It grid-searches a per-group shrink of the weight
            max, in steps of 1/20 down to 0.55, and clips the scaled weights
            to the bound with the smallest output error before quantization.
            Improves accuracy at a small calibration cost. Defaults to True.
        clip_skip_patterns: A list, tuple or set of non-empty strings.
            Layers whose name contains one of them are not clipped. The
            references skip the query and key projections, since the
            attention scores depend on their product and one layer's output
            error is a poor guide for them. Each pattern is matched as a
            substring of the layer name, so a short pattern such as `"k_"`
            also matches names like `"task_head"`. Defaults to
            `("q_", "k_", "query", "key", "Wqkv")`, the reference list;
            pass an empty tuple to clip every layer.
        quantization_layer_structure: A dictionary defining the model's
            quantization structure. It should contain:
            - "pre_block_layers": list of layers to run before the first
              block (e.g., embedding layer).
            - "sequential_blocks": list of transformer blocks to quantize
              sequentially.
            If not provided, the model must implement
            `get_quantization_layer_structure`.

    Example:
    ```python
    from keras.quantizers import AWQConfig

    # Create configuration for 4-bit AWQ quantization
    config = AWQConfig(
        dataset=calibration_data,          # Your calibration dataset
        tokenizer=your_tokenizer,          # Tokenizer for text data
        num_samples=128,                   # Number of calibration samples
        sequence_length=512,               # Sequence length for each sample
        group_size=128,                    # Weight grouping for quantization
        num_grid_points=20,                # Grid search points for scale search
    )

    # Apply quantization to your model
    model.quantize("awq", config=config)
    ```

    """

    def __init__(
        self,
        dataset,
        tokenizer,
        *,
        weight_bits: int = 4,
        num_samples: int = 128,
        calibration_batch_size: int = 8,
        sequence_length: int = 512,
        group_size: int = 128,
        num_grid_points: int = 20,
        apply_clip: bool = True,
        clip_skip_patterns: Collection[str] = (
            "q_",
            "k_",
            "query",
            "key",
            "Wqkv",
        ),
        quantization_layer_structure: dict = None,
    ):
        super().__init__()
        # AWQ only supports 4-bit quantization
        if weight_bits != 4:
            raise ValueError(
                f"AWQ only supports 4-bit quantization. "
                f"Received weight_bits={weight_bits}."
            )
        if num_samples <= 0:
            raise ValueError("num_samples must be a positive integer.")
        if (
            isinstance(calibration_batch_size, bool)
            or not isinstance(calibration_batch_size, numbers.Real)
            or not float(calibration_batch_size).is_integer()
            or calibration_batch_size < 1
        ):
            raise ValueError(
                "calibration_batch_size must be a positive integer."
            )
        if sequence_length <= 0:
            raise ValueError("sequence_length must be a positive integer.")
        if group_size < -1 or group_size == 0:
            raise ValueError(
                "Invalid group_size. Supported values are -1 (per-channel) "
                f"or a positive integer, but got {group_size}."
            )
        if num_grid_points <= 0:
            raise ValueError("num_grid_points must be a positive integer.")
        # A bare string would split into characters that match nearly
        # every layer name.
        if not isinstance(
            clip_skip_patterns, (list, tuple, set, frozenset)
        ) or not all(isinstance(p, str) and p for p in clip_skip_patterns):
            raise ValueError(
                "clip_skip_patterns must be a list, tuple or set of "
                f"non-empty strings. Received: {clip_skip_patterns!r}"
            )
        clip_skip_patterns = tuple(clip_skip_patterns)

        self.dataset = dataset
        self.tokenizer = tokenizer
        self.weight_bits = weight_bits
        self.num_samples = num_samples
        self.calibration_batch_size = int(calibration_batch_size)
        self.sequence_length = sequence_length
        self.group_size = group_size
        self.num_grid_points = num_grid_points
        self.apply_clip = apply_clip
        self.clip_skip_patterns = clip_skip_patterns
        self.quantization_layer_structure = quantization_layer_structure

    @property
    def mode(self):
        return "awq"

    def dtype_policy_string(self):
        """Returns the dtype policy string for this configuration.

        Returns:
            A string representing the dtype policy, e.g. "awq/4/128".
        """
        return f"awq/{self.weight_bits}/{self.group_size}"

    def get_config(self):
        return {
            # Dataset, tokenizer and quantization layer structure are only
            # required for one-time calibration and are not saved in the
            # config. The structure also holds references to live layer
            # objects, which cannot be serialized.
            "dataset": None,
            "tokenizer": None,
            "quantization_layer_structure": None,
            "weight_bits": self.weight_bits,
            "num_samples": self.num_samples,
            "calibration_batch_size": self.calibration_batch_size,
            "sequence_length": self.sequence_length,
            "group_size": self.group_size,
            "num_grid_points": self.num_grid_points,
            "apply_clip": self.apply_clip,
            "clip_skip_patterns": list(self.clip_skip_patterns),
        }

    @classmethod
    def from_config(cls, config):
        return cls(**config)
