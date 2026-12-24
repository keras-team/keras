import math
import re

import numpy as np

from keras.src.api_export import keras_export
from keras.src.backend.common import KerasTensor
from keras.src.backend.common import any_symbolic_tensors
from keras.src.backend.common.dtypes import canonicalize_dtype
from keras.src.ops.core import convert_to_tensor
from keras.src.ops.core import shape
from keras.src.ops.numpy import reshape
from keras.src.ops.numpy import transpose
from keras.src.ops.operation import Operation
from keras.src.utils import argument_validation


def _split_axis_group(axis):
    if axis.startswith("(") and axis.endswith(")"):
        return axis[1:-1].split()
    return None


def _parse_side(side_pattern):
    stripped = side_pattern.strip()
    if not stripped:
        return []
    tokens = re.findall(r"\([^()]*\)|[^\s()]+|[()]", stripped)
    axes = []
    for token in tokens:
        if token.startswith("(") or token.endswith(")"):
            if not (token.startswith("(") and token.endswith(")")):
                raise ValueError(
                    "Invalid rearrange pattern: unbalanced parentheses in "
                    f"{side_pattern!r}."
                )
            inner = token[1:-1].strip()
            if not inner or not all(
                name.isidentifier() for name in inner.split()
            ):
                raise ValueError(
                    "Invalid rearrange pattern: invalid axis group "
                    f"{token!r} in {side_pattern!r}."
                )
            axes.append(f"({' '.join(inner.split())})")
        else:
            if not token.isidentifier():
                raise ValueError(
                    "Invalid rearrange pattern: invalid axis name "
                    f"{token!r} in {side_pattern!r}."
                )
            axes.append(token)
    return axes


def _parse_pattern(pattern):
    if not isinstance(pattern, str):
        raise TypeError(
            "Expected `pattern` to be a string. "
            f"Received: pattern={pattern!r} of type {type(pattern).__name__}"
        )
    parts = re.split(r"\s*->\s*", pattern)
    if len(parts) != 2:
        raise ValueError(
            "Invalid rearrange pattern. Expected "
            "`'input_axes -> output_axes'`. "
            f"Received: pattern={pattern!r}"
        )
    input_axes = _parse_side(parts[0])
    output_axes = _parse_side(parts[1])

    input_names = _flatten_group(_create_grouped_axes(input_axes))
    if len(input_names) != len(set(input_names)):
        raise ValueError(
            "Invalid rearrange pattern: duplicate axis names in input "
            f"pattern {parts[0]!r}."
        )
    output_names = _flatten_group(_create_grouped_axes(output_axes))
    if len(output_names) != len(set(output_names)):
        raise ValueError(
            "Invalid rearrange pattern: duplicate axis names in output "
            f"pattern {parts[1]!r}."
        )
    unknown_axes = [name for name in output_names if name not in input_names]
    if unknown_axes:
        raise ValueError(
            f"Output axis names {unknown_axes} are not present in input "
            f"pattern {parts[0]!r}."
        )
    missing_axes = [name for name in input_names if name not in output_names]
    if missing_axes:
        raise ValueError(
            f"Input axis names {missing_axes} are missing from output "
            f"pattern {parts[1]!r}."
        )
    return input_axes, output_axes


def _create_axes_map(axes, input_shape, axes_lengths):
    if len(axes) != len(input_shape):
        raise ValueError(
            f"Pattern input axes {axes} do not match input rank "
            f"{len(input_shape)} (shape={input_shape})."
        )
    validated_lengths = {
        name: argument_validation.validate_int(
            f"axes_lengths[{name!r}]", value, min_value=0
        )
        for name, value in axes_lengths.items()
    }
    input_names = set(_flatten_group(_create_grouped_axes(axes)))
    unused_axes = [
        name for name in validated_lengths if name not in input_names
    ]
    if unused_axes:
        raise ValueError(
            f"Axis names {unused_axes} in `axes_lengths` are not used in "
            f"input pattern {axes}."
        )
    axes_map = {}

    for axis, dim in zip(axes, input_shape):
        inner_axes = _split_axis_group(axis)
        is_static_int = isinstance(dim, (int, np.integer)) and not (
            isinstance(dim, bool)
        )

        if inner_axes is not None:
            known_axes = [a for a in inner_axes if a in validated_lengths]
            inferred_axes = [
                a for a in inner_axes if a not in validated_lengths
            ]

            if len(inferred_axes) > 1:
                raise ValueError(
                    "Unable to infer axis lengths: at most one axis in group "
                    f"'{axis}' can be omitted from `axes_lengths`, but got "
                    f"missing axes {inferred_axes}."
                )

            known_product = math.prod(validated_lengths[a] for a in known_axes)
            if inferred_axes:
                if known_product <= 0:
                    raise ValueError(
                        f"Cannot split axis '{axis}' of length {dim} "
                        f"with known product {known_product}."
                    )
                inferred_axis = inferred_axes[0]
                if dim is None:
                    validated_lengths[inferred_axis] = None
                else:
                    if is_static_int:
                        dim = int(dim)
                        if dim % known_product != 0:
                            raise ValueError(
                                f"Cannot split axis '{axis}' of length {dim} "
                                f"with known product {known_product}."
                            )
                    validated_lengths[inferred_axis] = dim // known_product
            elif is_static_int and dim != known_product:
                raise ValueError(
                    f"Cannot split axis '{axis}' of length {dim} into "
                    f"{[validated_lengths[a] for a in inner_axes]} "
                    f"(product {known_product})."
                )

            axes_map.update({a: validated_lengths[a] for a in inner_axes})
        else:
            if axis in validated_lengths:
                expected = validated_lengths[axis]
                if is_static_int and int(dim) != expected:
                    raise ValueError(
                        f"Shape mismatch for axis '{axis}': expected "
                        f"{expected}, got {int(dim)}."
                    )
                axes_map[axis] = expected if dim is None else dim
            else:
                axes_map[axis] = dim

    return axes_map, validated_lengths


def _create_grouped_axes(axes):
    grouped_output_axes = []
    for axis in axes:
        inner_axes = _split_axis_group(axis)
        if inner_axes is not None:
            grouped_output_axes.append(inner_axes)
        else:
            grouped_output_axes.append([axis])

    return grouped_output_axes


def _flatten_group(axes):
    return [x for xs in axes for x in xs]


def _get_transpose_order(from_shape, to_shape):
    flattened_from_shape = _flatten_group(_create_grouped_axes(from_shape))

    return [flattened_from_shape.index(dim) for dim in to_shape]


def _compute_output_shape(axes_map, grouped_axes):
    output_shape = []
    for group in grouped_axes:
        if any(axes_map[axis] is None for axis in group):
            output_shape.append(None)
            continue
        size = 1
        for axis in group:
            size *= axes_map[axis]
        output_shape.append(size)

    return tuple(output_shape)


def _compute_decomposed_shape(input_axes, axes_lengths, axes_map):
    reshaped_sizes = []

    for axis in input_axes:
        inner_axes = _split_axis_group(axis)
        if inner_axes is not None:
            reshaped_sizes.extend(axes_lengths[a] for a in inner_axes)
        else:
            reshaped_sizes.append(axes_map[axis])

    return reshaped_sizes


class Rearrange(Operation):
    def call(self, tensor, pattern, **axes_lengths):
        return rearrange(tensor, pattern, **axes_lengths)

    def compute_output_spec(self, tensor, pattern, **axes_lengths):
        input_axes, output_axes = _parse_pattern(pattern)
        input_shape = shape(tensor)

        axes_map, _ = _create_axes_map(input_axes, input_shape, axes_lengths)
        grouped_output_axes = _create_grouped_axes(output_axes)
        output_shape = _compute_output_shape(axes_map, grouped_output_axes)

        return KerasTensor(
            shape=output_shape, dtype=canonicalize_dtype(tensor.dtype)
        )


@keras_export("keras.ops.rearrange")
def rearrange(tensor, pattern, **axes_lengths):
    """Rearranges the axes of a Keras tensor according to a specified pattern,
    einops-style.

    Args:
        tensor: Input Keras tensor.
        pattern: String describing the rearrangement in einops notation.
        **axes_lengths: Keyword arguments specifying lengths of axes
            when axes decomposition is used.

    Returns:
        Tensor: A Keras tensor with rearranged axes.

    Follows the logic of:

    1. If decomposition is needed, reshape to match decomposed dimensions.
    2. Permute known and inferred axes to match the form of the output.
    3. Reshape to match the desired output shape.


    Example Usage:

    ```
    >>> import numpy as np
    >>> from keras.ops import rearrange
    >>> images = np.random.rand(32, 30, 40, 3) # BHWC format

    # Reordering to BCHW
    >>> rearrange(images, 'b h w c -> b c h w').shape
    TensorShape([32, 3, 30, 40])

    # "Merge" along first axis - concat images from a batch
    >>> rearrange(images, 'b h w c -> (b h) w c').shape
    TensorShape([960, 40, 3])

    # "Merge" along second axis - concat images horizontally
    >>> rearrange(images, 'b h w c -> h (b w) c').shape
    TensorShape([30, 1280, 3])

    # Flatten images into a CHW vector
    >>> rearrange(images, 'b h w c -> b (c h w)').shape
    TensorShape([32, 3600])

    # Decompose H and W axes into 4 smaller patches
    >>> rearrange(images, 'b (h1 h) (w1 w) c -> (b h1 w1) h w c', h1=2, w1=2).shape
    TensorShape([128, 15, 20, 3])

    # Space-to-depth decomposition of input axes
    >>> rearrange(images, 'b (h h1) (w w1) c -> b h w (c h1 w1)', h1=2, w1=2).shape
    TensorShape([32, 15, 20, 12])
    ```
    """  # noqa: E501

    if any_symbolic_tensors((tensor,)):
        return Rearrange().symbolic_call(tensor, pattern, **axes_lengths)

    tensor = convert_to_tensor(tensor)

    # Split the input and output patterns
    input_axes, output_axes = _parse_pattern(pattern)
    input_shape = shape(tensor)

    # Create axes map, and flattened output group
    axes_map, resolved_axes_lengths = _create_axes_map(
        input_axes, input_shape, axes_lengths
    )
    grouped_input_axes = _create_grouped_axes(input_axes)
    grouped_output_axes = _create_grouped_axes(output_axes)
    flattened_output_axes = _flatten_group(grouped_output_axes)

    # 1. Axes decomposition
    if any(len(group) > 1 for group in grouped_input_axes):
        decomposed_shapes = _compute_decomposed_shape(
            input_axes, resolved_axes_lengths, axes_map
        )
        tensor = reshape(tensor, decomposed_shapes)

    # 2. Transpose to match target shape
    permute_order = _get_transpose_order(input_axes, flattened_output_axes)
    tensor = transpose(tensor, permute_order)

    # 3. Reshape to final target shape
    if any(len(group) > 1 for group in grouped_output_axes):
        output_shape = _compute_output_shape(axes_map, grouped_output_axes)
        tensor = reshape(tensor, output_shape)

    return tensor
