import tensorflow as tf

from keras.src.backend.tensorflow.ops.numpy import swapaxes


def fake_quant_with_min_max_vars(
    inputs, min_vals, max_vals, num_bits, narrow_range, axis
):
    # `tf.quantization.fake_quant_*` ops are recognizable for the TFLite
    # converter. They only support float32.
    dtype = inputs.dtype
    if axis is None:
        outputs = tf.quantization.fake_quant_with_min_max_vars(
            tf.cast(inputs, "float32"),
            tf.cast(tf.reshape(min_vals, ()), "float32"),
            tf.cast(tf.reshape(max_vals, ()), "float32"),
            num_bits=num_bits,
            narrow_range=narrow_range,
        )
        return tf.cast(outputs, dtype)

    # `tf.quantization.fake_quant_with_min_max_vars_per_channel` only
    # supports the last channel for the per-channel quantization.
    inputs = swapaxes(inputs, axis, -1)
    outputs = tf.quantization.fake_quant_with_min_max_vars_per_channel(
        tf.cast(inputs, "float32"),
        tf.cast(min_vals, "float32"),
        tf.cast(max_vals, "float32"),
        num_bits=num_bits,
        narrow_range=narrow_range,
    )
    outputs = tf.cast(outputs, dtype)
    return swapaxes(outputs, -1, axis)
