import importlib.util
import json
import os
import sys
import warnings

from keras.src.api_export import keras_export

# The float dtype set by the user, with `set_floatx()` or in keras.json.
# `None` means not set: `floatx()` then follows `x64_mode`.
_FLOATX = None

# The integer dtype set by the user, with `set_intx()` or in keras.json.
# `None` means not set: `intx()` then follows `x64_mode`.
_INTX = None

# Where the user's floatx and intx come from, for error messages.
_FLOATX_SOURCE = None
_INTX_SOURCE = None

# Epsilon fuzz factor used throughout the codebase.
_EPSILON = 1e-7

# Default image data format, one of "channels_last", "channels_first".
_IMAGE_DATA_FORMAT = "channels_last"

# Default backend: TensorFlow.
_BACKEND = "tensorflow"

# The packages each built-in backend imports beyond the Keras dependencies.
_BUILT_IN_BACKEND_PACKAGES = {
    "jax": ("jax",),
    "numpy": ("scipy", "jax"),
    "tensorflow": ("tensorflow",),
    "torch": ("torch",),
}

BUILT_IN_BACKENDS = frozenset(_BUILT_IN_BACKEND_PACKAGES)

PLUGGABLE_BACKENDS = frozenset(["mlx", "onnxruntime", "openvino", "paddle"])


def is_unofficial_backend_allowed():
    """Checks if unofficial pluggable backends are allowed via env var."""
    env_val = os.environ.get("KERAS_ALLOW_UNOFFICIAL_BACKEND", "").lower()
    return env_val in ("true", "1", "yes")


def unofficial_backend_error_appendage(name):
    """Returns the error message appendage for invalid backend names."""
    if is_unofficial_backend_allowed() and (
        not isinstance(name, str) or not name.isidentifier()
    ):
        return (
            ". When KERAS_ALLOW_UNOFFICIAL_BACKEND is set, the backend "
            "name must be a valid Python identifier."
        )
    return ""


def backend_is_pluggable(name):
    """Returns whether backend `name` is loaded from a `keras_<name>` package.

    Official pluggable backends (`PLUGGABLE_BACKENDS`) always qualify and
    built-in backends (`BUILT_IN_BACKENDS`) never do. Any other name only
    qualifies when the `KERAS_ALLOW_UNOFFICIAL_BACKEND` environment variable
    is set to `true`, `1` or `yes` (case-insensitive) and the name is a valid
    Python identifier. The variable is read at call time and is unset by
    default.

    Args:
        name: String, the backend name.

    Returns:
        `True` if the backend should be imported from the package
        `keras_<name>`, `False` otherwise.
    """
    if not isinstance(name, str):
        return False
    if name in PLUGGABLE_BACKENDS:
        return True
    if name in BUILT_IN_BACKENDS:
        return False

    if is_unofficial_backend_allowed():
        return name.isidentifier()

    return False


def _is_installed(package):
    # `find_spec` raises on a loaded module whose `__spec__` is `None`.
    if package in sys.modules:
        return sys.modules[package] is not None
    return importlib.util.find_spec(package) is not None


def _check_backend_installed(name):
    """Raises an `ImportError` if a package backend `name` needs is missing."""
    missing = [
        package
        for package in _BUILT_IN_BACKEND_PACKAGES.get(name, ())
        if not _is_installed(package)
    ]
    if missing:
        names = " and ".join(f"`{package}`" for package in missing)
        raise ImportError(
            f"The {name} backend needs {names}, which could not be found. "
            f"Run `pip install {' '.join(missing)}`, or pick another backend "
            "with the `KERAS_BACKEND` environment variable."
        )


# Whether NNX is enabled.
_NNX_ENABLED = False

# Cap run duration for debugging.
_MAX_EPOCHS = None
_MAX_STEPS_PER_EPOCH = None

# This flag forces Keras to use backend-agnostic ops even if there is
# backend-specific implementation available.
_USE_BACKEND_AGNOSTIC_OPS = False

# How Keras handles 64-bit dtypes, see `set_x64_mode()`. Set at import from
# the config, or to the backend's default.
_X64_MODE = None
# The dtypes of Python's types, for `standardize_dtype`. `set_x64_mode()`
# makes the numbers 64-bit under "enable_x64", as in JAX.
_PYTHON_DTYPES = {bool: "bool", str: "string"}
_X64_MODES = ("off", "explicit_x64", "enable_x64")
# TODO: Add mlx and paddle, and let pluggable backends declare support.
_X64_BACKENDS = frozenset(["jax", "numpy", "tensorflow", "torch"])


@keras_export(["keras.config.floatx", "keras.backend.floatx"])
def floatx():
    """Return the default float type, as a string.

    E.g. `'bfloat16'`, `'float16'`, `'float32'`, `'float64'`. It is the value
    set with `keras.config.set_floatx()` or in `~/.keras/keras.json`, else
    the default of `keras.config.x64_mode()`: `'float64'` in `"enable_x64"`,
    as in JAX, and `'float32'` otherwise.

    Returns:
        String, the current default float type.

    Example:

    >>> keras.config.floatx()
    'float32'

    """
    if _FLOATX is not None:
        return _FLOATX
    return "float64" if _X64_MODE == "enable_x64" else "float32"


@keras_export(["keras.config.set_floatx", "keras.backend.set_floatx"])
def set_floatx(value):
    """Set the default float dtype.

    Note: It is not recommended to set this to `"float16"` for training,
    as this will likely cause numeric stability issues.
    Instead, mixed precision, which leverages
    a mix of `float16` and `float32`. It can be configured by calling
    `keras.mixed_precision.set_dtype_policy('mixed_float16')`.

    Layers use it for their weights and computations too, through the
    default dtype policy, see `keras.config.dtype_policy()`. If it is not
    set, they use `float32`, also under `x64_mode="enable_x64"`.

    The value must fit `keras.config.x64_mode()`: `"off"` doesn't allow
    `'float64'`, and `"enable_x64"` allows only `'float64'`.

    Args:
        value: String; `'bfloat16'`, `'float16'`, `'float32'`, or `'float64'`,
            or `None` for the default of `keras.config.x64_mode()`.

    Examples:
    >>> keras.config.floatx()
    'float32'

    >>> keras.config.set_floatx('bfloat16')
    >>> keras.config.floatx()
    'bfloat16'

    >>> # Set it back to the default
    >>> keras.config.set_floatx(None)

    Raises:
        ValueError: In case of invalid value, or of a value that doesn't fit
            `keras.config.x64_mode()`.
    """
    global _FLOATX, _FLOATX_SOURCE
    accepted_dtypes = {"bfloat16", "float16", "float32", "float64"}
    if value is not None and value not in accepted_dtypes:
        raise ValueError(
            f"Unknown `floatx` value: {value}. "
            f"Expected one of {accepted_dtypes}, or None."
        )
    source = "from `keras.config.set_floatx()`"
    _check_dtypes_fit_mode(_X64_MODE, floatx=value, floatx_source=source)
    _FLOATX = None if value is None else str(value)
    _FLOATX_SOURCE = source


@keras_export("keras.config.intx")
def intx():
    """Returns the default integer dtype, as a string.

    Ops that return integers without being given a dtype use it, for example
    for the indices from `argmax` or the sum of `int8` values. It is the
    value set with `keras.config.set_intx()` or in `~/.keras/keras.json`,
    else the default of `keras.config.x64_mode()`: `"int64"` in
    `"enable_x64"`, as in JAX, and `"int32"` otherwise.

    Returns:
        String, `"int32"` or `"int64"`.

    Example:

    >>> keras.config.intx()
    'int32'

    """
    if _INTX is not None:
        return _INTX
    return "int64" if _X64_MODE == "enable_x64" else "int32"


@keras_export("keras.config.set_intx")
def set_intx(value):
    """Sets the default integer dtype.

    It can also be set with the `"intx"` field of `~/.keras/keras.json`. The
    value must fit `keras.config.x64_mode()`: `"off"` doesn't allow
    `"int64"`, and `"enable_x64"` allows only `"int64"`.

    Args:
        value: String; `"int32"` or `"int64"`, or `None` for the default of
            `keras.config.x64_mode()`.

    Example:

    >>> keras.config.set_x64_mode("explicit_x64")
    >>> keras.config.set_intx("int64")
    >>> keras.config.intx()
    'int64'
    >>> # Set it back to the default
    >>> keras.config.set_intx(None)

    Raises:
        ValueError: In case of invalid value, or of a value that doesn't fit
            `keras.config.x64_mode()`.
    """
    global _INTX, _INTX_SOURCE
    if value not in (None, "int32", "int64"):
        raise ValueError(
            f"Unknown `intx` value: {value!r}. Expected 'int32', 'int64' "
            "or None."
        )
    source = "from `keras.config.set_intx()`"
    _check_dtypes_fit_mode(_X64_MODE, intx=value, intx_source=source)
    _INTX, _INTX_SOURCE = value, source


@keras_export("keras.config.x64_mode")
def x64_mode():
    """Returns how Keras handles 64-bit dtypes, as a string.

    One of `"off"`, `"explicit_x64"` or `"enable_x64"`, see
    `keras.config.set_x64_mode()`.

    Example:

    >>> keras.config.x64_mode()  # On JAX, NumPy or PyTorch.
    'off'

    """
    return _X64_MODE


@keras_export("keras.config.set_x64_mode")
def set_x64_mode(mode):
    """Sets how Keras handles 64-bit dtypes.

    64-bit dtypes are `int64`, `uint64`, `float64` and `complex128`.

    Args:
        mode: One of:
            - `"off"` (default on JAX, NumPy and PyTorch): the result dtype of
              every op is capped to 32-bit, e.g. adding two `int64` tensors
              gives an `int32` tensor.
            - `"explicit_x64"` (default and only mode on TensorFlow): a 64-bit
              input gives a 64-bit output. Inputs that are all 32-bit, Python
              scalars and default dtypes stay 32-bit (except `dtype=int`,
              which is `int64` on TensorFlow). This mirrors JAX's
              `jax_explicit_x64_dtypes="allow"`, which Keras turns on for you
              on the JAX backend.
            - `"enable_x64"`: 64-bit by default, as with JAX's
              `jax_enable_x64`, which Keras turns on for you on the JAX
              backend. Python numbers, `dtype=int`, `dtype=float`,
              `keras.config.floatx()` and `keras.config.intx()` are 64-bit,
              e.g. `ops.ones((2,))` is `float64` and `ops.argmax(x)` is
              `int64`. Weights stay `float32` unless `floatx` or the dtype
              policy is set. Not supported on TensorFlow.

    The mode can also be set with the `KERAS_X64_MODE` environment variable
    or the `"x64_mode"` field of `~/.keras/keras.json`. Set it before
    creating tensors or models. Supported on the `jax`, `numpy`, `tensorflow`
    and `torch` backends. On the JAX backend, Keras turns on the matching JAX
    flag. If JAX's own 64-bit flags are already on and don't match `mode`,
    Keras warns and keeps `mode`. If no mode is set and one of JAX's 64-bit
    flags is on when Keras is imported, Keras uses the matching mode and
    warns. The `floatx` and `intx` set by the user must fit the mode, see
    `keras.config.set_floatx()` and `keras.config.set_intx()`.

    Example:

    >>> keras.config.set_x64_mode("explicit_x64")
    >>> x = keras.ops.ones((2,), dtype="int64")
    >>> keras.ops.add(x, x).dtype
    'int64'

    Raises:
        ValueError: If `mode` is unknown, not supported on the current
            backend, or doesn't allow the `floatx` or `intx` set by the user.
    """
    global _X64_MODE
    _validate_x64_mode(mode)
    _check_dtypes_fit_mode(
        mode,
        floatx=_FLOATX,
        floatx_source=_FLOATX_SOURCE,
        intx=_INTX,
        intx_source=_INTX_SOURCE,
    )
    if backend() == "jax":
        _reconcile_jax_x64_options(mode)
    _X64_MODE = mode
    x64 = mode == "enable_x64"
    # TensorFlow keeps int32 variables on the CPU, so `int` is int64 there.
    int_dtype = "int64" if x64 or backend() == "tensorflow" else "int32"
    _PYTHON_DTYPES.update(
        {
            int: int_dtype,
            "int": int_dtype,
            float: "float64" if x64 else "float32",
            complex: "complex128" if x64 else "complex64",
        }
    )


def _validate_x64_mode(mode):
    """Raises if `mode` is unknown or unsupported on this backend."""
    if mode not in _X64_MODES:
        raise ValueError(
            f"Unknown `x64_mode`: {mode!r}. Expected one of {_X64_MODES}."
        )
    if mode == "enable_x64" and backend() == "tensorflow":
        raise ValueError(
            "`x64_mode='enable_x64'` is not supported on the tensorflow "
            "backend. Use 'explicit_x64'."
        )
    if mode == "off" and backend() == "tensorflow":
        raise ValueError(
            "`x64_mode='off'` is not supported on the tensorflow backend, "
            "which keeps 64-bit dtypes. Use 'explicit_x64'."
        )
    if mode != "off" and backend() not in _X64_BACKENDS:
        raise ValueError(
            f"`x64_mode={mode!r}` is not supported on the {backend()} "
            f"backend yet. Supported backends: {sorted(_X64_BACKENDS)}."
        )


def _check_dtypes_fit_mode(
    mode, floatx=None, floatx_source=None, intx=None, intx_source=None
):
    """Raises if the user's `floatx` or `intx` doesn't fit the x64 `mode`.

    `floatx_source` and `intx_source` say where the value comes from, for the
    error message. `None` means not set, which fits every mode. Every value fits
    while `mode` is `None`, before `set_x64_mode()` runs at the end of import.
    """
    for name, value, source, x64_dtype in (
        ("floatx", floatx, floatx_source, "float64"),
        ("intx", intx, intx_source, "int64"),
    ):
        if value is None:
            continue
        if mode == "off" and value == x64_dtype:
            reason = "it computes in 32 bits"
            fix = (
                "`x64_mode` to 'explicit_x64' or 'enable_x64', or "
                f"`{name}` to None or a dtype other than {x64_dtype!r}"
            )
        elif mode == "enable_x64" and value != x64_dtype:
            reason = "it uses 64-bit dtypes, as in JAX"
            fix = (
                f"`{name}` to {x64_dtype!r} or None, or `x64_mode` to "
                "'explicit_x64'"
            )
        else:
            continue
        raise ValueError(
            f"`x64_mode={mode!r}` doesn't allow `{name}={value!r}` "
            f"({source}): {reason}. Set {fix}."
        )


def _reconcile_jax_x64_options(mode):
    """Reconciles JAX's 64-bit flags with `mode`, and returns the mode to use.

    `None` means no Keras mode is set: Keras uses the mode JAX's flags
    select, and warns if one of them is on. Otherwise, if the flags are off,
    the one matching `mode` is turned on. If they select another mode, Keras
    warns and keeps `mode`, since it never turns JAX's flags off.
    """
    import jax

    # JAX < 0.8 has no `jax_explicit_x64_dtypes`. Its value is an enum.
    explicit = getattr(jax.config, "jax_explicit_x64_dtypes", None)
    if jax.config.jax_enable_x64:  # It wins over the other flag, as in JAX.
        jax_mode, flag = "enable_x64", "`jax.config.jax_enable_x64` is True"
    elif getattr(explicit, "name", None) == "ALLOW":
        jax_mode = "explicit_x64"
        flag = "`jax.config.jax_explicit_x64_dtypes` is 'allow'"
    else:
        jax_mode, flag = "off", None
    if mode is None:
        if flag:
            warnings.warn(
                f"{flag} and Keras's `x64_mode` is not set, so Keras uses "
                f"`x64_mode={jax_mode!r}`. It is recommended to set 64-bit "
                "behavior through Keras's `x64_mode` instead: "
                "`keras.config.set_x64_mode()`, the `KERAS_X64_MODE` "
                'environment variable or the `"x64_mode"` field of '
                "`keras.json`."
            )
        return jax_mode
    if jax_mode == mode:
        return mode
    if flag:
        warnings.warn(
            f"{flag}, which does not match Keras's `x64_mode={mode!r}`. "
            "It is recommended to set JAX's 64-bit flags through Keras's "
            "`x64_mode` rather than directly. Otherwise, make sure JAX and "
            "Keras have matching 64-bit behavior."
        )
    elif mode == "enable_x64":
        jax.config.update("jax_enable_x64", True)
    elif explicit is not None:
        jax.config.update("jax_explicit_x64_dtypes", "allow")
    else:
        raise ValueError(
            "`x64_mode='explicit_x64'` requires JAX 0.8.0 or newer, which "
            f"adds `jax_explicit_x64_dtypes`. Found JAX {jax.__version__}."
        )
    return mode


@keras_export(["keras.config.epsilon", "keras.backend.epsilon"])
def epsilon():
    """Return the value of the fuzz factor used in numeric expressions.

    Returns:
        A float.

    Example:

    >>> keras.config.epsilon()
    1e-07

    """
    return _EPSILON


@keras_export(["keras.config.set_epsilon", "keras.backend.set_epsilon"])
def set_epsilon(value):
    """Set the value of the fuzz factor used in numeric expressions.

    Args:
        value: float. New value of epsilon.

    Examples:
    >>> keras.config.epsilon()
    1e-07

    >>> keras.config.set_epsilon(1e-5)
    >>> keras.config.epsilon()
    1e-05

    >>> # Set it back to the default value.
    >>> keras.config.set_epsilon(1e-7)

    """
    global _EPSILON
    _EPSILON = value


@keras_export(
    [
        "keras.config.image_data_format",
        "keras.backend.image_data_format",
    ]
)
def image_data_format():
    """Return the default image data format convention.

    Returns:
        A string, either `'channels_first'` or `'channels_last'`.

    Example:

    >>> keras.config.image_data_format()
    'channels_last'

    """
    return _IMAGE_DATA_FORMAT


@keras_export(
    [
        "keras.config.set_image_data_format",
        "keras.backend.set_image_data_format",
    ]
)
def set_image_data_format(data_format):
    """Set the value of the image data format convention.

    Args:
        data_format: string. `'channels_first'` or `'channels_last'`.

    Examples:

    >>> keras.config.image_data_format()
    'channels_last'

    >>> keras.config.set_image_data_format('channels_first')
    >>> keras.config.image_data_format()
    'channels_first'

    >>> # Set it back to `'channels_last'`
    >>> keras.config.set_image_data_format('channels_last')

    """
    global _IMAGE_DATA_FORMAT
    data_format = str(data_format).lower()
    if data_format not in {"channels_first", "channels_last"}:
        raise ValueError(
            "The `data_format` argument must be one of "
            "{'channels_first', 'channels_last'}. "
            f"Received: data_format={data_format}"
        )
    _IMAGE_DATA_FORMAT = data_format


@keras_export("keras.config.enable_flash_attention")
def enable_flash_attention():
    """Enable flash attention.

    Flash attention offers performance optimization for attention layers,
    making it especially useful for large language models (LLMs) that
    benefit from faster and more memory-efficient attention computations.

    Once enabled, supported layers like `MultiHeadAttention` will **attempt** to
    use flash attention for faster computations. By default, this feature is
    enabled.

    Note that enabling flash attention does not guarantee it will always be
    used. Typically, the inputs must be in `float16` or `bfloat16` dtype, and
    input layout requirements may vary depending on the backend.
    """
    from keras.src.backend.common import global_state

    global_state.set_global_attribute("flash_attention", None)


@keras_export("keras.config.disable_flash_attention")
def disable_flash_attention():
    """Disable flash attention.

    Flash attention offers performance optimization for attention layers,
    making it especially useful for large language models (LLMs) that
    benefit from faster and more memory-efficient attention computations.

    Once disabled, supported layers like `MultiHeadAttention` will not
    use flash attention for faster computations.
    """
    from keras.src.backend.common import global_state

    global_state.set_global_attribute("flash_attention", False)


@keras_export("keras.config.is_flash_attention_enabled")
def is_flash_attention_enabled():
    """Checks whether flash attention is globally enabled in Keras.

    Flash attention is a performance-optimized method for computing attention
    in large models, such as transformers, allowing for faster and more
    memory-efficient operations. This function checks the global Keras
    configuration to determine if flash attention is enabled for compatible
    layers (e.g., `MultiHeadAttention`).

    Note that enabling flash attention does not guarantee it will always be
    used. Typically, the inputs must be in `float16` or `bfloat16` dtype, and
    input layout requirements may vary depending on the backend.

    Returns:
        `False` if disabled; otherwise, it indicates that it is enabled.
    """
    from keras.src.backend.common import global_state

    return global_state.get_global_attribute("flash_attention", default=None)


@keras_export("keras.config.is_nnx_enabled")
def is_nnx_enabled():
    """Checks whether NNX specific features are enabled for the JAX backend.

    Returns:
        bool: `True` if NNX backend features are enabled, `False` otherwise.
        Defaults to `False`.
    """
    return _NNX_ENABLED


def set_nnx_enabled(value):
    global _NNX_ENABLED
    from keras.src.backend.common import global_state

    _NNX_ENABLED = bool(value)
    if _NNX_ENABLED:
        try:
            from flax import nnx  # noqa F401
        except ImportError:
            raise ImportError(
                "To use NNX with the JAX backend, you must install `flax`."
            )
    global_state.set_global_attribute("nnx_enabled", bool(value))


def standardize_data_format(data_format):
    """For backwards compatibility until pluggable backends are moved.

    https://github.com/keras-team/keras/issues/23979
    """
    from keras.src.backend.common import standardize_data_format as std_format

    return std_format(data_format)


# Set Keras base dir path given KERAS_HOME env variable, if applicable.
# Otherwise either ~/.keras or /tmp.
if "KERAS_HOME" in os.environ:
    _KERAS_DIR = os.environ.get("KERAS_HOME")
else:
    _keras_base_dir = os.path.expanduser("~")
    if not os.access(_keras_base_dir, os.W_OK):
        _keras_base_dir = "/tmp"
    _KERAS_DIR = os.path.join(_keras_base_dir, ".keras")


def keras_home():
    # Private accessor for the keras home location.
    return _KERAS_DIR


# Attempt to read Keras config file.
_config_path = os.path.expanduser(os.path.join(_KERAS_DIR, "keras.json"))
_x64_mode_config = None
if os.path.exists(_config_path):
    try:
        with open(_config_path) as f:
            _config = json.load(f)
    except ValueError:
        _config = {}
    _epsilon = _config.get("epsilon", epsilon())
    if not isinstance(_epsilon, float):
        raise ValueError(
            "Invalid `epsilon` configuration. "
            "Expected a float. "
            f"Received: epsilon={_epsilon}"
        )
    _backend = _config.get("backend", _BACKEND)
    _image_data_format = _config.get("image_data_format", image_data_format())
    if _image_data_format not in {"channels_last", "channels_first"}:
        raise ValueError(
            "Invalid `image_data_format` configuration. "
            "Expected one of {'channels_last', 'channels_first'}. "
            f"Received: image_data_format={_image_data_format}"
        )
    _nnx_enabled_config = _config.get("nnx_enabled", _NNX_ENABLED)
    # Applied with `set_x64_mode` at the end of this file, once the backend
    # is known.
    _x64_mode_config = _config.get("x64_mode")

    # Apply basic configs that don't cause circular import. `set_x64_mode()`
    # at the end of this file checks floatx and intx against the mode.
    set_floatx(_config.get("floatx"))
    set_intx(_config.get("intx"))
    # For error messages: these come from the file, not from the setters.
    _FLOATX_SOURCE = _INTX_SOURCE = f"from `{_config_path}`"
    _NNX_ENABLED = _nnx_enabled_config
    set_epsilon(_epsilon)
    set_image_data_format(_image_data_format)
    _BACKEND = _backend

# Save config file, if possible.
if not os.path.exists(_KERAS_DIR):
    try:
        os.makedirs(_KERAS_DIR)
    except OSError:
        # Except permission denied and potential race conditions
        # in multi-threaded environments.
        pass

if not os.path.exists(_config_path):
    _config = {
        "epsilon": epsilon(),
        "backend": _BACKEND,
        "image_data_format": image_data_format(),
    }
    try:
        with open(_config_path, "w") as f:
            f.write(json.dumps(_config, indent=4))
    except IOError:
        # Except permission denied.
        pass

# Set backend based on KERAS_BACKEND flag, if applicable.
if "KERAS_BACKEND" in os.environ:
    _backend = os.environ["KERAS_BACKEND"]
    if _backend:
        _BACKEND = _backend

# Fail here, before any other module imports the backend's package.
_check_backend_installed(_BACKEND)

if "KERAS_MAX_EPOCHS" in os.environ:
    _MAX_EPOCHS = int(os.environ["KERAS_MAX_EPOCHS"])
if "KERAS_MAX_STEPS_PER_EPOCH" in os.environ:
    _MAX_STEPS_PER_EPOCH = int(os.environ["KERAS_MAX_STEPS_PER_EPOCH"])


if _BACKEND != "tensorflow":
    # If we are not running on the tensorflow backend, we should stop tensorflow
    # from using all available GPU memory. See
    # https://www.tensorflow.org/guide/gpu#limiting_gpu_memory_growth
    os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"


@keras_export(
    [
        "keras.config.backend",
        "keras.backend.backend",
    ]
)
def backend():
    """Publicly accessible method for determining the current backend.

    Returns:
        String, the name of the backend Keras is currently using. One of
            `"tensorflow"`, `"torch"`, or `"jax"`.

    Example:

    >>> keras.config.backend()
    'tensorflow'

    """
    return _BACKEND


@keras_export(["keras.config.set_max_epochs"])
def set_max_epochs(max_epochs):
    """Limit the maximum number of epochs for any call to fit.

    This will cap the number of epochs for any training run using `model.fit()`.
    This is purely for debugging, and can also be set via the `KERAS_MAX_EPOCHS`
    environment variable to quickly run a script without modifying its source.

    Args:
        max_epochs: The integer limit on the number of epochs or `None`. If
            `None`, no limit is applied.
    """
    global _MAX_EPOCHS
    _MAX_EPOCHS = max_epochs


@keras_export(["keras.config.set_max_steps_per_epoch"])
def set_max_steps_per_epoch(max_steps_per_epoch):
    """Limit the maximum number of steps for any call to fit/evaluate/predict.

    This will cap the number of steps for single epoch of a call to `fit()`,
    `evaluate()`, or `predict()`. This is purely for debugging, and can also be
    set via the `KERAS_MAX_STEPS_PER_EPOCH` environment variable to quickly run
    a scrip without modifying its source.

    Args:
        max_steps_per_epoch: The integer limit on the number of steps per
            epoch or `None`. If `None`, no limit is applied.
    """
    global _MAX_STEPS_PER_EPOCH
    _MAX_STEPS_PER_EPOCH = max_steps_per_epoch


@keras_export(["keras.config.max_epochs"])
def max_epochs():
    """Get the maximum number of epochs for any call to fit.

    Retrieves the limit on the number of epochs set by
    `keras.config.set_max_epochs` or the `KERAS_MAX_EPOCHS` environment
    variable.

    Returns:
        The integer limit on the number of epochs or `None`, if no limit has
        been set.
    """
    return _MAX_EPOCHS


@keras_export(["keras.config.max_steps_per_epoch"])
def max_steps_per_epoch():
    """Get the maximum number of steps for any call to fit/evaluate/predict.

    Retrieves the limit on the number of steps per epoch set by
    `keras.config.set_max_steps_per_epoch` or the `KERAS_MAX_STEPS_PER_EPOCH`
    environment variable.

    Returns:
        The integer limit on the number of steps per epoch or `None`, if no
        limit has been set.
    """
    return _MAX_STEPS_PER_EPOCH


if "KERAS_NNX_ENABLED" in os.environ:
    env_val = os.environ["KERAS_NNX_ENABLED"].lower()
    if env_val == "true" or env_val == "1":
        _NNX_ENABLED = True
    else:
        _NNX_ENABLED = False

set_nnx_enabled(_NNX_ENABLED)

_x64_mode = os.environ.get("KERAS_X64_MODE") or _x64_mode_config
if _x64_mode is None and backend() == "jax":
    _x64_mode = _reconcile_jax_x64_options(None)
if _x64_mode is None:
    _x64_mode = "explicit_x64" if backend() == "tensorflow" else "off"

set_x64_mode(_x64_mode)  # Validates the configured mode and syncs JAX.

if "KERAS_USE_BACKEND_AGNOSTIC_OPS" in os.environ:
    env_val = os.environ["KERAS_USE_BACKEND_AGNOSTIC_OPS"].lower()
    _USE_BACKEND_AGNOSTIC_OPS = env_val in ("true", "1", "yes")


def _use_backend_agnostic_ops():
    """Returns the flag that checks if backend-agnostic ops are forced."""
    return _USE_BACKEND_AGNOSTIC_OPS


def _set_use_backend_agnostic_ops(value):
    """Internal helper to force backend-agnostic ops for testing/benchmarks."""
    global _USE_BACKEND_AGNOSTIC_OPS
    _USE_BACKEND_AGNOSTIC_OPS = bool(value)
