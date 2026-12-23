import warnings

from keras.src import tree
from keras.src.backend import config
from keras.src.backend.common import standardize_shape
from keras.src.export.export_utils import convert_spec_to_tensor
from keras.src.export.export_utils import get_input_signature
from keras.src.export.export_utils import make_tf_tensor_spec
from keras.src.export.saved_model import DEFAULT_ENDPOINT_NAME
from keras.src.export.saved_model import ExportArchive
from keras.src.utils import io_utils


def export_openvino(
    model, filepath, verbose=None, input_signature=None, **kwargs
):
    """Export the model as an OpenVINO IR artifact for inference.

    This method exports the model to the OpenVINO IR format,
    which includes two files:
    a `.xml` file containing the model structure and a `.bin` file
    containing the weights.
    The exported model contains only the forward pass
    (i.e., the model's `call()` method), and can be deployed with the
    OpenVINO Runtime for fast inference on CPU and other Intel hardware.

    Args:
        filepath: `str` or `pathlib.Path`. Path to the output `.xml` file.
        The corresponding `.bin` file will be saved alongside it.
        verbose: Optional `bool`. Whether to print a confirmation message
        after export. If `None`, it uses the default verbosity configured
        by the backend.
        input_signature: Optional. Specifies the shape and dtype of the
        model inputs. If not provided, it will be inferred.
        **kwargs: Additional keyword arguments.

     Example:

    ```python
    import keras

    # Define or load a Keras model
    model = keras.models.Sequential([
        keras.layers.Input(shape=(128,)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(10)
    ])

    # Export to OpenVINO IR
    model.export("model.xml", format="openvino")
    ```
    """
    if not filepath.endswith(".xml"):
        raise ValueError(
            "The OpenVINO export requires the filepath to end with '.xml'. "
            f"Got: filepath={filepath}"
        )

    import openvino as ov

    actual_verbose = verbose if verbose is not None else True

    if input_signature is None:
        input_signature = get_input_signature(model)

    if config.backend() == "openvino":
        from keras_openvino.src.openvino_export import (
            get_model_for_openvino_export,
        )

        ov_model = get_model_for_openvino_export(model, input_signature)
    elif config.backend() in ("tensorflow", "jax"):
        inputs = tree.map_structure(make_tf_tensor_spec, input_signature)
        decorated_fn = get_concrete_fn(model, inputs, **kwargs)
        ov_model = ov.convert_model(decorated_fn)
        # tf.function / tf.nest flattens dict inputs in sorted key order,
        # unlike Torch which preserves dict insertion order, so sort keys here
        # to keep OpenVINO input names aligned with the converted model inputs.
        set_names(ov_model, inputs, sort_dict_keys=True)
    elif config.backend() == "torch":
        import torch

        dynamic_shapes = _build_torch_dynamic_shapes(input_signature, torch)
        # Use 2 for dynamic dims to avoid torch.export's 0/1 specialization.
        sample_inputs = tree.map_structure(
            lambda x: convert_spec_to_tensor(x, replace_none_number=2),
            input_signature,
        )
        sample_inputs = tuple(sample_inputs)
        if hasattr(model, "eval"):
            model.eval()
        # Snapshot `_build_shapes_dict` across layers so `torch.export.export`
        # tracing cannot mutate key order (e.g., sorting dict input keys) and
        # affect subsequent exports.
        saved_build_shapes = [
            (layer, _copy_build_shapes(layer._build_shapes_dict))
            for layer in model._flatten_layers()
            if getattr(layer, "_build_shapes_dict", None) is not None
        ]
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r".*not properly registered as a submodule.*",
                )
                exported_program = torch.export.export(
                    model,
                    sample_inputs,
                    dynamic_shapes=dynamic_shapes,
                    strict=False,
                )
                # Lower to Core ATen ops supported by OpenVINO's FX frontend,
                # while keeping scaled_dot_product_attention undecomposed so
                # OpenVINO maps it to its native ScaledDotProductAttention op.
                decomp_table = dict(torch.export.default_decompositions())
                decomp_table.pop(
                    torch.ops.aten.scaled_dot_product_attention.default, None
                )
                exported_program = exported_program.run_decompositions(
                    decomp_table
                )
        finally:
            for layer, shapes_dict in saved_build_shapes:
                layer._build_shapes_dict = shapes_dict
        ov_model = ov.convert_model(exported_program)
        _apply_torch_input_shapes_and_names(
            ov_model, input_signature, exported_program, ov
        )
    else:
        raise NotImplementedError(
            "`export_openvino` is only compatible with OpenVINO, "
            "TensorFlow, JAX and Torch backends."
        )

    ov.serialize(ov_model, filepath)

    if actual_verbose:
        io_utils.print_msg(f"Saved OpenVINO IR at '{filepath}'.")


def _copy_build_shapes(obj):
    if isinstance(obj, dict):
        return {k: _copy_build_shapes(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_copy_build_shapes(v) for v in obj]
    if isinstance(obj, tuple):
        if hasattr(obj, "_fields"):
            return type(obj)(*(_copy_build_shapes(v) for v in obj))
        return tuple(_copy_build_shapes(v) for v in obj)
    return obj


def _flatten_specs(structure):
    # Preserve dict insertion order to match `torch.export` (unlike
    # `tree.flatten`, which sorts dict keys alphabetically).
    if isinstance(structure, dict):
        for v in structure.values():
            yield from _flatten_specs(v)
    elif isinstance(structure, (list, tuple)):
        for v in structure:
            yield from _flatten_specs(v)
    else:
        yield structure


def _build_torch_dynamic_shapes(input_signature, torch):
    def _spec_to_dim_dict(spec):
        return {
            axis: torch.export.Dim.DYNAMIC
            for axis, size in enumerate(standardize_shape(spec.shape))
            if size is None
        }

    mapped = tree.map_structure(_spec_to_dim_dict, input_signature)
    return {"args": tuple(mapped)}


def _apply_torch_input_shapes_and_names(
    ov_model, input_signature, exported_program, ov
):
    specs = list(_flatten_specs(input_signature))
    names = list(collect_names(input_signature))

    if len(ov_model.inputs) == len(specs):
        matched_indices = list(range(len(specs)))
    else:
        # OpenVINO's FX frontend can drop unused inputs (e.g., an unused
        # leading input), so match surviving inputs back to `input_signature`.
        user_inputs = list(exported_program.graph_signature.user_inputs)
        placeholder_to_idx = {name: i for i, name in enumerate(user_inputs)}
        matched_indices = []
        for ov_input in ov_model.inputs:
            candidate_names = [
                ov_input.get_node().get_friendly_name(),
                *sorted(ov_input.get_names()),
            ]
            idx = None
            for cname in candidate_names:
                if cname in placeholder_to_idx:
                    idx = placeholder_to_idx[cname]
                    break
                if cname.startswith("input") and cname[5:].isdigit():
                    parsed = int(cname[5:])
                    if 0 <= parsed < len(specs):
                        idx = parsed
                        break
            matched_indices.append(idx)

    reshape_map = {}
    for ov_input, idx in zip(ov_model.inputs, matched_indices):
        if idx is None:
            continue
        spec = specs[idx]
        reshape_map[ov_input] = ov.PartialShape(
            [-1 if d is None else d for d in standardize_shape(spec.shape)]
        )
    if reshape_map:
        ov_model.reshape(reshape_map)

    for ov_input, idx in zip(ov_model.inputs, matched_indices):
        if idx is None:
            continue
        name = names[idx]
        ov_input.get_node().set_friendly_name(name)
        ov_input.tensor.set_names({name})


def collect_names(structure, sort_dict_keys=False):
    if isinstance(structure, dict):
        items = (
            sorted(structure.items()) if sort_dict_keys else structure.items()
        )
        for k, v in items:
            if isinstance(v, (dict, list, tuple)):
                yield from collect_names(v, sort_dict_keys=sort_dict_keys)
            else:
                yield k
    elif isinstance(structure, (list, tuple)):
        for v in structure:
            yield from collect_names(v, sort_dict_keys=sort_dict_keys)
    else:
        if hasattr(structure, "name") and structure.name:
            yield structure.name
        else:
            yield "input"


def set_names(model, inputs, sort_dict_keys=False):
    names = list(collect_names(inputs, sort_dict_keys=sort_dict_keys))
    for ov_input, name in zip(model.inputs, names):
        ov_input.get_node().set_friendly_name(name)
        ov_input.tensor.set_names({name})


def _check_jax_kwargs(kwargs):
    kwargs = kwargs.copy()
    if "is_static" not in kwargs:
        kwargs["is_static"] = True
    if "jax2tf_kwargs" not in kwargs:
        kwargs["jax2tf_kwargs"] = {
            "enable_xla": False,
            "native_serialization": False,
        }
    if kwargs["is_static"] is not True:
        raise ValueError(
            "`is_static` must be `True` in `kwargs` when using the jax backend."
        )
    if kwargs["jax2tf_kwargs"]["enable_xla"] is not False:
        raise ValueError(
            "`enable_xla` must be `False` in `kwargs['jax2tf_kwargs']` "
            "when using the jax backend."
        )
    if kwargs["jax2tf_kwargs"]["native_serialization"] is not False:
        raise ValueError(
            "`native_serialization` must be `False` in "
            "`kwargs['jax2tf_kwargs']` when using the jax backend."
        )
    return kwargs


def get_concrete_fn(model, input_signature, **kwargs):
    if config.backend() == "jax":
        kwargs = _check_jax_kwargs(kwargs)
    export_archive = ExportArchive()
    export_archive.track_and_add_endpoint(
        DEFAULT_ENDPOINT_NAME, model, input_signature, **kwargs
    )
    if config.backend() == "tensorflow":
        export_archive._filter_and_track_resources()
    return export_archive._get_concrete_fn(DEFAULT_ENDPOINT_NAME)
