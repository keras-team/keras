import io
import json
import pickle
import zipfile

# Keys of the dict payload used when custom objects are embedded in a pickle.
_MODEL_BUF_KEY = "model_buf"
_CUSTOM_OBJECTS_KEY = "custom_objects"


class KerasSaveable:
    # Note: renaming this function will cause old pickles to be broken.
    # This is probably not a huge deal, as pickle should not be a recommended
    # saving format -- it should only be supported for use with distributed
    # computing frameworks.

    def _obj_type(self):
        raise NotImplementedError(
            "KerasSaveable subclases must provide an "
            "implementation for `obj_type()`"
        )

    @classmethod
    def _unpickle_model(cls, data):
        """Reconstructs a Keras object from the output of `__reduce__`.

        `data` is either:
        - A file-like object containing a `.keras` archive. This is the
          default format, and the only format produced by older versions of
          Keras.
        - A dict with a `"model_buf"` key containing the `.keras` archive and
          an optional `"custom_objects"` key containing the custom objects
          serialized with `cloudpickle`. This format is only produced within
          a `keras.saving.pickle_custom_objects_scope()`.
        """
        import keras.src.saving.saving_lib as saving_lib

        # pickle is not safe regardless of what you do.
        if isinstance(data, dict):
            model_buf = data[_MODEL_BUF_KEY]
            custom_objects = _load_custom_objects(data.get(_CUSTOM_OBJECTS_KEY))
        else:
            model_buf = data
            custom_objects = None
        return saving_lib._load_model_from_fileobj(
            model_buf,
            custom_objects=custom_objects,
            compile=True,
            safe_mode=False,
        )

    def __reduce__(self):
        """__reduce__ is used to customize the behavior of `pickle.pickle()`.

        The method returns a tuple of two elements: a function, and a list of
        arguments to pass to that function.  In this case we just leverage the
        keras saving library.

        Within a `keras.saving.pickle_custom_objects_scope()`, the custom
        objects used by this object are also embedded in the pickle.
        """
        import keras.src.saving.saving_lib as saving_lib
        from keras.src.saving import object_registration

        buf = io.BytesIO()
        saving_lib._save_model_to_fileobj(self, buf)

        if object_registration.in_pickle_custom_objects_scope():
            custom_objects_bytes = _dump_custom_objects(
                _get_used_custom_objects(buf)
            )
            if custom_objects_bytes is not None:
                return (
                    self._unpickle_model,
                    (
                        {
                            _MODEL_BUF_KEY: buf,
                            _CUSTOM_OBJECTS_KEY: custom_objects_bytes,
                        },
                    ),
                )

        # Default format, also used when there are no custom objects to
        # embed. Kept unchanged for compatibility with other Keras versions.
        return (
            self._unpickle_model,
            (buf,),
        )


def _import_cloudpickle():
    try:
        import cloudpickle
    except ImportError:
        raise ImportError(
            "Embedding custom objects when pickling Keras objects requires "
            "the `cloudpickle` package, which is not installed. Install it "
            "with `pip install cloudpickle`, or pickle outside of "
            "`keras.saving.pickle_custom_objects_scope()`."
        )
    return cloudpickle


def _get_used_custom_objects(model_buf):
    """Returns the custom objects referenced by a saved `.keras` archive.

    Only objects registered with `register_keras_serializable()` or exposed
    via `custom_object_scope()` are returned, keyed by their registered name.
    """
    import keras.src.saving.saving_lib as saving_lib

    position = model_buf.tell()
    try:
        model_buf.seek(0)
        with zipfile.ZipFile(model_buf, "r") as zf:
            config = json.loads(zf.read(saving_lib._CONFIG_FILENAME))
    finally:
        model_buf.seek(position)

    custom_objects = {}
    _collect_custom_objects(config, custom_objects)
    return custom_objects


def _collect_custom_objects(config, custom_objects):
    from keras.src.saving import object_registration

    if isinstance(config, (list, tuple)):
        for value in config:
            _collect_custom_objects(value, custom_objects)
        return
    if not isinstance(config, dict):
        return

    if "class_name" in config and "config" in config:
        if config["class_name"] == "function":
            # Functions are looked up by the name stored in `config`.
            names = (config["config"],)
        else:
            names = (config.get("registered_name"),)
        for name in names:
            if isinstance(name, str) and name not in custom_objects:
                obj = object_registration.get_registered_object(name)
                if obj is not None:
                    custom_objects[name] = obj

    for value in config.values():
        _collect_custom_objects(value, custom_objects)


def _dump_custom_objects(custom_objects):
    """Serializes custom objects by value with `cloudpickle`.

    The objects are serialized to bytes here rather than passed directly to
    the outer pickler, which may be the standard `pickle` module and would
    then only store references to them.
    """
    if not custom_objects:
        return None
    cloudpickle = _import_cloudpickle()
    return cloudpickle.dumps(custom_objects)


def _load_custom_objects(custom_objects_bytes):
    if not custom_objects_bytes:
        return None
    try:
        # `cloudpickle` output is loadable with the standard `pickle` module,
        # as long as `cloudpickle` is installed.
        return pickle.loads(custom_objects_bytes)
    except ModuleNotFoundError as e:
        if e.name is not None and e.name.split(".")[0] == "cloudpickle":
            raise ImportError(
                "This pickle contains custom objects embedded with "
                "`cloudpickle`, which is not installed. Install it with "
                "`pip install cloudpickle`."
            ) from e
        raise
