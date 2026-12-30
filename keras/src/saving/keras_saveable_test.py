import contextlib
import io
import pickle
import sys

import numpy as np
import pytest

from keras.src import layers
from keras.src import models
from keras.src import testing
from keras.src.saving import keras_saveable
from keras.src.saving import object_registration
from keras.src.saving import saving_lib
from keras.src.saving.object_registration import pickle_custom_objects_scope


@contextlib.contextmanager
def registered(obj, package):
    """Registers `obj` for the duration of the block, then unregisters it."""
    object_registration.register_keras_serializable(package=package)(obj)
    name = object_registration.get_registered_name(obj)
    try:
        yield name
    finally:
        unregister(obj, name)


def unregister(obj, name):
    object_registration.GLOBAL_CUSTOM_OBJECTS.pop(name, None)
    object_registration.GLOBAL_CUSTOM_NAMES.pop(obj, None)


def make_custom_dense_class():
    # Defined locally so that `cloudpickle` serializes it by value and so that
    # it cannot be imported from this module by the deserialization logic.
    class CustomDense(layers.Layer):
        def __init__(self, units, **kwargs):
            super().__init__(**kwargs)
            self.units = units
            self.dense = layers.Dense(units)

        def call(self, x):
            return self.dense(x) + 1.0

        def get_config(self):
            config = super().get_config()
            config.update({"units": self.units})
            return config

    return CustomDense


def make_custom_activation():
    def custom_activation(x):
        return x * 2.0

    return custom_activation


def make_functional_model(*layers_to_apply):
    inputs = layers.Input(shape=(3,))
    x = inputs
    for layer in layers_to_apply:
        x = layer(x)
    return models.Model(inputs, x)


@pytest.mark.requires_trainable_backend
class PickleCustomObjectsTest(testing.TestCase):
    def test_default_format_is_unchanged(self):
        model = make_functional_model(layers.Dense(2))
        reconstructor, args = model.__reduce__()
        self.assertEqual(reconstructor, model._unpickle_model)
        self.assertLen(args, 1)
        self.assertIsInstance(args[0], io.BytesIO)

    def test_default_format_with_custom_objects_is_unchanged(self):
        CustomDense = make_custom_dense_class()
        with registered(CustomDense, "pickle_test_default"):
            model = make_functional_model(CustomDense(2))
            _, args = model.__reduce__()
            self.assertIsInstance(args[0], io.BytesIO)

    def test_unpickle_legacy_format(self):
        # Pickles created by older Keras versions call `_unpickle_model` with
        # a file-like object containing a `.keras` archive.
        model = make_functional_model(layers.Dense(2))
        buf = io.BytesIO()
        saving_lib._save_model_to_fileobj(model, buf)

        reloaded = models.Model._unpickle_model(buf)

        x = np.random.rand(4, 3)
        self.assertAllClose(reloaded.predict(x), model.predict(x))

    def test_scope_without_custom_objects_uses_default_format(self):
        model = make_functional_model(layers.Dense(2))
        with pickle_custom_objects_scope():
            _, args = model.__reduce__()
        self.assertIsInstance(args[0], io.BytesIO)

    def _check_embedded_custom_layer(self, dumps):
        CustomDense = make_custom_dense_class()
        with registered(CustomDense, "pickle_test_layer") as name:
            model = make_functional_model(CustomDense(2))
            x = np.random.rand(4, 3)
            expected = model.predict(x)

            with pickle_custom_objects_scope():
                data = dumps(model)
            without_custom_objects = dumps(model)

        # `CustomDense` is no longer registered nor importable.
        self.assertIsNone(object_registration.get_registered_object(name))
        with self.assertRaises((TypeError, ValueError)):
            pickle.loads(without_custom_objects)

        reloaded = pickle.loads(data)
        self.assertAllClose(reloaded.predict(x), expected)
        self.assertEqual(type(reloaded.layers[-1]).__name__, "CustomDense")
        # Loading does not register the embedded objects globally.
        self.assertIsNone(object_registration.get_registered_object(name))

    def test_embedded_custom_layer_stdlib_pickle(self):
        self._check_embedded_custom_layer(pickle.dumps)

    def test_embedded_custom_layer_cloudpickle(self):
        cloudpickle = pytest.importorskip("cloudpickle")
        self._check_embedded_custom_layer(cloudpickle.dumps)

    def test_embedded_custom_function(self):
        custom_activation = make_custom_activation()
        with registered(custom_activation, "pickle_test_fn") as name:
            model = make_functional_model(
                layers.Dense(2, activation=custom_activation)
            )
            x = np.random.rand(4, 3)
            expected = model.predict(x)
            with pickle_custom_objects_scope():
                data = pickle.dumps(model)

        self.assertIsNone(object_registration.get_registered_object(name))
        reloaded = pickle.loads(data)
        self.assertAllClose(reloaded.predict(x), expected)

    def test_embedded_custom_object_scope_objects(self):
        CustomDense = make_custom_dense_class()
        model = make_functional_model(CustomDense(2))
        x = np.random.rand(4, 3)
        expected = model.predict(x)
        with object_registration.custom_object_scope(
            {"CustomDense": CustomDense}
        ):
            with pickle_custom_objects_scope():
                data = pickle.dumps(model)

        reloaded = pickle.loads(data)
        self.assertAllClose(reloaded.predict(x), expected)

    def test_only_used_custom_objects_are_embedded(self):
        CustomDense = make_custom_dense_class()
        UnusedDense = make_custom_dense_class()
        custom_activation = make_custom_activation()
        with contextlib.ExitStack() as stack:
            used_layer_name = stack.enter_context(
                registered(CustomDense, "pickle_test_used")
            )
            unused_name = stack.enter_context(
                registered(UnusedDense, "pickle_test_unused")
            )
            used_fn_name = stack.enter_context(
                registered(custom_activation, "pickle_test_used")
            )
            model = make_functional_model(
                CustomDense(2), layers.Dense(2, activation=custom_activation)
            )
            with pickle_custom_objects_scope():
                _, args = model.__reduce__()

        self.assertIsInstance(args[0], dict)
        custom_objects = pickle.loads(args[0]["custom_objects"])
        self.assertEqual(
            set(custom_objects.keys()), {used_layer_name, used_fn_name}
        )
        self.assertNotIn(unused_name, custom_objects)

    def test_embedded_custom_objects_in_compile_config(self):
        def custom_loss(y_true, y_pred):
            return ((y_true - y_pred) ** 2) * 2.0

        with registered(custom_loss, "pickle_test_loss") as name:
            model = make_functional_model(layers.Dense(2))
            model.compile(optimizer="sgd", loss=custom_loss)
            with pickle_custom_objects_scope():
                _, args = model.__reduce__()

        custom_objects = pickle.loads(args[0]["custom_objects"])
        self.assertIn(name, custom_objects)

    def test_pickle_layer_with_embedded_custom_objects(self):
        # Pickling a layer (rather than a model) also works.
        custom_activation = make_custom_activation()
        with registered(custom_activation, "pickle_test_layer_fn") as name:
            layer = layers.Dense(2, activation=custom_activation)
            with pickle_custom_objects_scope():
                data = pickle.dumps(layer)
        self.assertIsNone(object_registration.get_registered_object(name))
        reloaded = pickle.loads(data)
        self.assertAllClose(reloaded.activation(np.array(3.0)), 6.0)

    def test_missing_cloudpickle_when_pickling(self):
        CustomDense = make_custom_dense_class()
        with registered(CustomDense, "pickle_test_missing"):
            model = make_functional_model(CustomDense(2))
            with pytest.MonkeyPatch.context() as mp:
                mp.setitem(sys.modules, "cloudpickle", None)
                with pickle_custom_objects_scope():
                    with self.assertRaisesRegex(ImportError, "cloudpickle"):
                        pickle.dumps(model)

    def test_missing_cloudpickle_without_custom_objects(self):
        # Nothing to embed: `cloudpickle` is not needed.
        model = make_functional_model(layers.Dense(2))
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(sys.modules, "cloudpickle", None)
            with pickle_custom_objects_scope():
                data = pickle.dumps(model)
        x = np.random.rand(4, 3)
        self.assertAllClose(pickle.loads(data).predict(x), model.predict(x))

    def test_missing_cloudpickle_when_unpickling(self):
        error = ModuleNotFoundError(
            "No module named 'cloudpickle'", name="cloudpickle"
        )

        def failing_loads(*args, **kwargs):
            raise error

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(keras_saveable.pickle, "loads", failing_loads)
            with self.assertRaisesRegex(ImportError, "pip install cloudpickle"):
                keras_saveable._load_custom_objects(b"data")


class PickleCustomObjectsScopeTest(testing.TestCase):
    def test_scope(self):
        in_scope = object_registration.in_pickle_custom_objects_scope
        self.assertFalse(in_scope())
        with pickle_custom_objects_scope():
            self.assertTrue(in_scope())
            with pickle_custom_objects_scope(enabled=False):
                self.assertFalse(in_scope())
            self.assertTrue(in_scope())
        self.assertFalse(in_scope())

    def test_scope_restored_on_error(self):
        in_scope = object_registration.in_pickle_custom_objects_scope
        with self.assertRaises(RuntimeError):
            with pickle_custom_objects_scope():
                raise RuntimeError()
        self.assertFalse(in_scope())
