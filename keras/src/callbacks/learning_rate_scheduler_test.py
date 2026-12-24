import numpy as np
import pytest

from keras.src import callbacks
from keras.src import layers
from keras.src import ops
from keras.src import optimizers
from keras.src import testing
from keras.src.models import Sequential
from keras.src.testing import test_utils
from keras.src.utils import io_utils
from keras.src.utils import numerical_utils


class LearningRateSchedulerTest(testing.TestCase):
    def setUp(self):
        super().setUp()

        (x_train, y_train), _ = test_utils.get_test_data(
            train_samples=10,
            test_samples=10,
            input_shape=(3,),
            num_classes=2,
        )
        y_train = numerical_utils.to_categorical(y_train)

        model = Sequential([layers.Dense(5), layers.Dense(2)])

        model.compile(
            loss="mse",
            optimizer="sgd",
        )

        self.model = model
        self.x_train = x_train
        self.y_train = y_train

    @pytest.mark.requires_trainable_backend
    def test_updates_learning_rate(self):
        lr_scheduler = callbacks.LearningRateScheduler(
            lambda step: 1.0 / (2.0 + step), verbose=1
        )

        self.model.fit(
            self.x_train,
            self.y_train,
            callbacks=[lr_scheduler],
            epochs=1,
        )

        self.assertEqual(self.model.optimizer.learning_rate.value, 0.5)

    @pytest.mark.requires_trainable_backend
    def test_verbose_logging(self):
        lr_scheduler = callbacks.LearningRateScheduler(
            lambda step: 1.0 / (1.0 + step), verbose=1
        )
        io_utils.disable_interactive_logging()
        io_utils.set_logging_verbosity("INFO")

        with self.assertLogs() as logs:
            self.model.fit(
                self.x_train,
                self.y_train,
                callbacks=[lr_scheduler],
                epochs=1,
            )
            expected_log = "LearningRateScheduler setting learning rate to 1.0"
            self.assertTrue(any(expected_log in log for log in logs.output))

    @pytest.mark.requires_trainable_backend
    def test_schedule_dependent_on_previous_learning_rate(self):
        lr_scheduler = callbacks.LearningRateScheduler(lambda step, lr: lr / 2)

        initial_lr = 0.03
        self.model.compile(
            loss="mse",
            optimizer=optimizers.Adam(initial_lr),
        )

        self.model.fit(
            self.x_train,
            self.y_train,
            callbacks=[lr_scheduler],
            epochs=2,
        )
        self.assertEqual(
            self.model.optimizer.learning_rate.value, initial_lr / 4.0
        )

    @pytest.mark.requires_trainable_backend
    def test_throws_when_optimizer_has_schedule(self):
        lr_scheduler = callbacks.LearningRateScheduler(lambda step, lr: lr / 2)

        self.model.compile(
            loss="mse",
            optimizer=optimizers.Adam(
                optimizers.schedules.PolynomialDecay(
                    initial_learning_rate=0.1, decay_steps=10
                )
            ),
        )

        with self.assertRaisesRegex(
            TypeError,
            "This optimizer was created with a `LearningRateSchedule`",
        ):
            self.model.fit(
                self.x_train,
                self.y_train,
                callbacks=[lr_scheduler],
                epochs=2,
            )

    @pytest.mark.requires_trainable_backend
    def test_learning_rate_in_history(self):
        lr_scheduler = callbacks.LearningRateScheduler(lambda step, lr: 0.5)

        history = self.model.fit(
            self.x_train,
            self.y_train,
            callbacks=[lr_scheduler],
            epochs=1,
        )

        self.assertTrue("learning_rate" in history.history)
        self.assertEqual(type(history.history["learning_rate"][0]), float)
        self.assertEqual(history.history["learning_rate"][0], 0.5)

    @pytest.mark.requires_trainable_backend
    def test_schedule_returning_scalar_tensor(self):
        lr_scheduler = callbacks.LearningRateScheduler(
            lambda epoch, lr: lr * ops.exp(-0.1)
        )
        initial_lr = 0.01
        self.model.compile(
            loss="mse",
            optimizer=optimizers.SGD(initial_lr),
        )

        history = self.model.fit(
            self.x_train,
            self.y_train,
            callbacks=[lr_scheduler],
            epochs=2,
        )

        expected = initial_lr * float(np.exp(-0.2))
        self.assertAllClose(
            self.model.optimizer.learning_rate.value, expected, atol=1e-6
        )
        self.assertEqual(type(history.history["learning_rate"][0]), float)

    def test_schedule_returning_numpy_float_and_scalar_tensor(self):
        class _DummyOptimizer:
            def __init__(self, lr):
                self.learning_rate = lr

        for value in (
            np.float16(0.25),
            np.float32(0.25),
            np.float64(0.25),
            ops.convert_to_tensor(0.25, dtype="float32"),
        ):
            opt = _DummyOptimizer(0.5)
            cb = callbacks.LearningRateScheduler(lambda epoch, lr, v=value: v)
            updated = cb._update_optimizer_lr(opt, 0)
            self.assertIs(type(updated), float)
            self.assertAllClose(opt.learning_rate, 0.25)

    def test_schedule_rejects_non_scalar_or_non_float_tensor(self):
        class _DummyOptimizer:
            def __init__(self, lr):
                self.learning_rate = lr

        for bad_value in (
            ops.convert_to_tensor([0.1, 0.2], dtype="float32"),
            ops.convert_to_tensor(1, dtype="int32"),
            "0.1",
            1,
        ):
            opt = _DummyOptimizer(0.5)
            cb = callbacks.LearningRateScheduler(
                lambda epoch, lr, v=bad_value: v
            )
            with self.assertRaisesRegex(
                ValueError,
                "The output of the `schedule` function should be a float.",
            ):
                cb._update_optimizer_lr(opt, 0)
