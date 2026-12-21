import json

import numpy as np
import pytest

from keras.src import callbacks
from keras.src import layers
from keras.src import testing
from keras.src.models import Sequential
from keras.src.utils import file_utils


class InterruptingCallback(callbacks.Callback):
    """A callback to intentionally interrupt training."""

    def __init__(self, steps_int, epoch_int):
        self.batch_count = 0
        self.epoch_count = 0
        self.steps_int = steps_int
        self.epoch_int = epoch_int

    def on_epoch_end(self, epoch, log=None):
        self.epoch_count += 1
        if self.epoch_int is not None and self.epoch_count == self.epoch_int:
            raise RuntimeError("EpochInterruption")

    def on_batch_end(self, batch, logs=None):
        self.batch_count += 1
        if self.steps_int is not None and self.batch_count == self.steps_int:
            raise RuntimeError("StepsInterruption")


class CanaryLayer(layers.Layer):
    def __init__(self):
        super().__init__()
        self.counter = self.add_weight(
            shape=(), initializer="zeros", dtype="float32", trainable=False
        )

    def call(self, x):
        self.counter.assign_add(1)
        return x


class BackupAndRestoreCallbackTest(testing.TestCase):
    def make_model(self):
        model = Sequential(
            [
                layers.Input((3,)),
                CanaryLayer(),
                layers.Dense(1),
            ]
        )
        model.compile(
            loss="mse",
            optimizer="sgd",
            metrics=["mse"],
        )
        return model

    # Check invalid save_freq, both string and non integer
    def test_save_freq_unknown_error(self):
        with self.assertRaisesRegex(ValueError, expected_regex="Invalid value"):
            callbacks.BackupAndRestore(
                backup_dir="backup_dir", save_freq="batch"
            )

        with self.assertRaisesRegex(ValueError, expected_regex="Invalid value"):
            callbacks.BackupAndRestore(backup_dir="backup_dir", save_freq=0.15)

    # Checking if after interruption, correct model params and
    # weights are loaded in step-wise backup
    @pytest.mark.requires_trainable_backend
    def test_best_case_step(self):
        temp_dir = self.get_temp_dir()
        backup_dir = file_utils.join(temp_dir, "subdir")
        self.assertFalse(file_utils.exists(backup_dir))

        model = self.make_model()
        cbk = callbacks.BackupAndRestore(backup_dir, save_freq=1)

        x_train = np.random.random((10, 3))
        y_train = np.random.random((10, 1))

        try:
            model.fit(
                x_train,
                y_train,
                batch_size=4,
                callbacks=[
                    cbk,
                    InterruptingCallback(steps_int=2, epoch_int=None),
                ],
                epochs=2,
                verbose=0,
            )
        except RuntimeError:
            self.assertTrue(file_utils.exists(backup_dir))
            self.assertEqual(cbk._current_epoch, 0)
            self.assertEqual(cbk._last_batch_seen, 1)
            self.assertEqual(int(model.layers[0].counter.value), 2)

            hist = model.fit(
                x_train, y_train, batch_size=4, callbacks=[cbk], epochs=5
            )

            self.assertEqual(cbk._current_epoch, 5)
            self.assertEqual(hist.epoch[-1], 4)
            # The resume skips the 2 batches of epoch 0 trained before the
            # interruption: 2 + 1 + 4 * 3 = 15, as without the interruption.
            self.assertEqual(int(model.layers[0].counter.value), 15)

    def _interrupt_then_resume(self, backup_dir, steps_int, epochs=3):
        """Interrupts a run after `steps_int` batches and resumes it.

        10 samples with batch_size=4 give 3 batches per epoch.
        """
        x_train = np.random.random((10, 3))
        y_train = np.random.random((10, 1))
        model = self.make_model()
        with self.assertRaisesRegex(RuntimeError, "StepsInterruption"):
            model.fit(
                x_train,
                y_train,
                batch_size=4,
                callbacks=[
                    callbacks.BackupAndRestore(backup_dir, save_freq=1),
                    InterruptingCallback(steps_int=steps_int, epoch_int=None),
                ],
                epochs=epochs,
                verbose=0,
            )
        model = self.make_model()
        hist = model.fit(
            x_train,
            y_train,
            batch_size=4,
            callbacks=[callbacks.BackupAndRestore(backup_dir, save_freq=1)],
            epochs=epochs,
            verbose=0,
        )
        return model, hist

    # Checking that a resume in the middle of an epoch trains each batch
    # once: the run takes as many optimizer steps as an uninterrupted one
    @pytest.mark.requires_trainable_backend
    def test_step_resume_mid_epoch_trains_each_batch_once(self):
        backup_dir = file_utils.join(self.get_temp_dir(), "subdir")
        # Interrupted after the 2nd batch of epoch 1 (5 batches in all).
        model, hist = self._interrupt_then_resume(backup_dir, steps_int=5)
        self.assertEqual(hist.epoch, [1, 2])
        self.assertEqual(int(model.optimizer.iterations), 9)
        self.assertEqual(int(model.layers[0].counter.value), 9)

    # Checking that a backup written on the last batch of an epoch resumes
    # at the start of the next epoch
    @pytest.mark.requires_trainable_backend
    def test_step_resume_after_last_batch_of_epoch(self):
        backup_dir = file_utils.join(self.get_temp_dir(), "subdir")
        model, hist = self._interrupt_then_resume(backup_dir, steps_int=3)
        self.assertEqual(hist.epoch, [1, 2])
        self.assertEqual(int(model.optimizer.iterations), 9)

    # Checking that a backup without "steps", written by an older version,
    # still resumes at the start of its epoch
    @pytest.mark.requires_trainable_backend
    def test_step_resume_from_backup_without_steps(self):
        backup_dir = file_utils.join(self.get_temp_dir(), "subdir")
        x_train = np.random.random((10, 3))
        y_train = np.random.random((10, 1))
        cbk = callbacks.BackupAndRestore(backup_dir, save_freq=1)
        with self.assertRaisesRegex(RuntimeError, "StepsInterruption"):
            self.make_model().fit(
                x_train,
                y_train,
                batch_size=4,
                callbacks=[
                    cbk,
                    InterruptingCallback(steps_int=5, epoch_int=None),
                ],
                epochs=3,
                verbose=0,
            )
        with open(cbk._training_metadata_path) as f:
            metadata = json.load(f)
        self.assertEqual(metadata["steps"], 2)
        del metadata["steps"]
        with open(cbk._training_metadata_path, "w") as f:
            json.dump(metadata, f)
        model = self.make_model()
        model.fit(
            x_train,
            y_train,
            batch_size=4,
            callbacks=[callbacks.BackupAndRestore(backup_dir, save_freq=1)],
            epochs=3,
            verbose=0,
        )
        # 5 batches before the interruption, then epochs 1 and 2 in full.
        self.assertEqual(int(model.optimizer.iterations), 11)

    # Checking if after interruption, correct model params and
    # weights are loaded in epoch-wise backup
    @pytest.mark.requires_trainable_backend
    def test_best_case_epoch(self):
        temp_dir = self.get_temp_dir()
        backup_dir = file_utils.join(temp_dir, "subdir")
        self.assertFalse(file_utils.exists(backup_dir))

        model = self.make_model()
        self.assertEqual(int(model.layers[0].counter.value), 0)
        cbk = callbacks.BackupAndRestore(
            backup_dir=backup_dir, save_freq="epoch"
        )

        x_train = np.random.random((10, 3))
        y_train = np.random.random((10, 1))

        try:
            model.fit(
                x_train,
                y_train,
                batch_size=4,
                callbacks=[
                    cbk,
                    InterruptingCallback(steps_int=None, epoch_int=2),
                ],
                epochs=6,
                verbose=0,
            )
        except RuntimeError:
            self.assertEqual(cbk._current_epoch, 2)
            self.assertTrue(file_utils.exists(backup_dir))
            self.assertEqual(int(model.layers[0].counter.value), 6)

            hist = model.fit(
                x_train, y_train, batch_size=4, callbacks=[cbk], epochs=5
            )
            self.assertEqual(cbk._current_epoch, 5)
            self.assertEqual(hist.epoch[-1], 4)
            self.assertEqual(int(model.layers[0].counter.value), 5 * 3)

    # Checking if after interruption and weights corruption, previous model
    # params and weights are loaded
    @pytest.mark.requires_trainable_backend
    def test_backup_corrupted(self):
        temp_dir = self.get_temp_dir()
        backup_dir = file_utils.join(temp_dir, "subdir")
        self.assertFalse(file_utils.exists(backup_dir))

        model = self.make_model()
        self.assertEqual(int(model.layers[0].counter.value), 0)
        cbk = callbacks.BackupAndRestore(
            backup_dir=backup_dir, save_freq="epoch", double_checkpoint=True
        )

        x_train = np.random.random((10, 3))
        y_train = np.random.random((10, 1))

        try:
            model.fit(
                x_train,
                y_train,
                batch_size=4,
                callbacks=[
                    cbk,
                    InterruptingCallback(steps_int=None, epoch_int=2),
                ],
                epochs=6,
                verbose=0,
            )
        except RuntimeError:
            self.assertEqual(cbk._current_epoch, 2)
            self.assertTrue(file_utils.exists(backup_dir))
            self.assertTrue(file_utils.exists(cbk._weights_path))
            self.assertTrue(file_utils.exists(cbk._training_metadata_path))
            self.assertTrue(file_utils.exists(cbk._prev_weights_path))
            self.assertTrue(file_utils.exists(cbk._prev_training_metadata_path))
            self.assertEqual(int(model.layers[0].counter.value), 6)

            # Corruption weights
            with file_utils.File(cbk._weights_path, "w") as f:
                f.write("0")

            hist = model.fit(
                x_train, y_train, batch_size=4, callbacks=[cbk], epochs=5
            )
            self.assertEqual(cbk._current_epoch, 5)
            self.assertEqual(hist.epoch[-1], 4)
            self.assertEqual(int(model.layers[0].counter.value), 5 * 3)

    # Checking if after interruption, when model is deleted
    @pytest.mark.requires_trainable_backend
    def test_model_deleted_case_epoch(self):
        temp_dir = self.get_temp_dir()
        backup_dir = file_utils.join(temp_dir, "subdir")
        self.assertFalse(file_utils.exists(backup_dir))

        model = self.make_model()
        cbk = callbacks.BackupAndRestore(backup_dir, save_freq="epoch")

        x_train = np.random.random((10, 3))
        y_train = np.random.random((10, 1))
        model.fit(
            x_train,
            y_train,
            batch_size=4,
            callbacks=[cbk],
            epochs=2,
            verbose=0,
        )
        self.assertFalse(file_utils.exists(backup_dir))

    def test_backup_dir_empty_error(self):
        with self.assertRaisesRegex(
            ValueError, expected_regex="Empty `backup_dir` argument passed"
        ):
            callbacks.BackupAndRestore(backup_dir="", save_freq="epoch")

    def test_backup_dir_none_error(self):
        with self.assertRaisesRegex(
            ValueError, expected_regex="Empty `backup_dir` argument passed"
        ):
            callbacks.BackupAndRestore(backup_dir=None, save_freq="epoch")
