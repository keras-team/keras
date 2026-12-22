from unittest import mock

import numpy as np
import pytest
from absl.testing import parameterized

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
            self.assertEqual(int(model.layers[0].counter.value), 17)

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

    # Checking if after interruption and training metadata corruption (e.g. a
    # crash while it was being written), previous model params and weights
    # are loaded
    @parameterized.named_parameters(
        ("empty", ""),
        ("truncated", '{"epoch": 2, "ba'),
    )
    @pytest.mark.requires_trainable_backend
    def test_backup_metadata_corrupted(self, corrupted_metadata):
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

        with self.assertRaisesRegex(RuntimeError, "EpochInterruption"):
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
        self.assertEqual(cbk._current_epoch, 2)
        self.assertTrue(file_utils.exists(cbk._prev_weights_path))
        self.assertTrue(file_utils.exists(cbk._prev_training_metadata_path))
        self.assertEqual(int(model.layers[0].counter.value), 6)

        # Corrupt the training metadata.
        with file_utils.File(cbk._training_metadata_path, "w") as f:
            f.write(corrupted_metadata)

        # The previous backup (end of epoch 1) is restored.
        hist = model.fit(
            x_train, y_train, batch_size=4, callbacks=[cbk], epochs=5
        )
        self.assertEqual(hist.epoch, [1, 2, 3, 4])
        self.assertEqual(cbk._current_epoch, 5)
        self.assertEqual(int(model.layers[0].counter.value), 5 * 3)

    # Checking if an interruption while the training metadata is being written
    # leaves the previous backup intact
    @pytest.mark.requires_trainable_backend
    def test_interrupted_metadata_write_keeps_previous_backup(self):
        temp_dir = self.get_temp_dir()
        backup_dir = file_utils.join(temp_dir, "subdir")

        model = self.make_model()
        cbk = callbacks.BackupAndRestore(
            backup_dir=backup_dir, save_freq="epoch", delete_checkpoint=False
        )

        x_train = np.random.random((10, 3))
        y_train = np.random.random((10, 1))
        model.fit(
            x_train, y_train, batch_size=4, callbacks=[cbk], epochs=2, verbose=0
        )
        with file_utils.File(cbk._training_metadata_path, "r") as f:
            saved_metadata = f.read()
        self.assertEqual(int(model.layers[0].counter.value), 2 * 3)

        # Change the weights so that a save of the new weights would be
        # detected after restoring.
        model.layers[0].counter.assign(100.0)

        # Simulate a crash after the metadata file is opened for writing and
        # before its content is written.
        real_file = file_utils.File

        def interrupted_file(path, mode="r"):
            f = real_file(path, mode)
            if "w" in mode and "training_metadata" in str(path):
                f.close()
                raise RuntimeError("WriteInterruption")
            return f

        with mock.patch.object(file_utils, "File", interrupted_file):
            with self.assertRaisesRegex(RuntimeError, "WriteInterruption"):
                cbk._save_model()

        with file_utils.File(cbk._training_metadata_path, "r") as f:
            self.assertEqual(f.read(), saved_metadata)

        # Training resumes from the last complete backup, with the weights
        # matching the training metadata.
        hist = model.fit(
            x_train, y_train, batch_size=4, callbacks=[cbk], epochs=4, verbose=0
        )
        self.assertEqual(hist.epoch, [2, 3])
        self.assertEqual(int(model.layers[0].counter.value), 4 * 3)
        self.assertFalse(file_utils.exists(cbk._tmp_weights_path))
        self.assertFalse(file_utils.exists(cbk._tmp_training_metadata_path))

    # Checking if an interruption between renaming the weights and renaming
    # the training metadata into place is completed on the next run, so the
    # restored weights match the restored training metadata
    @pytest.mark.requires_trainable_backend
    def test_interrupted_between_renames_completes_save(self):
        temp_dir = self.get_temp_dir()
        backup_dir = file_utils.join(temp_dir, "subdir")

        model = self.make_model()
        cbk = callbacks.BackupAndRestore(
            backup_dir=backup_dir, save_freq="epoch", delete_checkpoint=False
        )

        x_train = np.random.random((10, 3))
        y_train = np.random.random((10, 1))
        model.fit(
            x_train, y_train, batch_size=4, callbacks=[cbk], epochs=2, verbose=0
        )
        self.assertEqual(int(model.layers[0].counter.value), 2 * 3)

        # Save a new state (epoch 3, counter 100) and simulate a crash after
        # the weights are renamed into place, before the training metadata.
        cbk._current_epoch = 3
        model.layers[0].counter.assign(100.0)
        real_rename = file_utils.rename

        def interrupted_rename(src, dst):
            if "training_metadata" in str(dst):
                raise RuntimeError("RenameInterruption")
            return real_rename(src, dst)

        with mock.patch.object(file_utils, "rename", interrupted_rename):
            with self.assertRaisesRegex(RuntimeError, "RenameInterruption"):
                cbk._save_model()

        # Training resumes from the new state: epoch 3 with counter 100.
        hist = model.fit(
            x_train, y_train, batch_size=4, callbacks=[cbk], epochs=5, verbose=0
        )
        self.assertEqual(hist.epoch, [3, 4])
        self.assertEqual(int(model.layers[0].counter.value), 100 + 2 * 3)
        self.assertFalse(file_utils.exists(cbk._tmp_weights_path))
        self.assertFalse(file_utils.exists(cbk._tmp_training_metadata_path))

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
