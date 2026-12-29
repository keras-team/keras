import json

from keras.src.api_export import keras_export
from keras.src.callbacks.callback import Callback
from keras.src.saving import saving_lib
from keras.src.utils import file_utils


@keras_export("keras.callbacks.BackupAndRestore")
class BackupAndRestore(Callback):
    """Callback to back up and restore the training state.

    `BackupAndRestore` callback is intended to recover training from an
    interruption that has happened in the middle of a `Model.fit` execution, by
    backing up the training states in a temporary checkpoint file, at the end of
    each epoch. Each backup overwrites the previously written checkpoint file,
    so at any given time there is at most one such checkpoint file for
    backup/restoring purpose.

    If training restarts before completion, the training state (which includes
    the `Model` weights and epoch number) is restored to the most recently saved
    state at the beginning of a new `Model.fit` run. At the completion of a
    `Model.fit` run, the temporary checkpoint file is deleted.

    Note that the user is responsible to bring jobs back after the interruption.
    This callback is important for the backup and restore mechanism for fault
    tolerance purpose, and the model to be restored from a previous checkpoint
    is expected to be the same as the one used to back up. If user changes
    arguments passed to compile or fit, the checkpoint saved for fault tolerance
    can become invalid.

    Example:

    >>> class InterruptingCallback(keras.callbacks.Callback):
    ...   def on_epoch_begin(self, epoch, logs=None):
    ...     if epoch == 4:
    ...       raise RuntimeError('Interrupting!')
    >>> callback = keras.callbacks.BackupAndRestore(backup_dir="/tmp/backup")
    >>> model = keras.models.Sequential([keras.layers.Dense(10)])
    >>> model.compile(keras.optimizers.SGD(), loss='mse')
    >>> model.build(input_shape=(None, 20))
    >>> try:
    ...   model.fit(np.arange(100).reshape(5, 20), np.zeros(5), epochs=10,
    ...             batch_size=1, callbacks=[callback, InterruptingCallback()],
    ...             verbose=0)
    ... except:
    ...   pass
    >>> history = model.fit(np.arange(100).reshape(5, 20), np.zeros(5),
    ...                     epochs=10, batch_size=1, callbacks=[callback],
    ...                     verbose=0)
    >>> # Only 6 more epochs are run, since first training got interrupted at
    >>> # zero-indexed epoch 4, second training will continue from 4 to 9.
    >>> len(history.history['loss'])
    >>> 6

    Args:
        backup_dir: String, path of directory where to store the data
            needed to restore the model. The directory
            cannot be reused elsewhere to store other files, e.g. by the
            `BackupAndRestore` callback of another training run,
            or by another callback (e.g. `ModelCheckpoint`)
            of the same training run. With the PyTorch backend, in a
            multi-process run, only process 0 writes to it, so put it on a
            filesystem that all the processes share.
        save_freq: `"epoch"`, integer, or `False`. When set to `"epoch"`
          the callback saves the checkpoint at the end of each epoch.
          When set to an integer, the callback saves the checkpoint every
          `save_freq` batches. Set `save_freq=False` only if using
          preemption checkpointing (i.e. with `save_before_preemption=True`).
        double_checkpoint: Boolean. If enabled, `BackupAndRestore` callback
          will save 2 last training states (current and previous). After
          interruption if current state can't be loaded due to IO error
          (e.g. file corrupted) or its training metadata can't be parsed, it
          will try to restore previous one. Such
          behaviour will consume twice more space on disk, but increase fault
          tolerance. Defaults to `False`.
        delete_checkpoint: Boolean. This `BackupAndRestore`
          callback works by saving a checkpoint to back up the training state.
          If `delete_checkpoint=True`, the checkpoint will be deleted after
          training is finished. Use `False` if you'd like to keep the checkpoint
          for future usage. Defaults to `True`.
    """

    def __init__(
        self,
        backup_dir,
        save_freq="epoch",
        double_checkpoint=False,
        delete_checkpoint=True,
    ):
        super().__init__()
        self.save_freq = save_freq
        self.double_checkpoint = double_checkpoint
        self.delete_checkpoint = delete_checkpoint
        self._batches_seen_since_last_saving = 0
        self._last_batch_seen = 0
        self._current_epoch = 0

        if not backup_dir:
            raise ValueError("Empty `backup_dir` argument passed")
        self.backup_dir = backup_dir
        self._weights_path = file_utils.join(backup_dir, "latest.weights.h5")
        self._training_metadata_path = file_utils.join(
            backup_dir, "training_metadata.json"
        )
        self._prev_weights_path = f"{self._weights_path}.bkp"
        self._prev_training_metadata_path = (
            f"{self._training_metadata_path}.bkp"
        )
        # Both backup files are first written to temporary paths in
        # `backup_dir` and only then renamed into place, so an interruption
        # during a save never leaves a partially written file at a final path.
        # If a save is interrupted between the two renames, it is completed by
        # `_recover_interrupted_save()` on the next `fit()`, so the weights
        # and training metadata always stay consistent.
        self._tmp_weights_path = file_utils.join(
            backup_dir, "latest.tmp.weights.h5"
        )
        self._tmp_training_metadata_path = f"{self._training_metadata_path}.tmp"
        if save_freq != "epoch" and not isinstance(save_freq, int):
            raise ValueError(
                "Invalid value for argument `save_freq`. "
                f"Received: save_freq={save_freq}. "
                "Expected either 'epoch' or an integer value."
            )

    def on_train_begin(self, logs=None):
        self._recover_interrupted_save()
        try:
            self._load_model()
        except (OSError, json.JSONDecodeError) as e:
            # Weights or training metadata may be corrupted. Trying to load
            # previous one.
            if not file_utils.exists(self._prev_weights_path):
                raise e
            file_utils.copy(self._prev_weights_path, self._weights_path)
            if file_utils.exists(self._prev_training_metadata_path):
                file_utils.copy(
                    self._prev_training_metadata_path,
                    self._training_metadata_path,
                )
            elif file_utils.exists(self._training_metadata_path):
                file_utils.remove(self._training_metadata_path)
            self._load_model()

    def _recover_interrupted_save(self):
        """Brings the backup to a consistent state after an interrupted save.

        `_save_model()` writes the temporary weights, then the temporary
        training metadata, then renames the weights and finally the training
        metadata into place. The temporary files left behind therefore tell
        how far an interrupted save got.
        """
        if file_utils.exists(self._tmp_weights_path):
            # Interrupted before any rename: the files at the final paths are
            # still the previous, consistent backup. Discard the partial save.
            file_utils.remove(self._tmp_weights_path)
            if file_utils.exists(self._tmp_training_metadata_path):
                file_utils.remove(self._tmp_training_metadata_path)
        elif file_utils.exists(self._tmp_training_metadata_path):
            # Interrupted between the two renames: the new weights are already
            # in place and the matching training metadata was fully written,
            # so complete the save.
            file_utils.rename(
                self._tmp_training_metadata_path, self._training_metadata_path
            )

    def _load_model(self):
        """Get training state from temporary file and restore it."""
        if not self.model.built:
            raise ValueError(
                "To use the BackupAndRestore callback, "
                "you model must be built before you call `fit()`. "
                f"Model {self.model} is unbuilt. You can build it "
                "beforehand by calling it on a batch of data."
            )
        if file_utils.exists(self._weights_path):
            if (
                self.model.optimizer is not None
                and not self.model.optimizer.built
            ):
                # Make sure optimizer weights exist before loading.
                self.model.optimizer.build(self.model.trainable_variables)
            self.model.load_weights(self._weights_path)

        if file_utils.exists(self._training_metadata_path):
            with file_utils.File(self._training_metadata_path, "r") as f:
                training_metadata = json.loads(f.read())
            epoch = training_metadata["epoch"]
            self.model._initial_epoch = epoch

    def on_epoch_end(self, epoch, logs=None):
        self._current_epoch = epoch + 1
        self._last_batch_seen = 0
        if self.save_freq == "epoch":
            self._save_model()

    def on_train_batch_end(self, batch, logs=None):
        if self._should_save_on_batch(batch):
            self._save_model()

    def _save_model(self):
        """Saves the model.

        Args:
            epoch: the epoch this iteration is in.
            batch: the batch this iteration is in. `None` if the `save_freq`
                is set to `"epoch"`.
            logs: the `logs` dict passed in to `on_batch_end` or `on_epoch_end`.
        """
        if not saving_lib._is_writing_process():
            # With the PyTorch backend, only process 0 writes the backup. The
            # other processes save the weights too, because gathering sharded
            # variables needs all of them, but they write no file.
            self.model.save_weights(filepath=self._weights_path, overwrite=True)
            return
        # Create host directory if it doesn't exist.
        if not file_utils.exists(self.backup_dir):
            file_utils.makedirs(self.backup_dir)
        if self.double_checkpoint and file_utils.exists(self._weights_path):
            file_utils.copy(self._weights_path, self._prev_weights_path)
        if self.double_checkpoint and file_utils.exists(
            self._training_metadata_path
        ):
            file_utils.copy(
                self._training_metadata_path, self._prev_training_metadata_path
            )
        # Remove a stale temporary metadata file from an earlier interrupted
        # save, so that an existing temporary metadata file always belongs to
        # the weights of the current save (see `_recover_interrupted_save()`).
        if file_utils.exists(self._tmp_training_metadata_path):
            file_utils.remove(self._tmp_training_metadata_path)
        # Write both temporary files before renaming either of them, so the
        # weights and training metadata at the final paths stay consistent.
        self.model.save_weights(filepath=self._tmp_weights_path, overwrite=True)
        training_metadata = {
            "epoch": self._current_epoch,
            "batch": self._last_batch_seen,
        }
        with file_utils.File(self._tmp_training_metadata_path, "w") as f:
            f.write(json.dumps(training_metadata))
        file_utils.rename(self._tmp_weights_path, self._weights_path)
        file_utils.rename(
            self._tmp_training_metadata_path, self._training_metadata_path
        )

    def _should_save_on_batch(self, batch):
        """Handles batch-level saving logic, supports steps_per_execution."""
        if self.save_freq == "epoch":
            return False
        if batch <= self._last_batch_seen:  # New epoch.
            add_batches = batch + 1  # batches are zero-indexed.
        else:
            add_batches = batch - self._last_batch_seen
        self._batches_seen_since_last_saving += add_batches
        self._last_batch_seen = batch

        if self._batches_seen_since_last_saving >= self.save_freq:
            self._batches_seen_since_last_saving = 0
            return True
        return False

    def on_train_end(self, logs=None):
        # With the PyTorch backend, only process 0 writes the backup, and the
        # other processes do not wait for it, so only process 0 deletes it.
        if (
            self.delete_checkpoint
            and saving_lib._is_writing_process()
            and file_utils.exists(self.backup_dir)
        ):
            file_utils.rmtree(self.backup_dir)
