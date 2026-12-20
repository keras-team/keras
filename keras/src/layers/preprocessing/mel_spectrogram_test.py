import numpy as np
import pytest
from absl.testing import parameterized

from keras.src import layers
from keras.src import testing
from keras.src.utils.module_utils import tensorflow as tf


class MelSpectrogramTest(testing.TestCase):
    def test_invalid_fft_length_raises(self):
        with self.assertRaisesRegex(
            ValueError, "`fft_length` must be greater than or equal to"
        ):
            layers.MelSpectrogram(
                fft_length=256,
                sequence_stride=256,
                sequence_length=512,
                num_mel_bins=80,
            )

    @pytest.mark.requires_trainable_backend
    def test_mel_spectrogram_basics(self):
        self.run_layer_test(
            layers.MelSpectrogram,
            init_kwargs={
                "num_mel_bins": 80,
                "sampling_rate": 8000,
                "sequence_stride": 128,
                "fft_length": 2048,
            },
            input_shape=(2, 16000),
            expected_output_shape=(2, 80, 126),
            expected_num_trainable_weights=0,
            expected_num_non_trainable_weights=0,
            expected_num_seed_generators=0,
            expected_num_losses=0,
            supports_masking=False,
        )
        self.run_layer_test(
            layers.MelSpectrogram,
            init_kwargs={
                "num_mel_bins": 80,
                "sampling_rate": 8000,
                "sequence_stride": 128,
                "fft_length": 2048,
            },
            input_shape=(16000,),
            expected_output_shape=(80, 126),
            expected_num_trainable_weights=0,
            expected_num_non_trainable_weights=0,
            expected_num_seed_generators=0,
            expected_num_losses=0,
            supports_masking=False,
        )

    @parameterized.parameters(
        [
            ((2, 16000), 80, 128, 2048, 8000, False),
            ((16000,), 80, 128, 2048, 8000, False),
            ((2, 16001), 80, 128, 2048, 16000, False),
            ((16001,), 80, 128, 2048, 8000, False),
            ((2, 8000), 128, 64, 512, 32000, False),
            ((8000,), 128, 64, 512, 32000, False),
            ((2, 8000), 128, 64, 512, 32000, True),
            ((8000,), 128, 64, 512, 32000, True),
        ]
    )
    def test_output_shape(
        self,
        input_shape,
        num_mel_bins,
        sequence_stride,
        fft_length,
        sampling_rate,
        all_zero,
    ):
        if all_zero:
            audios = np.zeros(input_shape)
        else:
            audios = np.random.random(input_shape)
        out = layers.MelSpectrogram(
            num_mel_bins=num_mel_bins,
            sequence_stride=sequence_stride,
            fft_length=fft_length,
            sampling_rate=sampling_rate,
        )(audios)
        if len(input_shape) == 1:
            ref_shape = (
                num_mel_bins,
                (input_shape[0] + sequence_stride + 1) // sequence_stride,
            )
        else:
            ref_shape = (
                input_shape[0],
                num_mel_bins,
                (input_shape[1] + sequence_stride + 1) // sequence_stride,
            )
        self.assertEqual(tuple(out.shape), ref_shape)

    def test_tf_data_compatibility(self):
        input_shape = (2, 16000)
        output_shape = (2, 80, 126)
        layer = layers.MelSpectrogram(
            num_mel_bins=80,
            sampling_rate=8000,
            sequence_stride=128,
            fft_length=2048,
        )
        input_data = np.random.random(input_shape)
        ds = tf.data.Dataset.from_tensor_slices(input_data).batch(2).map(layer)
        for output in ds.take(1):
            output = output.numpy()
        self.assertEqual(tuple(output.shape), output_shape)

    def test_top_db_applied_per_sample_not_per_batch(self):
        """top_db floor must be computed per sample, not across the batch.

        Regression for: https://github.com/keras-team/keras/issues/24685
        The old code called max(log_spec) over the whole batch, so a louder
        sample in the batch raised the floor for a quieter sample.
        layer(batch)[i] must equal layer(batch[i:i+1])[0] for each i.
        """
        rng = np.random.default_rng(42)
        loud = (rng.standard_normal(4096) * 100.0).astype("float32")
        quiet = (rng.standard_normal(4096) * 0.01).astype("float32")

        layer = layers.MelSpectrogram(
            num_mel_bins=32,
            sampling_rate=16000,
            sequence_stride=256,
            fft_length=512,
        )
        # Process as a batch
        batch = np.stack([loud, quiet], axis=0)
        batch_out = layer(batch).numpy()

        # Process each sample individually
        loud_out = layer(loud[np.newaxis]).numpy()[0]
        quiet_out = layer(quiet[np.newaxis]).numpy()[0]

        # Each sample's output from the batch must match its standalone output
        np.testing.assert_allclose(batch_out[0], loud_out, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(batch_out[1], quiet_out, rtol=1e-5, atol=1e-5)
