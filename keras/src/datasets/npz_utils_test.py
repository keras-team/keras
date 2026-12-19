import io
import os
import zipfile
from unittest import mock

import numpy as np

from keras.src import testing
from keras.src.datasets import npz_utils


class LoadNpzTest(testing.TestCase):
    def test_loads_numeric_arrays(self):
        path = os.path.join(self.get_temp_dir(), "numeric.npz")
        np.savez(path, a=np.arange(10), b=np.ones((3, 4), dtype="float32"))

        loaded = npz_utils.load_npz(path)

        self.assertAllEqual(loaded["a"], np.arange(10))
        self.assertEqual(loaded["b"].shape, (3, 4))
        self.assertEqual(loaded["b"].dtype, np.float32)

    def test_rejects_legacy_object_array_member(self):
        # The IMDB/Reuters archives written by older Keras releases store
        # ragged sequences as `dtype=object` arrays, i.e. pickle streams.
        # They are refused outright instead of being unpickled with any
        # degree of trust.
        xs = np.array([[1, 14, 22], [1, 194], [1, 14, 47, 8]], dtype=object)
        path = os.path.join(self.get_temp_dir(), "legacy.npz")
        np.savez(path, x=xs, y=np.array([1, 0, 1]))

        with self.assertRaisesRegex(ValueError, "object array"):
            npz_utils.load_npz(path)

    def test_rejects_object_payload_without_executing_it(self):
        # A crafted member whose unpickling would run code must be refused,
        # without executing the payload.
        marker = os.path.join(self.get_temp_dir(), "marker")

        class Exploit:
            def __reduce__(self):
                return (os.system, (f"touch {marker}",))

        payload = np.empty(1, dtype=object)
        payload[0] = Exploit()
        path = os.path.join(self.get_temp_dir(), "evil.npz")
        np.savez(path, x=payload)

        with self.assertRaisesRegex(ValueError, "Refusing"):
            npz_utils.load_npz(path)
        self.assertFalse(os.path.exists(marker))

    def test_rejects_decompression_bomb_member(self):
        path = os.path.join(self.get_temp_dir(), "bomb.npz")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("x.npy", b"\0" * 200_000)

        with (
            mock.patch.object(npz_utils, "_NPZ_MEMBER_BOMB_FLOOR_BYTES", 64),
            mock.patch.object(npz_utils, "_NPZ_MEMBER_MAX_EXPANSION", 10),
        ):
            with self.assertRaisesRegex(ValueError, "decompression bomb"):
                npz_utils.load_npz(path)

    def test_rejects_huge_numeric_shape_without_allocating(self):
        # A tiny member whose header claims `shape=(2**40,)` of `int8` would
        # otherwise make numpy request 1 TiB and raise a `MemoryError` that
        # escapes `load_npz`. The header is validated before anything is
        # allocated.
        header = (
            b"{'descr': '|i1', 'fortran_order': False, "
            b"'shape': (1099511627776,), }"
        )
        path = _raw_npy_member(
            os.path.join(self.get_temp_dir(), "huge_numeric.npz"), header
        )

        with self.assertRaisesRegex(ValueError, "Refusing"):
            npz_utils.load_npz(path)

    def test_rejects_truncated_numeric_member_as_format_error(self):
        # A truncated numeric member must fail as a format error, not as
        # anything pickle-related.
        header = b"{'descr': '|i8', 'fortran_order': False, 'shape': (4,), }"
        path = _raw_npy_member(
            os.path.join(self.get_temp_dir(), "truncated.npz"),
            header,
            b"\x00" * 8,
        )

        with self.assertRaisesRegex(ValueError, "truncated"):
            npz_utils.load_npz(path)

    def test_rejects_malformed_header_shape(self):
        for name, shape in (("negative", "(-1,)"), ("float", "(1.5,)")):
            header = (
                b"{'descr': '|i8', 'fortran_order': False, "
                b"'shape': " + shape.encode() + b", }"
            )
            path = _raw_npy_member(
                os.path.join(self.get_temp_dir(), f"bad_header_{name}.npz"),
                header,
            )

            with self.assertRaisesRegex(ValueError, "Refusing"):
                npz_utils.load_npz(path)

    def test_loads_version_2_and_3_npy_members(self):
        # The header reader accepts the 1.0, 2.0 and 3.0 formats; 2.0's reader
        # also covers 3.0, which only differs by header encoding.
        for version in ((2, 0), (3, 0)):
            array = np.arange(4, dtype="int64")
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, array, version=version)
            path = os.path.join(
                self.get_temp_dir(), f"version_{version[0]}.npz"
            )
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("x.npy", buffer.getvalue())

            loaded = npz_utils.load_npz(path)

            self.assertAllEqual(loaded["x"], array)

    def test_rejects_unsupported_npy_version(self):
        header = b"{'descr': '|i8', 'fortran_order': False, 'shape': (1,), }"
        header += b" " * ((64 - (len(header) + 10) % 64) % 64)
        member = b"\x93NUMPY\x04\x00" + len(header).to_bytes(2, "little")
        member += header
        path = os.path.join(self.get_temp_dir(), "bad_version.npz")
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("x.npy", member)

        with self.assertRaisesRegex(ValueError, "Unsupported"):
            npz_utils.load_npz(path)

    def test_rejects_member_without_the_npy_magic(self):
        path = os.path.join(self.get_temp_dir(), "bad_magic.npz")
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("x.npy", b"NOT-A-NPY-FILE")

        with self.assertRaisesRegex(ValueError, "unreadable header"):
            npz_utils.load_npz(path)

    def test_skips_members_that_are_not_npy(self):
        path = os.path.join(self.get_temp_dir(), "extra_member.npz")
        np.savez(path, a=np.arange(3))
        with zipfile.ZipFile(path, "a") as archive:
            archive.writestr("readme.txt", b"not an array")

        loaded = npz_utils.load_npz(path)

        self.assertEqual(set(loaded), {"a"})

    def test_stream_remaining_returns_none_when_unseekable(self):
        # A stream without `tell`/`seek` cannot be bounded: the size check is
        # skipped rather than raising.
        class Unseekable:
            def tell(self):
                raise OSError("cannot tell")

        self.assertIsNone(npz_utils._stream_remaining(Unseekable()))


def _raw_npy_member(path, header, payload=b""):
    """Writes a `.npz` whose `.npy` member has a raw header and payload.

    Used to craft members whose *header* describes a huge or truncated
    numeric array.
    """
    header += b" " * ((64 - (len(header) + 10) % 64) % 64)
    npy = b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header
    npy += payload
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("x.npy", npy)
    return path


class FlatSequencesTest(testing.TestCase):
    def test_rebuilds_ragged_sequences(self):
        # The layout the converted IMDB/Reuters archives use: one flat token
        # array plus one length per sequence, in order.
        tokens = np.array([1, 14, 22, 1, 194, 1, 14, 47, 8], dtype="int32")
        lengths = np.array([3, 2, 4], dtype="int64")

        sequences = npz_utils.flat_sequences(tokens, lengths)

        self.assertEqual(sequences, [[1, 14, 22], [1, 194], [1, 14, 47, 8]])

    def test_handles_empty_and_single_sequences(self):
        tokens = np.array([7, 8], dtype="int32")
        lengths = np.array([0, 1, 1], dtype="int64")

        sequences = npz_utils.flat_sequences(tokens, lengths)

        self.assertEqual(sequences, [[], [7], [8]])

    def test_round_trips_through_flat_tokens(self):
        rng = np.random.RandomState(42)
        sequences = [
            rng.randint(1, 1000, size=n).tolist() for n in (1, 0, 7, 3, 2)
        ]
        flat = np.concatenate(
            [np.asarray(seq, dtype="int32") for seq in sequences]
        )
        lengths = np.array([len(seq) for seq in sequences], dtype="int64")

        rebuilt = npz_utils.flat_sequences(flat, lengths)

        self.assertEqual(rebuilt, sequences)
