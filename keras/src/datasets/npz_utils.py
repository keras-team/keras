"""Utilities shared by the built-in datasets."""

import io
import math
import zipfile

import numpy as np

# A dataset npz member is rejected as a decompression bomb when its declared
# size is above this floor and far larger than the bytes stored on disk. Genuine
# dataset members store real data and should not approach this expansion ratio.
_NPZ_MEMBER_BOMB_FLOOR_BYTES = 1 << 32  # 4 GiB
_NPZ_MEMBER_MAX_EXPANSION = 100

# Upper bound on the number of bytes an array in a dataset archive may
# describe. Every built-in dataset is far below it (the largest, CIFAR, is
# tens of megabytes), while it keeps a tiny, crafted `.npy` header -- e.g. one
# that claims `shape=(2**40,)` -- from asking numpy for terabytes and raising a
# `MemoryError` that would escape `load_npz` as a denial of service.
_MAX_NPY_BYTES = 1 << 31  # 2 GiB


def _validate_shape(shape):
    """Returns `shape` as a tuple of Python ints, or refuses the stream.

    Dimensions have to already *be* integers rather than something coercible to
    one: `int()` would silently truncate a float (`1.9` -> `1`) and raises
    `OverflowError` for `inf`, which would escape as something other than a
    dataset error.
    """
    if not isinstance(shape, tuple):
        raise ValueError(
            "Refusing to load a `.npy` member whose shape is not a tuple "
            f"({type(shape).__name__}) while loading a Keras dataset."
        )
    for dimension in shape:
        # `bool` is a subclass of `int`, but a `True`/`False` dimension is not
        # something numpy ever writes; strings and floats are not integers at
        # all.
        if isinstance(dimension, bool) or not isinstance(
            dimension, (int, np.integer)
        ):
            raise ValueError(
                "Refusing to load a `.npy` member whose shape contains a "
                f"non-integer dimension ({type(dimension).__name__}) while "
                "loading a Keras dataset."
            )
    shape = tuple(int(dimension) for dimension in shape)
    if any(dimension < 0 for dimension in shape):
        raise ValueError(
            f"Refusing to load a `.npy` member with a negative shape ({shape}) "
            "while loading a Keras dataset."
        )
    return shape


def _validate_dtype(dtype):
    """Returns `dtype` as a `numpy.dtype`, or refuses the stream."""
    try:
        return np.dtype(dtype)
    except (TypeError, ValueError) as e:
        # `ValueError` covers a well-typed but malformed spec (for example the
        # dict `{'names': ['a', 'a']}`).
        raise ValueError(
            "Refusing to load a `.npy` member with an invalid dtype "
            f"({dtype!r}) while loading a Keras dataset."
        ) from e


def _nbytes(shape, dtype):
    """Number of bytes `shape` x `dtype` describes."""
    return dtype.itemsize * math.prod(shape)


def _stream_remaining(fp):
    """Bytes left in `fp` from its current position, or `None` if unknown."""
    try:
        position = fp.tell()
        fp.seek(0, io.SEEK_END)
        end = fp.tell()
        fp.seek(position)
    except (OSError, ValueError, io.UnsupportedOperation):
        return None
    return end - position


def _read_npy_header(fp):
    """Reads and validates a `.npy` header, leaving `fp` at the payload.

    Returns `(shape, dtype)`. Parsing the header up front, before numpy is
    handed the stream, lets `load_npy_member` bound the array an untrusted file
    describes.
    """
    fp.seek(0)
    try:
        version = np.lib.format.read_magic(fp)
    except (ValueError, EOFError, OSError) as e:
        raise ValueError(
            "Refusing to load a `.npy` member with an unreadable header "
            "while loading a Keras dataset."
        ) from e
    if version[0] == 1:
        read_header = np.lib.format.read_array_header_1_0
    elif version[0] in (2, 3):
        # numpy exposes no public `read_array_header_3_0`. The 3.0 format only
        # differs from 2.0 by encoding the header string as UTF-8 instead of
        # latin1; the 4-byte header-length layout we skip past to reach the
        # payload is identical, so 2.0's reader handles both.
        read_header = np.lib.format.read_array_header_2_0
    else:
        raise ValueError(f"Unsupported `.npy` file version: {version}.")
    try:
        shape, _fortran_order, dtype = read_header(fp)
    except (ValueError, EOFError, OSError) as e:
        raise ValueError(
            "Refusing to load a `.npy` member with a malformed header "
            "while loading a Keras dataset."
        ) from e
    return _validate_shape(shape), _validate_dtype(dtype)


def _reject_npz_member_bomb(info):
    """Raise if an npz member is a decompression bomb."""
    if (
        info.file_size > _NPZ_MEMBER_BOMB_FLOOR_BYTES
        and info.file_size > _NPZ_MEMBER_MAX_EXPANSION * info.compress_size
    ):
        from keras.src.utils.summary_utils import readable_memory_size

        raise ValueError(
            f"Refusing to load npz member '{info.filename}': it declares "
            f"{readable_memory_size(info.file_size)} but only "
            f"{readable_memory_size(info.compress_size)} are stored on disk; "
            "refusing to load a potential decompression bomb."
        )


def load_npy_member(fp):
    """Read a single numeric `.npy` stream with pickling disabled entirely.

    The built-in datasets store plain numeric arrays, so object arrays -- whose
    `.npy` payload is a pickle stream -- are refused outright rather than being
    unpickled with any degree of trust.
    """
    shape, dtype = _read_npy_header(fp)
    declared = _nbytes(shape, dtype)
    if dtype.hasobject:
        raise ValueError(
            "Refusing to load an object array (pickled data) from a dataset "
            "archive. Built-in Keras datasets store plain numeric arrays, so "
            "this file may be corrupted, malicious, or an archive written by "
            "an older Keras release that stored pickled data. Re-download the "
            "dataset with the current version of Keras."
        )
    # Refuse anything a tiny file could not possibly describe *before* numpy
    # allocates for it: a few-byte header claiming `shape=(2**40,)` would
    # otherwise make `read_array` request terabytes and raise a `MemoryError`
    # that escapes `load_npz`.
    if declared > _MAX_NPY_BYTES:
        raise ValueError(
            f"Refusing to load a `.npy` member declaring {declared} bytes, "
            f"beyond the {_MAX_NPY_BYTES}-byte limit, while loading a Keras "
            "dataset."
        )
    # A numeric array's payload is exactly `declared` raw bytes, so a short
    # stream means the file is truncated.
    remaining = _stream_remaining(fp)
    if remaining is not None and declared > remaining:
        raise ValueError(
            "Refusing to load a truncated `.npy` member: its header "
            f"declares {declared} bytes but only {remaining} remain in "
            "the stream while loading a Keras dataset."
        )
    fp.seek(0)
    return np.lib.format.read_array(fp, allow_pickle=False)


def load_npz(path):
    """Safely load an `.npz` archive into a `dict` of arrays.

    This is a hardened drop-in replacement for `np.load(path)` for the
    built-in datasets: members are read with `allow_pickle=False`, so loading
    a maliciously crafted file cannot execute arbitrary code, and members are
    bounded against decompression bombs and oversized or truncated payloads.

    Args:
        path: Path to the `.npz` file.

    Returns:
        A `dict` mapping each member name to its array.
    """
    arrays = {}
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            member = info.filename
            if not member.endswith(".npy"):
                continue
            _reject_npz_member_bomb(info)
            with archive.open(member) as raw:
                buffer = io.BytesIO(raw.read())
            arrays[member[: -len(".npy")]] = load_npy_member(buffer)
    return arrays


def flat_sequences(tokens, lengths):
    """Splits a flat token array into a list of sequences.

    The IMDB and Reuters archives store their ragged sequences as a flat
    integer array plus one length per sequence, in order (see
    `keras.datasets.imdb.load_data`).

    Args:
        tokens: Flat 1-D array of token indices.
        lengths: 1-D array with the length of every sequence, in order.

    Returns:
        A list of Python lists of token indices.
    """
    sequences = []
    start = 0
    for length in np.asarray(lengths).tolist():
        sequences.append(tokens[start : start + length].tolist())
        start += length
    return sequences
