"""CIFAR10 small images classification dataset."""

import numpy as np

from keras.src.api_export import keras_export
from keras.src.backend import config
from keras.src.datasets import npz_utils
from keras.src.utils.file_utils import get_file


@keras_export("keras.datasets.cifar10.load_data")
def load_data():
    """Loads the CIFAR10 dataset.

    This is a dataset of 50,000 32x32 color training images and 10,000 test
    images, labeled over 10 categories. See more info at the
    [CIFAR homepage](https://www.cs.toronto.edu/~kriz/cifar.html).

    The classes are:

    | Label | Description |
    |:-----:|-------------|
    |   0   | airplane    |
    |   1   | automobile  |
    |   2   | bird        |
    |   3   | cat         |
    |   4   | deer        |
    |   5   | dog         |
    |   6   | frog        |
    |   7   | horse       |
    |   8   | ship        |
    |   9   | truck       |

    Returns:
        Tuple of NumPy arrays: `(x_train, y_train), (x_test, y_test)`.

    **`x_train`**: `uint8` NumPy array of grayscale image data with shapes
      `(50000, 32, 32, 3)`, containing the training data. Pixel values range
      from 0 to 255.

    **`y_train`**: `uint8` NumPy array of labels (integers in range 0-9)
      with shape `(50000, 1)` for the training data.

    **`x_test`**: `uint8` NumPy array of grayscale image data with shapes
      `(10000, 32, 32, 3)`, containing the test data. Pixel values range
      from 0 to 255.

    **`y_test`**: `uint8` NumPy array of labels (integers in range 0-9)
      with shape `(10000, 1)` for the test data.

    Example:

    ```python
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    assert x_train.shape == (50000, 32, 32, 3)
    assert x_test.shape == (10000, 32, 32, 3)
    assert y_train.shape == (50000, 1)
    assert y_test.shape == (10000, 1)
    ```

    **Note**: The CIFAR-10 dataset is known to have a small percentage of
    mislabeled samples, which is inherent to the original dataset. This label
    noise may impact training and evaluation. For more details, refer to
    discussions in the research literature on CIFAR-10 label quality.
    """
    origin = (
        "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
        "cifar-10.npz"
    )
    path = get_file(
        fname="cifar-10.npz",
        origin=origin,
        file_hash=(  # noqa: E501
            "fe09bc6ad76dc493600902feeae10a3496e475d20861f165b402ff1e069e4ecc"
        ),
    )

    # The dataset is stored as plain numeric arrays (loaded with
    # `allow_pickle=False`), keeping the original (N, 3, 32, 32) layout of
    # the CIFAR-10 batches.
    f = npz_utils.load_npz(path)
    x_train = f["x_train"]
    y_train = f["y_train"]
    x_test = f["x_test"]
    y_test = f["y_test"]

    y_train = np.reshape(y_train, (len(y_train), 1))
    y_test = np.reshape(y_test, (len(y_test), 1))

    if config.image_data_format() == "channels_last":
        x_train = x_train.transpose(0, 2, 3, 1)
        x_test = x_test.transpose(0, 2, 3, 1)

    x_test = x_test.astype(x_train.dtype)
    y_test = y_test.astype(y_train.dtype)

    return (x_train, y_train), (x_test, y_test)
