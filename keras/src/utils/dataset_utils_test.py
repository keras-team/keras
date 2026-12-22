import collections
import itertools

import numpy as np
import torch
from absl.testing import parameterized
from torch.utils.data import Dataset as TorchDataset

from keras.src.backend import config
from keras.src.testing import test_case
from keras.src.testing.test_utils import named_product
from keras.src.utils.dataset_utils import get_training_or_validation_split
from keras.src.utils.dataset_utils import split_dataset
from keras.src.utils.module_utils import tensorflow as tf


class MyTorchDataset(TorchDataset):
    def __init__(self, x, y=None):
        # Convert NumPy → Torch tensors if needed
        def to_tensor(v):
            if isinstance(v, torch.Tensor):
                return v
            if hasattr(v, "shape"):
                return torch.as_tensor(v, dtype=torch.float32)
            return v

        # Convert structured input recursively
        def map_structure(obj):
            if isinstance(obj, (dict, collections.OrderedDict)):
                return {k: map_structure(v) for k, v in obj.items()}
            if isinstance(obj, (tuple, list)):
                typ = type(obj)
                return typ(map_structure(v) for v in obj)
            return to_tensor(obj)

        self.x = map_structure(x)
        self.y = None if y is None else map_structure(y)

        # Infer dataset length from the first tensor in x
        def first_tensor(obj):
            if isinstance(obj, (dict, collections.OrderedDict)):
                return first_tensor(next(iter(obj.values())))
            if isinstance(obj, (tuple, list)):
                return first_tensor(obj[0])
            return obj

        self.length = len(first_tensor(self.x))

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        def index_structure(obj):
            if isinstance(obj, (dict, collections.OrderedDict)):
                return obj.__class__(
                    (k, index_structure(v)) for k, v in obj.items()
                )
            if isinstance(obj, (tuple, list)):
                typ = type(obj)
                return typ(index_structure(v) for v in obj)
            return obj[idx]

        if self.y is None:
            return index_structure(self.x)
        return index_structure(self.x), index_structure(self.y)


class DatasetUtilsTest(test_case.TestCase):
    @parameterized.named_parameters(
        named_product(
            dataset_type=["list", "tuple", "tensorflow", "torch"],
            features_shape=[(2,), (100, 2), (10, 10, 2)],
            preferred_backend=[None, "tensorflow", "torch"],
        )
    )
    def test_split_dataset(
        self, dataset_type, features_shape, preferred_backend
    ):
        n_sample, left_size, right_size = 100, 0.2, 0.8
        features = np.random.sample((n_sample,) + features_shape)
        labels = np.random.sample((n_sample, 1))
        cardinality_function = (
            tf.data.Dataset.cardinality
            if (config.backend() != "torch" and preferred_backend != "torch")
            else len
        )

        if dataset_type == "list":
            dataset = [features, labels]
        elif dataset_type == "tuple":
            dataset = (features, labels)
        elif dataset_type == "tensorflow":
            dataset = tf.data.Dataset.from_tensor_slices((features, labels))
        elif dataset_type == "torch":
            dataset = MyTorchDataset(features, labels)
            cardinality_function = len
        else:
            raise ValueError(f"Unknown dataset_type: {dataset_type}")

        dataset_left, dataset_right = split_dataset(
            dataset,
            left_size=left_size,
            right_size=right_size,
            preferred_backend=preferred_backend,
        )
        self.assertEqual(
            int(cardinality_function(dataset_left)), int(n_sample * left_size)
        )
        self.assertEqual(
            int(cardinality_function(dataset_right)), int(n_sample * right_size)
        )
        for sample in itertools.chain(dataset_left, dataset_right):
            self.assertEqual(sample[0].shape, features_shape)
            self.assertEqual(sample[1].shape, (1,))

    @parameterized.named_parameters(
        named_product(structure_type=["tuple", "dict", "OrderedDict"])
    )
    def test_split_dataset_nested_structures(self, structure_type):
        n_sample, left_size, right_size = 100, 0.2, 0.8
        features1 = np.random.sample((n_sample, 2))
        features2 = np.random.sample((n_sample, 10, 2))
        labels = np.random.sample((n_sample, 1))

        if config.backend() != "torch":
            create_dataset_function = tf.data.Dataset.from_tensor_slices
            cardinality_function = tf.data.Dataset.cardinality
        else:
            create_dataset_function = MyTorchDataset
            cardinality_function = len

        if structure_type == "tuple":
            dataset = create_dataset_function(((features1, features2), labels))
        if structure_type == "dict":
            dataset = create_dataset_function(
                {"y": features2, "x": features1, "labels": labels}
            )
        if structure_type == "OrderedDict":
            dataset = create_dataset_function(
                collections.OrderedDict(
                    [("y", features2), ("x", features1), ("labels", labels)]
                )
            )

        dataset_left, dataset_right = split_dataset(
            dataset, left_size=left_size, right_size=right_size
        )
        self.assertEqual(
            int(cardinality_function(dataset_left)), int(n_sample * left_size)
        )
        self.assertEqual(
            int(cardinality_function(dataset_right)), int(n_sample * right_size)
        )
        for sample in itertools.chain(dataset_left, dataset_right):
            if structure_type in ("dict", "OrderedDict"):
                x, y, labels = sample["x"], sample["y"], sample["labels"]
            elif structure_type == "tuple":
                (x, y), labels = sample
            self.assertEqual(x.shape, (2,))
            self.assertEqual(y.shape, (10, 2))
            self.assertEqual(labels.shape, (1,))

    def test_split_dataset_torch_keeps_order_without_shuffle(self):
        features = np.arange(10)
        labels = np.arange(10) * 10
        dataset_left, dataset_right = split_dataset(
            (features, labels), left_size=0.8, preferred_backend="torch"
        )
        self.assertEqual([int(x) for x, _ in dataset_left], list(range(8)))
        self.assertEqual([int(y) for _, y in dataset_right], [80, 90])

    def test_split_dataset_torch_sizes_smaller_than_dataset(self):
        dataset_left, dataset_right = split_dataset(
            np.arange(10), left_size=3, right_size=2, preferred_backend="torch"
        )
        self.assertEqual([int(x[0]) for x in dataset_left], [0, 1, 2])
        self.assertEqual([int(x[0]) for x in dataset_right], [8, 9])

        dataset_left, dataset_right = split_dataset(
            np.arange(10),
            left_size=3,
            right_size=2,
            shuffle=True,
            seed=1,
            preferred_backend="torch",
        )
        left = [int(x[0]) for x in dataset_left]
        right = [int(x[0]) for x in dataset_right]
        self.assertLen(left, 3)
        self.assertLen(right, 2)
        self.assertEmpty(set(left) & set(right))

    def test_split_dataset_torch_shuffle_with_seed_is_reproducible(self):
        def split():
            left, right = split_dataset(
                np.arange(10),
                left_size=0.8,
                shuffle=True,
                seed=1,
                preferred_backend="torch",
            )
            return [int(x[0]) for x in left], [int(x[0]) for x in right]

        left, right = split()
        self.assertEqual((left, right), split())
        self.assertNotEqual(left + right, list(range(10)))
        self.assertEqual(sorted(left + right), list(range(10)))

    def test_get_training_or_validation_split_small_validation_split(self):
        # When int(validation_split * len(samples)) rounds down to 0, the
        # training subset must keep all samples (not the empty `[:-0]` slice)
        # and the validation subset must be empty (not the full `[-0:]` slice).
        samples = list(range(10))
        train, _ = get_training_or_validation_split(
            samples, None, validation_split=0.05, subset="training"
        )
        val, _ = get_training_or_validation_split(
            samples, None, validation_split=0.05, subset="validation"
        )
        self.assertEqual(train, samples)
        self.assertEqual(val, [])

    def test_get_training_or_validation_split_regular(self):
        samples = list(range(10))
        labels = list(range(10))
        train_s, train_l = get_training_or_validation_split(
            samples, labels, validation_split=0.2, subset="training"
        )
        val_s, val_l = get_training_or_validation_split(
            samples, labels, validation_split=0.2, subset="validation"
        )
        self.assertEqual(train_s, list(range(8)))
        self.assertEqual(train_l, list(range(8)))
        self.assertEqual(val_s, [8, 9])
        self.assertEqual(val_l, [8, 9])
