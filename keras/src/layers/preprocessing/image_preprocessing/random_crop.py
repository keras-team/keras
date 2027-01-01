from keras.src import backend
from keras.src.api_export import keras_export
from keras.src.backend.common import standardize_data_format
from keras.src.layers.preprocessing.image_preprocessing.base_image_preprocessing_layer import (  # noqa: E501
    BaseImagePreprocessingLayer,
)
from keras.src.layers.preprocessing.image_preprocessing.base_image_preprocessing_layer import (  # noqa: E501
    base_image_preprocessing_transform_example,
)
from keras.src.layers.preprocessing.image_preprocessing.bounding_boxes.converters import (  # noqa: E501
    convert_format,
)
from keras.src.layers.preprocessing.image_preprocessing.bounding_boxes.validation import (  # noqa: E501
    densify_bounding_boxes,
)
from keras.src.random.seed_generator import SeedGenerator


@keras_export("keras.layers.RandomCrop")
class RandomCrop(BaseImagePreprocessingLayer):
    """A preprocessing layer which randomly crops images during training.

    During training, this layer will randomly choose a location to crop images
    down to a target size. The layer will crop all the images in the same batch
    to the same cropping location.

    At inference time, and during training if an input image is smaller than the
    target size, the input will be resized and cropped so as to return the
    largest possible window in the image that matches the target aspect ratio.
    If you need to apply random cropping at inference time, set `training` to
    True when calling the layer.

    Input pixel values can be of any range (e.g. `[0., 1.)` or `[0, 255]`) and
    of integer or floating point dtype. By default, the layer will output
    floats.

    **Note:** This layer is safe to use inside a `tf.data` or `grain` pipeline
    (independently of which backend you're using).

    Input shape:
        3D (unbatched) or 4D (batched) tensor with shape:
        `(..., height, width, channels)`, in `"channels_last"` format.

    Output shape:
        3D (unbatched) or 4D (batched) tensor with shape:
        `(..., target_height, target_width, channels)`.

    Args:
        height: Integer, the height of the output shape.
        width: Integer, the width of the output shape.
        seed: Integer. Used to create a random seed.
        **kwargs: Base layer keyword arguments, such as
            `name` and `dtype`.

    Example:

    {{base_image_preprocessing_transform_example}}
    """

    def __init__(
        self, height, width, seed=None, data_format=None, name=None, **kwargs
    ):
        super().__init__(name=name, **kwargs)
        self.height = height
        self.width = width
        self.seed = (
            seed if seed is not None else backend.random.make_default_seed()
        )
        self.generator = SeedGenerator(seed)
        self.data_format = standardize_data_format(data_format)

        if self.data_format == "channels_first":
            self.height_axis = -2
            self.width_axis = -1
        elif self.data_format == "channels_last":
            self.height_axis = -3
            self.width_axis = -2

        self.supports_masking = False
        self.supports_jit = False
        self._convert_input_args = False
        self._allow_non_tensor_positional_args = True

    def get_random_transformation(self, data, training=True, seed=None):
        if seed is None:
            seed = self._get_seed_generator(self.backend._backend)

        if isinstance(data, dict):
            input_shape = self.backend.ops.shape(data["images"])
        else:
            input_shape = self.backend.ops.shape(data)

        input_height, input_width = (
            input_shape[self.height_axis],
            input_shape[self.width_axis],
        )
        if input_height is None or input_width is None:
            raise ValueError(
                "RandomCrop requires the input to have a fully defined "
                f"height and width. Received: images.shape={input_shape}"
            )

        if training and input_height > self.height and input_width > self.width:
            h_start = self.backend.ops.cast(
                self.backend.random.uniform(
                    (),
                    0,
                    maxval=float(input_height - self.height + 1),
                    seed=seed,
                ),
                "int32",
            )
            w_start = self.backend.ops.cast(
                self.backend.random.uniform(
                    (),
                    0,
                    maxval=float(input_width - self.width + 1),
                    seed=seed,
                ),
                "int32",
            )
            # A low precision `floatx` can round the draw up to `maxval`.
            h_start = self.backend.ops.numpy.minimum(
                h_start, input_height - self.height
            )
            w_start = self.backend.ops.numpy.minimum(
                w_start, input_width - self.width
            )
        else:
            crop_height = int(float(input_width * self.height) / self.width)
            crop_height = max(min(input_height, crop_height), 1)
            crop_width = int(float(input_height * self.width) / self.height)
            crop_width = max(min(input_width, crop_width), 1)
            h_start = int(float(input_height - crop_height) / 2)
            w_start = int(float(input_width - crop_width) / 2)

        return h_start, w_start

    def transform_images(self, images, transformation, training=True):
        if training:
            images = self.backend.ops.cast(images, self.compute_dtype)
            images = self._random_crop(
                images, transformation, interpolation="bilinear"
            )
            # The resize fallback in `_random_crop` may upcast on some backends
            # (e.g. TF upcasts float16 to float32); restore the compute dtype.
            images = self.backend.ops.cast(images, self.compute_dtype)
        return images

    def _random_crop(self, images, transformation, interpolation="bilinear"):
        crop_box_hstart, crop_box_wstart = transformation
        crop_height = self.height
        crop_width = self.width
        input_height = images.shape[self.height_axis]
        input_width = images.shape[self.width_axis]

        is_tensor = self.backend.ops.is_tensor
        if (
            (is_tensor(crop_box_hstart) or is_tensor(crop_box_wstart))
            and isinstance(input_height, int)
            and isinstance(input_width, int)
            and input_height >= crop_height
            and input_width >= crop_width
        ):
            # Not every backend takes tensors as slice bounds. `ops.slice` needs
            # all the start indices in the same dtype.
            start_indices = [0] * len(images.shape)
            start_indices[self.height_axis] = crop_box_hstart
            start_indices[self.width_axis] = crop_box_wstart
            start_indices = [
                self.backend.ops.cast(index, "int32") for index in start_indices
            ]
            shape = list(self.backend.ops.shape(images))
            shape[self.height_axis] = crop_height
            shape[self.width_axis] = crop_width
            images = self.backend.ops.slice(images, start_indices, shape)
        elif self.data_format == "channels_last":
            if len(images.shape) == 4:
                images = images[
                    :,
                    crop_box_hstart : crop_box_hstart + crop_height,
                    crop_box_wstart : crop_box_wstart + crop_width,
                    :,
                ]
            else:
                images = images[
                    crop_box_hstart : crop_box_hstart + crop_height,
                    crop_box_wstart : crop_box_wstart + crop_width,
                    :,
                ]
        else:
            if len(images.shape) == 4:
                images = images[
                    :,
                    :,
                    crop_box_hstart : crop_box_hstart + crop_height,
                    crop_box_wstart : crop_box_wstart + crop_width,
                ]
            else:
                images = images[
                    :,
                    crop_box_hstart : crop_box_hstart + crop_height,
                    crop_box_wstart : crop_box_wstart + crop_width,
                ]

        shape = self.backend.ops.shape(images)
        new_height = shape[self.height_axis]
        new_width = shape[self.width_axis]
        if (
            not isinstance(new_height, int)
            or not isinstance(new_width, int)
            or new_height != self.height
            or new_width != self.width
        ):
            # Resize images if size mismatch or
            # if size mismatch cannot be determined
            # (in the case of a TF dynamic shape).
            images = self.backend.ops.image.resize(
                images,
                size=(self.height, self.width),
                interpolation=interpolation,
                data_format=self.data_format,
            )
        return images

    def transform_labels(self, labels, transformation, training=True):
        return labels

    def transform_bounding_boxes(
        self,
        bounding_boxes,
        transformation,
        training=True,
    ):
        """
        bounding_boxes = {
            "boxes": (batch, num_boxes, 4),  # left-top-right-bottom (xyxy)
            "labels": (batch, num_boxes, num_classes),
        }
        or
        bounding_boxes = {
            "boxes": (num_boxes, 4),
            "labels": (num_boxes, num_classes),
        }
        """

        if training:
            h_start, w_start = transformation
            if not self.backend.ops.is_tensor(bounding_boxes["boxes"]):
                bounding_boxes = densify_bounding_boxes(
                    bounding_boxes, backend=self.backend
                )
            boxes = bounding_boxes["boxes"]
            # Convert to a standard xyxy as operations are done xyxy by default.
            boxes = convert_format(
                boxes=boxes,
                source=self.bounding_box_format,
                target="xyxy",
                height=self.height,
                width=self.width,
            )
            h_start = self.backend.ops.cast(h_start, boxes.dtype)
            w_start = self.backend.ops.cast(w_start, boxes.dtype)
            # Shift by the crop offsets and clip to the crop size so boxes
            # stay within the cropped image. `boxes[..., i]` handles both
            # batched (B, N, 4) and unbatched (N, 4) boxes.
            x1 = self.backend.ops.numpy.clip(
                boxes[..., 0] - w_start, 0, self.width
            )
            y1 = self.backend.ops.numpy.clip(
                boxes[..., 1] - h_start, 0, self.height
            )
            x2 = self.backend.ops.numpy.clip(
                boxes[..., 2] - w_start, 0, self.width
            )
            y2 = self.backend.ops.numpy.clip(
                boxes[..., 3] - h_start, 0, self.height
            )
            boxes = self.backend.ops.numpy.stack([x1, y1, x2, y2], axis=-1)

            # Convert to user defined bounding box format
            boxes = convert_format(
                boxes=boxes,
                source="xyxy",
                target=self.bounding_box_format,
                height=self.height,
                width=self.width,
            )

            return {
                "boxes": boxes,
                "labels": bounding_boxes["labels"],
            }
        return bounding_boxes

    def transform_segmentation_masks(
        self, segmentation_masks, transformation, training=True
    ):
        # Use nearest-neighbor interpolation on the resize fallback so masks
        # keep their discrete class indices and their original (typically
        # integer) dtype; no `compute_dtype` cast is applied.
        masks = self.backend.ops.convert_to_tensor(segmentation_masks)
        if training:
            masks = self._random_crop(
                masks, transformation, interpolation="nearest"
            )
        return masks

    def compute_output_shape(self, input_shape, *args, **kwargs):
        input_shape = list(input_shape)
        input_shape[self.height_axis] = self.height
        input_shape[self.width_axis] = self.width
        return tuple(input_shape)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "height": self.height,
                "width": self.width,
                "seed": self.seed,
                "data_format": self.data_format,
            }
        )
        return config


if RandomCrop.__doc__ is not None:
    RandomCrop.__doc__ = RandomCrop.__doc__.replace(
        "{{base_image_preprocessing_transform_example}}",
        base_image_preprocessing_transform_example.replace(
            "{LayerName}", "RandomCrop"
        ),
    )
