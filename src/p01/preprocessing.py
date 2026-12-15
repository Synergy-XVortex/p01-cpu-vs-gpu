"""Input validation, image loading and preprocessing (same transform as the notebook)."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from p01.errors import InvalidInputError

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
IMAGE_SIZE = 32

_MEAN_TENSOR = torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1)
_STD_TENSOR = torch.tensor(CIFAR10_STD).view(1, 3, 1, 1)


def validate_raw_batch(raw_images: np.ndarray) -> None:
    """Rejects anything that is not a non-empty uint8 batch of shape (N, 32, 32, 3)."""
    if not isinstance(raw_images, np.ndarray):
        raise InvalidInputError(f"Expected a numpy array, got {type(raw_images).__name__}.")
    if raw_images.dtype != np.uint8:
        raise InvalidInputError(f"Expected dtype uint8, got {raw_images.dtype}.")
    expected_tail = (IMAGE_SIZE, IMAGE_SIZE, 3)
    if raw_images.ndim != 4 or raw_images.shape[1:] != expected_tail or raw_images.shape[0] == 0:
        raise InvalidInputError(
            f"Expected shape (N, {IMAGE_SIZE}, {IMAGE_SIZE}, 3) with N >= 1, got {raw_images.shape}."
        )


def preprocess_batch(raw_images: np.ndarray) -> torch.Tensor:
    """Converts raw uint8 NHWC images into a normalized float32 NCHW tensor on the CPU."""
    batch = torch.from_numpy(raw_images).permute(0, 3, 1, 2).float().div_(255.0)
    return (batch - _MEAN_TENSOR) / _STD_TENSOR


def load_image(path: Path, resize: bool = False) -> np.ndarray:
    """Reads an image file as a uint8 HWC RGB array of size 32x32.

    Images of another size are rejected unless `resize` is set: silently resizing
    would change what the model sees without the caller knowing.
    """
    if not path.is_file():
        raise InvalidInputError(f"Image file not found: {path}")
    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
            if image.size != (IMAGE_SIZE, IMAGE_SIZE):
                if not resize:
                    raise InvalidInputError(
                        f"{path} is {image.size[0]}x{image.size[1]}; the model expects "
                        f"{IMAGE_SIZE}x{IMAGE_SIZE} (use --resize to resize it)."
                    )
                image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
            return np.asarray(image, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as error:
        raise InvalidInputError(f"Cannot read {path} as an image: {error}") from error
