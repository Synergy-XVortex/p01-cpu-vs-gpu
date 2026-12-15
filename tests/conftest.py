from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from p01.models import create_model


@pytest.fixture
def checkpoint_path(tmp_path: Path) -> Path:
    """An untrained small_cnn saved in the notebook's checkpoint format.

    The tests check the pipeline's behaviour, not the model's accuracy, so random
    weights are enough and the tests do not depend on the published checkpoint.
    """
    torch.manual_seed(0)
    path = tmp_path / "small_cnn_cifar10.pt"
    torch.save({"state_dict": create_model("small_cnn").state_dict(), "summary": {}}, path)
    return path


@pytest.fixture
def raw_image() -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)


@pytest.fixture
def image_file(tmp_path: Path, raw_image: np.ndarray) -> Path:
    path = tmp_path / "image.png"
    Image.fromarray(raw_image).save(path)
    return path
