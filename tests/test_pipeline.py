"""Nominal and error tests of the inference pipeline (gate G4)."""

import numpy as np
import pytest
import torch

from p01.errors import DeviceUnavailableError, InvalidInputError, ModelLoadError
from p01.pipeline import InferencePipeline
from p01.preprocessing import CIFAR10_CLASSES


def test_single_image_returns_one_valid_prediction(checkpoint_path, raw_image):
    pipeline = InferencePipeline.from_checkpoint("small_cnn", checkpoint_path, "cpu")
    result = pipeline.predict_one(raw_image)

    assert len(result.predictions) == 1
    prediction = result.predictions[0]
    assert prediction.class_name == CIFAR10_CLASSES[prediction.class_index]
    assert 0.0 <= prediction.confidence <= 1.0
    assert result.total_ms > 0


def test_batch_returns_one_prediction_per_image(checkpoint_path):
    pipeline = InferencePipeline.from_checkpoint("small_cnn", checkpoint_path, "cpu")
    batch = np.zeros((8, 32, 32, 3), dtype=np.uint8)
    assert len(pipeline.predict(batch).predictions) == 8


def test_prediction_is_deterministic(checkpoint_path, raw_image):
    pipeline = InferencePipeline.from_checkpoint("small_cnn", checkpoint_path, "cpu")
    first = pipeline.predict_one(raw_image).predictions[0]
    second = pipeline.predict_one(raw_image).predictions[0]
    assert first.class_index == second.class_index
    assert first.confidence == pytest.approx(second.confidence)


@pytest.mark.parametrize(
    "bad_input",
    [
        np.zeros((1, 16, 16, 3), dtype=np.uint8),  # wrong size
        np.zeros((1, 32, 32, 3), dtype=np.float32),  # wrong dtype
        np.zeros((0, 32, 32, 3), dtype=np.uint8),  # empty batch
        np.zeros((1, 3, 32, 32), dtype=np.uint8),  # channels first
        [[0, 1, 2]],  # not an array
    ],
)
def test_malformed_batch_is_rejected(checkpoint_path, bad_input):
    pipeline = InferencePipeline.from_checkpoint("small_cnn", checkpoint_path, "cpu")
    with pytest.raises(InvalidInputError):
        pipeline.predict(bad_input)


def test_missing_weights_are_reported(tmp_path):
    with pytest.raises(ModelLoadError, match="Weights not found"):
        InferencePipeline.from_checkpoint("small_cnn", tmp_path / "absent.pt", "cpu")


def test_weights_of_another_model_are_rejected(checkpoint_path):
    with pytest.raises(ModelLoadError):
        InferencePipeline.from_checkpoint("resnet18", checkpoint_path, "cpu")


def test_unknown_model_is_rejected(checkpoint_path):
    with pytest.raises(ModelLoadError, match="Unknown model"):
        InferencePipeline.from_checkpoint("vgg16", checkpoint_path, "cpu")


@pytest.mark.skipif(torch.cuda.is_available(), reason="only meaningful on a machine without GPU")
def test_cuda_without_gpu_is_reported(checkpoint_path):
    with pytest.raises(DeviceUnavailableError):
        InferencePipeline.from_checkpoint("small_cnn", checkpoint_path, "cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
def test_cpu_and_gpu_predict_the_same_class(checkpoint_path):
    batch = np.random.default_rng(1).integers(0, 256, size=(64, 32, 32, 3), dtype=np.uint8)
    cpu = InferencePipeline.from_checkpoint("small_cnn", checkpoint_path, "cpu").predict(batch)
    gpu = InferencePipeline.from_checkpoint("small_cnn", checkpoint_path, "cuda").predict(batch)
    agreement = np.mean([a.class_index == b.class_index for a, b in zip(cpu.predictions, gpu.predictions)])
    assert agreement >= 0.98
