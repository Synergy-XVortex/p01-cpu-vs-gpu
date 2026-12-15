"""Inference pipeline with the four stages of the architecture kept separate.

Loading (once) -> preprocessing (CPU) -> inference (CPU or GPU) -> post-processing.
Each request returns its predictions together with the time spent in each stage, so
the same object serves the CLI, the monitoring scenario and the quick benchmark.
"""

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from p01.errors import DeviceUnavailableError, InvalidInputError, ModelLoadError
from p01.models import create_model
from p01.preprocessing import CIFAR10_CLASSES, preprocess_batch, validate_raw_batch

DEFAULT_CHECKPOINT_DIR = Path("artifacts")


def default_checkpoint_path(model_name: str) -> Path:
    """Path where the notebook saves the weights of `model_name`."""
    return DEFAULT_CHECKPOINT_DIR / f"{model_name}_cifar10.pt"


def resolve_device(device_name: str) -> torch.device:
    """Turns 'cpu' or 'cuda' into a device, failing early if the GPU is missing."""
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise DeviceUnavailableError("CUDA was requested but no GPU is visible to PyTorch.")
        return torch.device("cuda")
    raise DeviceUnavailableError(f"Unknown device {device_name!r}. Expected 'cpu' or 'cuda'.")


def synchronize(device: torch.device) -> None:
    """Waits for pending GPU work so that wall-clock timings are correct (no-op on CPU)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass(frozen=True)
class Prediction:
    class_index: int
    class_name: str
    confidence: float


@dataclass(frozen=True)
class InferenceResult:
    predictions: list[Prediction]
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float

    @property
    def total_ms(self) -> float:
        return self.preprocess_ms + self.inference_ms + self.postprocess_ms


class InferencePipeline:
    """Holds a model in eval mode on one device and serves prediction requests."""

    def __init__(self, model: nn.Module, device: torch.device, model_name: str) -> None:
        self.model = model.to(device).eval()
        self.device = device
        self.model_name = model_name

    @classmethod
    def from_checkpoint(cls, model_name: str, weights_path: Path, device_name: str = "cpu") -> "InferencePipeline":
        """Loading stage: builds the model and loads the weights written by the notebook."""
        device = resolve_device(device_name)
        try:
            model = create_model(model_name)
        except ValueError as error:
            raise ModelLoadError(str(error)) from error
        if not weights_path.is_file():
            raise ModelLoadError(
                f"Weights not found: {weights_path}. Run the notebook once to train the model, "
                "or see the README for the published checkpoint."
            )
        try:
            checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["state_dict"])
        except (KeyError, RuntimeError, OSError) as error:
            raise ModelLoadError(f"Cannot load weights from {weights_path}: {error}") from error
        return cls(model, device, model_name)

    @torch.inference_mode()
    def predict(self, raw_images: np.ndarray) -> InferenceResult:
        """Runs one request on a uint8 batch of shape (N, 32, 32, 3)."""
        validate_raw_batch(raw_images)
        synchronize(self.device)
        started = time.perf_counter()

        batch = preprocess_batch(raw_images)
        after_preprocess = time.perf_counter()

        # The host-to-device transfer belongs to the inference stage: it only exists
        # because of the hardware choice, which is what this stage measures.
        logits = self.model(batch.to(self.device))
        probabilities = torch.softmax(logits, dim=1)
        confidences, class_indices = probabilities.max(dim=1)
        confidences, class_indices = confidences.cpu(), class_indices.cpu()
        synchronize(self.device)
        after_inference = time.perf_counter()

        predictions = [
            Prediction(int(index), CIFAR10_CLASSES[int(index)], float(confidence))
            for index, confidence in zip(class_indices, confidences)
        ]
        after_postprocess = time.perf_counter()

        return InferenceResult(
            predictions=predictions,
            preprocess_ms=(after_preprocess - started) * 1e3,
            inference_ms=(after_inference - after_preprocess) * 1e3,
            postprocess_ms=(after_postprocess - after_inference) * 1e3,
        )

    def predict_one(self, raw_image: np.ndarray) -> InferenceResult:
        """Convenience wrapper for the real-time case: one HWC image per request."""
        if not isinstance(raw_image, np.ndarray) or raw_image.ndim != 3:
            raise InvalidInputError("Expected a single image of shape (32, 32, 3).")
        return self.predict(raw_image[np.newaxis])
