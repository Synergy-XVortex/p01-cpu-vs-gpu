"""Model definitions, identical to section 3 of the notebook.

Keeping the exact same module structure guarantees that the checkpoints written by
the notebook (`artifacts/<model>_cifar10.pt`) load here without conversion.
`tests/test_models.py` checks that both definitions stay in sync.
"""

import torch
import torch.nn as nn
import torchvision

CIFAR10_CLASS_COUNT = 10
MODEL_NAMES = ("small_cnn", "resnet18")


class SmallCNN(nn.Module):
    """Lightweight baseline: three conv blocks followed by a small classifier."""

    def __init__(self, class_count: int = CIFAR10_CLASS_COUNT) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        # Three 2x2 poolings reduce the 32x32 input to 4x4.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, class_count),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def build_resnet18(class_count: int = CIFAR10_CLASS_COUNT) -> nn.Module:
    """ResNet-18 adapted to 32x32 inputs (3x3 stride-1 stem, no max-pooling)."""
    model = torchvision.models.resnet18(weights=None, num_classes=class_count)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def create_model(model_name: str) -> nn.Module:
    """Builds an untrained model from its name."""
    if model_name == "small_cnn":
        return SmallCNN()
    if model_name == "resnet18":
        return build_resnet18()
    raise ValueError(f"Unknown model name: {model_name!r}. Expected one of {MODEL_NAMES}.")
