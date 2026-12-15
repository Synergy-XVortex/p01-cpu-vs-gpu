"""Exports one CIFAR-10 test image per class to examples/, as 32x32 PNG files.

These are the demonstration inputs of the CLI. Requires the dataset in data/
(downloaded by the notebook, or by this script).

Usage: python scripts/export_examples.py
"""

from pathlib import Path

import torchvision
from PIL import Image

from p01.preprocessing import CIFAR10_CLASSES


def main(data_dir: Path = Path("data"), output_dir: Path = Path("examples")) -> None:
    test_set = torchvision.datasets.CIFAR10(root=str(data_dir), train=False, download=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    exported = set()
    for index, label in enumerate(test_set.targets):
        if label in exported:
            continue
        path = output_dir / f"{CIFAR10_CLASSES[label]}.png"
        Image.fromarray(test_set.data[index]).save(path)
        print(f"{path} (image de test n° {index})")
        exported.add(label)
        if len(exported) == len(CIFAR10_CLASSES):
            break


if __name__ == "__main__":
    main()
