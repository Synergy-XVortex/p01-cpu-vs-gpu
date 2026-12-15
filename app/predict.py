"""Command-line interface: classify one or more CIFAR-10 sized images.

Usage (from the repository root, after `pip install -e .`):
    python -m app.predict examples/cat.png
    python -m app.predict examples/cat.png examples/ship.png --device cuda --json

Exit codes: 0 success, 2 invalid input, 3 model or device problem.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from p01.errors import DeviceUnavailableError, InvalidInputError, ModelLoadError
from p01.models import MODEL_NAMES
from p01.pipeline import InferencePipeline, default_checkpoint_path
from p01.preprocessing import load_image

EXIT_OK = 0
EXIT_INVALID_INPUT = 2
EXIT_SETUP_ERROR = 3


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify CIFAR-10 images with the P01 pipeline.")
    parser.add_argument("images", nargs="+", type=Path, help="Image files (32x32 RGB unless --resize).")
    parser.add_argument("--model", choices=MODEL_NAMES, default="small_cnn")
    parser.add_argument("--weights", type=Path, help="Checkpoint path (default: artifacts/<model>_cifar10.pt).")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--resize", action="store_true", help="Resize images that are not 32x32.")
    parser.add_argument("--json", action="store_true", help="Print one JSON document instead of a table.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    weights_path = arguments.weights or default_checkpoint_path(arguments.model)

    try:
        pipeline = InferencePipeline.from_checkpoint(arguments.model, weights_path, arguments.device)
    except (ModelLoadError, DeviceUnavailableError) as error:
        print(f"Erreur de configuration : {error}", file=sys.stderr)
        return EXIT_SETUP_ERROR

    try:
        raw_images = np.stack([load_image(path, resize=arguments.resize) for path in arguments.images])
        result = pipeline.predict(raw_images)
    except InvalidInputError as error:
        print(f"Entrée invalide : {error}", file=sys.stderr)
        return EXIT_INVALID_INPUT

    if arguments.json:
        document = {
            "model": arguments.model,
            "device": arguments.device,
            "latency_ms": {
                "preprocess": result.preprocess_ms,
                "inference": result.inference_ms,
                "postprocess": result.postprocess_ms,
                "total": result.total_ms,
            },
            "predictions": [
                {"image": str(path), "class": p.class_name, "class_index": p.class_index, "confidence": p.confidence}
                for path, p in zip(arguments.images, result.predictions)
            ],
        }
        print(json.dumps(document, indent=2, ensure_ascii=False))
    else:
        for path, prediction in zip(arguments.images, result.predictions):
            print(f"{path}\t{prediction.class_name}\t{prediction.confidence:.3f}")
        print(f"Latence de la requête : {result.total_ms:.2f} ms ({arguments.model}, {arguments.device})")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
