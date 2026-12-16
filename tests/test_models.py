"""The package must define exactly the models of the notebook, or its checkpoints would not load."""

import ast
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torchvision

from p01.models import MODEL_NAMES, create_model
from p01.preprocessing import CIFAR10_MEAN, CIFAR10_STD

NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "P01_cpu_vs_gpu.ipynb"


def notebook_cell_defining(marker: str) -> str:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and marker in source:
            return source
    raise AssertionError(f"No notebook cell contains {marker!r}")


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_models_match_notebook_definitions(model_name):
    namespace = {"torch": torch, "nn": nn, "torchvision": torchvision, "CIFAR10_CLASS_COUNT": 10}
    exec(notebook_cell_defining("class SmallCNN"), namespace)

    notebook_state = namespace["create_model"](model_name).state_dict()
    package_state = create_model(model_name).state_dict()

    assert notebook_state.keys() == package_state.keys()
    for key, tensor in notebook_state.items():
        assert tensor.shape == package_state[key].shape, key


def test_normalisation_constants_match_notebook():
    module = ast.parse(notebook_cell_defining("CIFAR10_MEAN ="))
    constants = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in module.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id.startswith("CIFAR10_")
    }
    assert constants["CIFAR10_MEAN"] == CIFAR10_MEAN
    assert constants["CIFAR10_STD"] == CIFAR10_STD
