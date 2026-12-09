from __future__ import annotations

import pytest
from datasets import Dataset, Features, Image, List, Value
from PIL import Image as PILImage


def _img(color: tuple[int, int, int], size: tuple[int, int] = (64, 48)) -> PILImage.Image:
    return PILImage.new("RGB", size, color)


@pytest.fixture
def tiny_dataset() -> Dataset:
    labels = ["quartz", "Quartz ", "pyrite", "pyrite", "11", "gold", "quartz", "pyrite"]
    colors = [(i * 30 % 255, 100, 200 - i * 20) for i in range(len(labels))]
    boxes: list[list[list[float]]] = [[] for _ in labels]
    boxes[2] = [[0.1, 0.1, 0.6, 0.7]]
    return Dataset.from_dict(
        {"image": [_img(c) for c in colors], "label": labels, "boxes": boxes},
        features=Features(
            {"image": Image(), "label": Value("string"), "boxes": List(List(Value("float32")))}
        ),
    )
