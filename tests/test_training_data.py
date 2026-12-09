from __future__ import annotations

import torch
from datasets import Dataset
from PIL import Image

from mineral_id.training.data import MineralImages, build_transforms, crop_to_boxes


def test_crop_to_boxes_uses_union_with_padding() -> None:
    img = Image.new("RGB", (100, 100))
    out = crop_to_boxes(img, [(0.2, 0.2, 0.4, 0.4), (0.5, 0.5, 0.6, 0.6)], pad=0.0)
    assert out.size == (40, 40)
    assert crop_to_boxes(img, []).size == (100, 100)
    padded = crop_to_boxes(img, [(0.0, 0.0, 0.5, 0.5)], pad=0.1)
    assert padded.size == (55, 55)


def test_transforms_shapes() -> None:
    img = Image.new("RGB", (300, 200), (120, 60, 30))
    for train in (True, False):
        x = build_transforms(64, train=train)(img)
        assert isinstance(x, torch.Tensor)
        assert x.shape == (3, 64, 64)
        assert x.dtype == torch.float32


def test_mineral_images_dataset(tiny_dataset: Dataset) -> None:
    ds = MineralImages(
        tiny_dataset,
        indices=[2, 5],
        targets=[1, 0],
        boxes=[[(0.1, 0.1, 0.6, 0.7)], []],
        transform=build_transforms(32, train=False),
        crop=True,
    )
    assert len(ds) == 2
    x, y = ds[0]
    assert x.shape == (3, 32, 32)
    assert y == 1
