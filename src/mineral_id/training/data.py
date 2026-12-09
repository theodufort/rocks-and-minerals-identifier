"""Torch datasets and transforms."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from datasets import Dataset as HFDataset
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision.transforms import v2

from mineral_id.review.store import Box

# Some scraped images are truncated; decode what is there instead of crashing a worker.
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def crop_to_boxes(img: Image.Image, boxes: Sequence[Box], pad: float = 0.08) -> Image.Image:
    """Crop to the union of normalised boxes, padded by `pad` of the box size."""
    if not boxes:
        return img
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    pw, ph = (x1 - x0) * pad, (y1 - y0) * pad
    w, h = img.size
    left, top = max(0.0, x0 - pw) * w, max(0.0, y0 - ph) * h
    right, bottom = min(1.0, x1 + pw) * w, min(1.0, y1 + ph) * h
    if right - left < 8 or bottom - top < 8:
        return img
    return img.crop((int(left), int(top), int(right), int(bottom)))


def build_transforms(image_size: int, *, train: bool) -> v2.Compose:
    if train:
        return v2.Compose(
            [
                v2.PILToTensor(),
                v2.RandomResizedCrop(image_size, scale=(0.35, 1.0), antialias=True),
                v2.RandomHorizontalFlip(),
                v2.RandomVerticalFlip(),
                v2.RandomApply([v2.RandomRotation((-30.0, 30.0))], p=0.3),
                v2.ColorJitter(0.25, 0.25, 0.2, 0.03),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                v2.RandomErasing(p=0.2),
            ]
        )
    return v2.Compose(
        [
            v2.PILToTensor(),
            v2.Resize(int(image_size * 1.14), antialias=True),
            v2.CenterCrop(image_size),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class MineralImages(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        hf: HFDataset,
        indices: Sequence[int],
        targets: Sequence[int],
        boxes: Sequence[Sequence[Box]] | None,
        transform: v2.Compose,
        *,
        crop: bool,
    ) -> None:
        self.hf = hf.select_columns(["image"])
        self.indices = list(indices)
        self.targets = list(targets)
        self.boxes = boxes
        self.transform = transform
        self.crop = crop

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        img: Image.Image = self.hf[self.indices[i]]["image"]
        img = img.convert("RGB")
        if self.crop and self.boxes is not None:
            img = crop_to_boxes(img, self.boxes[i])
        return self.transform(img), self.targets[i]
