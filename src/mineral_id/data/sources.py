"""Rebuild the combined dataset from its upstream Hub sources.

Port of the old notebooks:
  data/mineralimage5K-98/download_data.ipynb
  data/Minerals_type_images1/download_data.ipynb
  data/combine_datasets.ipynb

Fixes over the notebooks: ClassLabel ids are mapped to names *before* any cast to string
(the notebooks leaked ids such as "9" and "11" as labels), and the upstream bounding boxes
are kept instead of dropped.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any, cast

from datasets import (
    ClassLabel,
    Dataset,
    DatasetDict,
    Features,
    Image,
    List,
    Value,
    concatenate_datasets,
    load_dataset,
)
from rich.console import Console

from mineral_id.config import Settings, get_settings
from mineral_id.data.labels import normalize_label

console = Console()

MINERALIMAGE5K = "Nech-C/mineralimage5K-98"
MINERALS_TYPE_IMAGES = "Quanli1/Minerals_type_images1"

# Box coordinates are normalised [x0, y0, x1, y1].
COMBINED_FEATURES = Features(
    {
        "image": Image(),
        "label": Value("string"),
        "source": Value("string"),
        "boxes": List(List(Value("float32"))),
    }
)


def _load_all_splits(repo: str, s: Settings) -> Dataset:
    dd = cast(DatasetDict, load_dataset(repo, cache_dir=str(s.hf_cache_dir), token=s.hf_token))
    return concatenate_datasets([dd[k] for k in sorted(dd.keys())])


def load_mineralimage5k(s: Settings) -> Dataset:
    ds = _load_all_splits(MINERALIMAGE5K, s)
    names = cast(ClassLabel, ds.features["name"]).names

    def convert(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        return {
            "label": [normalize_label(names[i]) for i in batch["name"]],
            "source": [MINERALIMAGE5K] * len(batch["name"]),
            "boxes": [[b["box"] for b in (mb or [])] for mb in batch["mineral_boxes"]],
        }

    ds = ds.map(
        convert,
        batched=True,
        remove_columns=["name", "description", "mineral_boxes"],
        desc="mineralimage5K-98",
    )
    return ds.cast(COMBINED_FEATURES)


def load_minerals_type_images(s: Settings) -> Dataset:
    ds = _load_all_splits(MINERALS_TYPE_IMAGES, s)

    def convert(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        texts: list[str | None] = batch["text"]
        return {
            # The caption's first word is the mineral name.
            "label": [
                normalize_label((t or "").split()[0] if (t or "").split() else "") for t in texts
            ],
            "source": [MINERALS_TYPE_IMAGES] * len(texts),
            "boxes": [[] for _ in texts],
        }

    ds = ds.map(convert, batched=True, remove_columns=["text"], desc="Minerals_type_images1")
    return ds.cast(COMBINED_FEATURES)


SOURCES: dict[str, Callable[[Settings], Dataset]] = {
    MINERALIMAGE5K: load_mineralimage5k,
    MINERALS_TYPE_IMAGES: load_minerals_type_images,
}


def build_combined(settings: Settings | None = None) -> DatasetDict:
    """Download every source, normalise it and concatenate into one `train` split."""
    s = settings or get_settings()
    parts: list[Dataset] = []
    for repo, loader in SOURCES.items():
        console.print(f"[bold]Loading[/] {repo}")
        try:
            part = loader(s)
        except Exception as exc:  # a source may have been removed from the Hub
            console.print(f"[yellow]Skipping {repo}: {exc}[/]")
            continue
        console.print(f"  {len(part):,} rows")
        parts.append(part)
    if not parts:
        raise RuntimeError("no source dataset could be loaded")
    combined = concatenate_datasets(parts).filter(
        lambda lab: lab != "", input_columns="label", desc="drop empty labels"
    )
    return DatasetDict({"train": combined})


def image_digest(image_cell: dict[str, Any]) -> str:
    """sha1 of an undecoded image cell's bytes (`Image(decode=False)`)."""
    data = image_cell.get("bytes")
    if data is None:
        raise ValueError("image cell has no bytes")
    return hashlib.sha1(data).hexdigest()


def upstream_boxes_by_digest(settings: Settings | None = None) -> dict[str, list[list[float]]]:
    """Map image sha1 -> boxes for every upstream image that has boxes."""
    s = settings or get_settings()
    ds = _load_all_splits(MINERALIMAGE5K, s).cast_column("image", Image(decode=False))
    ds = ds.select_columns(["image", "mineral_boxes"])
    out: dict[str, list[list[float]]] = {}
    for start in range(0, len(ds), 1000):
        batch = ds[start : start + 1000]
        for img, mb in zip(batch["image"], batch["mineral_boxes"], strict=True):
            boxes = [b["box"] for b in (mb or []) if b.get("box")]
            if boxes:
                out[image_digest(img)] = boxes
    return out
