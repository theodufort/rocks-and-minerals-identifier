"""Evaluate a checkpoint on the validation split it was trained with."""

from __future__ import annotations

import csv
import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

from mineral_id.data import labels as labels_mod
from mineral_id.training.data import MineralImages, build_transforms
from mineral_id.training.metrics import classification_metrics
from mineral_id.training.predict import Predictor
from mineral_id.training.train import CropMode, TrainConfig, _prepare_rows


@contextmanager
def _without_label_cleanup():
    """Rebuild labels as they were before synonym merging (for older checkpoints)."""
    aliases, junk = dict(labels_mod.LABEL_ALIASES), labels_mod.JUNK_LABELS
    labels_mod.LABEL_ALIASES.clear()
    labels_mod.JUNK_LABELS = frozenset()
    try:
        yield
    finally:
        labels_mod.LABEL_ALIASES.update(aliases)
        labels_mod.JUNK_LABELS = junk


def _config(meta: dict[str, Any]) -> TrainConfig:
    raw = dict(meta["config"])
    raw["crop"] = CropMode(raw["crop"])
    known = TrainConfig.__dataclass_fields__
    return TrainConfig(**{k: v for k, v in raw.items() if k in known})


def evaluate_checkpoint(
    checkpoint: Path, out_dir: Path, *, batch_size: int = 64, num_workers: int = 6
) -> dict[str, Any]:
    """Write `metrics.json` and `per_class.csv` to `out_dir` and return the summary."""
    meta = json.loads((checkpoint / "meta.json").read_text("utf-8"))
    cfg = _config(meta)
    accelerator = Accelerator(mixed_precision="no")
    train_rows, val_rows, names, ds, sha = _prepare_rows(cfg, accelerator)
    if names != meta["labels"]:
        with _without_label_cleanup():
            train_rows, val_rows, names, ds, sha = _prepare_rows(cfg, accelerator)
    if names != meta["labels"]:
        raise RuntimeError(
            f"{checkpoint}: the dataset no longer gives the checkpoint's {len(meta['labels'])} "
            "labels; was it trained on another revision or label set?"
        )

    label_to_id = {n: i for i, n in enumerate(names)}
    predictor = Predictor.load(checkpoint)
    val_set = MineralImages(
        ds,  # type: ignore[arg-type]
        val_rows.indices,
        [label_to_id[x] for x in val_rows.labels],
        val_rows.boxes,
        build_transforms(cfg.image_size, train=False),
        crop=cfg.crop is not CropMode.NONE,
    )
    loader = DataLoader(val_set, batch_size=batch_size, num_workers=num_workers)
    device_type = predictor.device.type
    chunks: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    with torch.no_grad(), torch.autocast(device_type, enabled=device_type == "cuda"):
        for images, y in loader:
            chunks.append(predictor.model(images.to(predictor.device)).float().cpu())
            targets.append(y)

    summary, rows = classification_metrics(
        torch.cat(chunks), torch.cat(targets), names, Counter(train_rows.labels)
    )
    summary = {"checkpoint": str(checkpoint), "dataset_revision": sha, **summary}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=1), "utf-8")
    with (out_dir / "per_class.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return summary
