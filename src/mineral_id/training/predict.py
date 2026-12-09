"""Load a checkpoint written by `train` and classify images."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import timm
import torch
from PIL import Image
from safetensors.torch import load_file

from mineral_id.training.data import build_transforms


@dataclass
class Predictor:
    model: torch.nn.Module
    labels: list[str]
    image_size: int
    device: torch.device

    @classmethod
    def load(cls, checkpoint_dir: Path, device: str | None = None) -> Predictor:
        meta = json.loads((checkpoint_dir / "meta.json").read_text("utf-8"))
        cfg = meta["config"]
        labels: list[str] = meta["labels"]
        model = timm.create_model(cfg["model"], pretrained=False, num_classes=len(labels))
        state = load_file(str(checkpoint_dir / "model.safetensors"))
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
        model.load_state_dict(state)
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model.eval().to(dev)
        return cls(model, labels, int(cfg["image_size"]), dev)

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 5) -> list[tuple[str, float]]:
        x = build_transforms(self.image_size, train=False)(image.convert("RGB"))
        probs = self.model(x.unsqueeze(0).to(self.device)).softmax(dim=1)[0]
        values, idx = probs.topk(min(top_k, len(self.labels)))
        return [
            (self.labels[i], float(v)) for v, i in zip(values.tolist(), idx.tolist(), strict=True)
        ]
