"""Multi-GPU fine-tuning with timm + Hugging Face Accelerate.

Single GPU / CPU:  uv run mineral-id train
3 x RTX A4000:     uv run accelerate launch --multi_gpu --num_processes 3 \
                       --mixed_precision bf16 -m mineral_id.cli train
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import cast

import timm
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from rich.console import Console
from safetensors.torch import save_file
from timm.data.mixup import Mixup
from timm.loss.cross_entropy import SoftTargetCrossEntropy
from torch import nn
from torch.utils.data import DataLoader

from mineral_id.config import get_settings
from mineral_id.data.hub import load_train_split
from mineral_id.data.labels import build_label_maps, filter_rare_classes, stratified_split
from mineral_id.data.prepare import Rows, collect_rows, dataset_boxes
from mineral_id.review.store import ReviewStore
from mineral_id.training.data import MineralImages, build_transforms

console = Console()


class CropMode(StrEnum):
    NONE = "none"
    REVIEWED = "reviewed"  # crop only to boxes drawn/confirmed in the review UI
    ALL = "all"  # also use the dataset's (auto-detected) boxes


@dataclass
class TrainConfig:
    model: str = "convnext_tiny.in12k_ft_in1k"
    image_size: int = 224
    epochs: int = 30
    batch_size: int = 64  # per GPU; 64 x 224px convnext_tiny in bf16 fits easily in 16 GB
    lr: float = 4e-4  # scaled linearly by the number of processes
    weight_decay: float = 0.05
    warmup_epochs: float = 1.0
    label_smoothing: float = 0.1
    min_per_class: int = 10
    val_fraction: float = 0.1
    num_workers: int = 6
    seed: int = 42
    crop: CropMode = CropMode.REVIEWED
    approved_only: bool = False
    drop_suspicious: bool = True
    limit: int | None = None  # use only the first N rows (smoke tests)
    revision: str | None = None
    run_name: str | None = None
    grad_accum: int = 1
    compile: bool = False
    precision: str = "bf16"  # Ampere (RTX A4000) supports bf16; use fp16 on older GPUs
    drop_path: float = 0.0  # stochastic depth rate passed to timm
    mixup: float = 0.0  # probability of applying mixup/cutmix to a batch (0 = off)


def _prepare_rows(
    cfg: TrainConfig, accelerator: Accelerator
) -> tuple[Rows, Rows, list[str], object, str]:
    settings = get_settings()
    with accelerator.main_process_first():  # only rank 0 downloads
        ds, sha = load_train_split(settings, revision=cfg.revision)
    if cfg.limit:
        ds = ds.select(range(min(cfg.limit, len(ds))))

    annotations = {}
    if settings.review_db.exists():
        store = ReviewStore(settings.review_db)
        annotations = store.all()
        store.close()

    base_boxes = dataset_boxes(ds) if cfg.crop is CropMode.ALL else None
    rows = collect_rows(
        ds["label"],
        annotations,
        base_boxes=base_boxes,
        include_suggested_boxes=cfg.crop is CropMode.ALL,
        drop_suspicious=cfg.drop_suspicious,
        approved_only=cfg.approved_only,
    )
    keep, report = filter_rare_classes(rows.labels, cfg.min_per_class)
    rows_kept = rows.subset(keep)
    tr, va = stratified_split(rows_kept.labels, cfg.val_fraction, seed=cfg.seed)
    names, _ = build_label_maps(rows_kept.labels)

    if accelerator.is_main_process:
        console.print(
            f"dataset {settings.dataset_repo}@{sha[:8]}: {len(ds):,} rows, "
            f"{len(annotations):,} reviewed\n"
            f"  dropped: {rows.dropped_rejected:,} rejected, "
            f"{rows.dropped_suspicious:,} suspicious labels, "
            f"{rows.dropped_unreviewed:,} unreviewed; relabelled {rows.relabelled:,}\n"
            f"  classes with >= {cfg.min_per_class} images: {report.kept_classes:,} "
            f"(dropped {report.dropped_classes:,} classes / {report.dropped_rows:,} rows)\n"
            f"  train {len(tr):,} / val {len(va):,}"
        )
    if report.kept_classes < 2:
        raise RuntimeError("fewer than 2 classes left; lower --min-per-class")
    return rows_kept.subset(tr), rows_kept.subset(va), names, ds, sha


def _cosine_with_warmup(optimizer: torch.optim.Optimizer, warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader, accelerator: Accelerator) -> dict[str, float]:
    model.eval()
    correct1 = torch.zeros((), device=accelerator.device)
    correct5 = torch.zeros((), device=accelerator.device)
    seen = torch.zeros((), device=accelerator.device)
    loss_sum = torch.zeros((), device=accelerator.device)
    for images, batch_targets in loader:
        logits, targets = accelerator.gather_for_metrics((model(images), batch_targets))
        loss_sum += nn.functional.cross_entropy(logits.float(), targets, reduction="sum")
        top5 = logits.topk(min(5, logits.shape[1]), dim=1).indices
        correct1 += (top5[:, 0] == targets).sum()
        correct5 += (top5 == targets[:, None]).any(dim=1).sum()
        seen += targets.numel()
    model.train()
    n = max(1.0, seen.item())
    return {
        "val_loss": loss_sum.item() / n,
        "top1": correct1.item() / n,
        "top5": correct5.item() / n,
    }


def save_checkpoint(
    out_dir: Path, model: nn.Module, names: list[str], cfg: TrainConfig, extra: dict[str, object]
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(out_dir / "model.safetensors"))
    meta = {"config": asdict(cfg), "labels": names, **extra}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def train(cfg: TrainConfig) -> Path:
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.grad_accum,
        mixed_precision=cfg.precision if torch.cuda.is_available() else "no",
    )
    set_seed(cfg.seed)
    train_rows, val_rows, names, hf_ds, sha = _prepare_rows(cfg, accelerator)
    label_to_id = {n: i for i, n in enumerate(names)}

    crop = cfg.crop is not CropMode.NONE
    train_set = MineralImages(
        hf_ds,  # type: ignore[arg-type]
        train_rows.indices,
        [label_to_id[x] for x in train_rows.labels],
        train_rows.boxes,
        build_transforms(cfg.image_size, train=True),
        crop=crop,
    )
    val_set = MineralImages(
        hf_ds,  # type: ignore[arg-type]
        val_rows.indices,
        [label_to_id[x] for x in val_rows.labels],
        val_rows.boxes,
        build_transforms(cfg.image_size, train=False),
        crop=crop,
    )
    loader_kw = {
        "num_workers": cfg.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": cfg.num_workers > 0,
    }
    train_loader = DataLoader(
        train_set, batch_size=cfg.batch_size, shuffle=True, drop_last=True, **loader_kw
    )
    val_loader = DataLoader(val_set, batch_size=cfg.batch_size * 2, shuffle=False, **loader_kw)

    model: nn.Module = timm.create_model(
        cfg.model, pretrained=True, num_classes=len(names), drop_path_rate=cfg.drop_path
    )
    model = model.to(memory_format=torch.channels_last)  # type: ignore[call-overload]
    if cfg.compile:
        model = torch.compile(model)  # type: ignore[assignment]

    lr = cfg.lr * accelerator.num_processes
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    model, optimizer, train_loader, val_loader = accelerator.prepare(
        model, optimizer, train_loader, val_loader
    )
    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum)
    # A scheduler wrapped by accelerator.prepare steps once per process on every optimizer
    # step, so size the schedule in those units. Without this, 3 GPUs finished the cosine
    # schedule after a third of the epochs and trained the rest at LR 0.
    sched_per_epoch = steps_per_epoch * accelerator.num_processes
    scheduler = _cosine_with_warmup(
        optimizer, int(sched_per_epoch * cfg.warmup_epochs), sched_per_epoch * cfg.epochs
    )
    scheduler = accelerator.prepare(scheduler)
    criterion: nn.Module = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    mixer: Mixup | None = None
    if cfg.mixup > 0:
        # Mixup/cutmix turns targets into soft labels and applies label smoothing itself.
        mixer = Mixup(
            mixup_alpha=0.8, cutmix_alpha=1.0, prob=cfg.mixup,
            label_smoothing=cfg.label_smoothing, num_classes=len(names),
        )  # fmt: skip
        criterion = SoftTargetCrossEntropy()

    run_name = cfg.run_name or time.strftime("%Y%m%d-%H%M%S")
    run_dir = get_settings().runs_dir / run_name
    if accelerator.is_main_process:
        run_dir.mkdir(parents=True, exist_ok=True)
        console.print(
            f"[bold]training[/] {cfg.model} on {accelerator.num_processes} process(es), "
            f"device={accelerator.device}, precision={accelerator.mixed_precision}, "
            f"{len(names)} classes, effective batch "
            f"{cfg.batch_size * accelerator.num_processes * cfg.grad_accum}, lr {lr:.2e}\n"
            f"  run dir: {run_dir}"
        )

    best = -1.0
    history: list[dict[str, float]] = []
    for epoch in range(cfg.epochs):
        model.train()
        t0 = time.time()
        running = torch.zeros((), device=accelerator.device)
        for step, (batch_images, batch_targets) in enumerate(train_loader):
            images = batch_images.to(memory_format=torch.channels_last)
            targets = batch_targets
            if mixer is not None:
                images, targets = mixer(images, targets)
            with accelerator.accumulate(model):
                loss = criterion(model(images), targets)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            running += loss.detach()
            if accelerator.is_main_process and step % 50 == 0:
                console.print(
                    f"  epoch {epoch + 1} step {step}/{len(train_loader)} "
                    f"loss {loss.item():.4f} lr {scheduler.get_last_lr()[0]:.2e}"
                )
        mean_running = cast(torch.Tensor, accelerator.reduce(running, "mean"))
        train_loss = mean_running.item() / max(1, len(train_loader))
        metrics = _evaluate(model, val_loader, accelerator)
        metrics |= {"epoch": epoch + 1, "train_loss": train_loss, "secs": time.time() - t0}
        history.append(metrics)
        if accelerator.is_main_process:
            console.print(
                f"[bold]epoch {epoch + 1}/{cfg.epochs}[/] train_loss {train_loss:.4f} "
                f"val_loss {metrics['val_loss']:.4f} top1 {metrics['top1']:.4f} "
                f"top5 {metrics['top5']:.4f} ({metrics['secs']:.0f}s)"
            )
            (run_dir / "history.json").write_text(json.dumps(history, indent=2), "utf-8")
            unwrapped = accelerator.unwrap_model(model)
            extra = {"dataset_revision": sha, "metrics": metrics}
            save_checkpoint(run_dir / "last", unwrapped, names, cfg, extra)
            if metrics["top1"] > best:
                best = metrics["top1"]
                save_checkpoint(run_dir / "best", unwrapped, names, cfg, extra)
                console.print(f"  [green]new best top1 {best:.4f}[/] -> {run_dir / 'best'}")
        accelerator.wait_for_everyone()

    accelerator.end_training()
    return run_dir
