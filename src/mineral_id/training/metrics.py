"""Classification metrics from logits: accuracy, precision, recall, F1 (pure torch, no I/O)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

# Training-set size buckets used to report how accuracy depends on images per class.
SIZE_BUCKETS: tuple[tuple[str, int], ...] = (
    ("<50", 50),
    ("50-99", 100),
    ("100-299", 300),
    ("300+", 1 << 62),
)


def size_bucket(n_train: int) -> str:
    return next(name for name, upper in SIZE_BUCKETS if n_train < upper)


def classification_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    names: Sequence[str],
    train_counts: Mapping[str, int] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Summary metrics and one row per class.

    Precision of a class that is never predicted counts as 0 (scikit-learn's
    zero_division=0). Macro averages weigh every class equally; weighted averages weigh
    classes by their number of true samples (weighted recall equals accuracy).
    """
    k = len(names)
    y = targets.long().cpu()
    scores = logits.float().cpu()
    pred = scores.argmax(1)
    cm = torch.zeros(k, k, dtype=torch.long)
    cm.index_put_((y, pred), torch.ones_like(y), accumulate=True)
    tp = cm.diag().double()
    support = cm.sum(1).double()
    predicted = cm.sum(0).double()
    zero = torch.zeros_like(tp)
    prec = torch.where(predicted > 0, tp / predicted.clamp(min=1), zero)
    rec = torch.where(support > 0, tp / support.clamp(min=1), zero)
    f1 = torch.where(prec + rec > 0, 2 * prec * rec / (prec + rec), zero)
    present = support > 0  # classes with at least one validation sample
    w = support / support.sum()
    top5 = (scores.topk(min(5, k), 1).indices == y[:, None]).any(1).double().mean().item()

    summary: dict[str, Any] = {
        "classes": k,
        "val_images": int(support.sum()),
        "accuracy": (tp.sum() / support.sum()).item(),
        "top5_accuracy": top5,
        "balanced_accuracy": rec[present].mean().item(),
        "macro": {
            "precision": prec[present].mean().item(),
            "recall": rec[present].mean().item(),
            "f1": f1[present].mean().item(),
        },
        "weighted": {
            "precision": (w * prec).sum().item(),
            "recall": (w * rec).sum().item(),
            "f1": (w * f1).sum().item(),
        },
        "classes_never_predicted": int(((predicted == 0) & present).sum()),
    }
    if train_counts is not None:
        groups: dict[str, list[int]] = {}
        for i, name in enumerate(names):
            if present[i]:
                groups.setdefault(size_bucket(train_counts.get(name, 0)), []).append(i)
        order = [b for b, _ in SIZE_BUCKETS]
        summary["by_train_size"] = {
            b: {
                "classes": len(ix),
                "val_images": int(support[ix].sum()),
                "accuracy": (tp[ix].sum() / support[ix].sum()).item(),
                "macro_f1": f1[ix].mean().item(),
            }
            for b in order
            if (ix := groups.get(b))
        }

    rows = [
        {
            "class": names[i],
            "train_images": (train_counts or {}).get(names[i], 0),
            "val_images": int(support[i]),
            "predicted": int(predicted[i]),
            "precision": round(prec[i].item(), 4),
            "recall": round(rec[i].item(), 4),
            "f1": round(f1[i].item(), 4),
        }
        for i in sorted(range(k), key=lambda i: -f1[i].item())
    ]
    return summary, rows
