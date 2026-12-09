"""Merge dataset rows with review annotations into training-ready rows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from datasets import Dataset

from mineral_id.data.labels import is_suspicious_label, normalize_label
from mineral_id.review.store import Annotation, Box, Status


@dataclass
class Rows:
    """Rows selected for training. `indices` point into the source dataset."""

    indices: list[int] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    boxes: list[list[Box]] = field(default_factory=list)
    dropped_rejected: int = 0
    dropped_suspicious: int = 0
    dropped_unreviewed: int = 0
    relabelled: int = 0

    def subset(self, positions: Sequence[int]) -> Rows:
        return Rows(
            indices=[self.indices[p] for p in positions],
            labels=[self.labels[p] for p in positions],
            boxes=[self.boxes[p] for p in positions],
        )


def dataset_boxes(ds: Dataset) -> list[list[Box]] | None:
    if "boxes" not in ds.column_names:
        return None
    return [[tuple(b) for b in row or []] for row in ds["boxes"]]  # type: ignore[misc]


def collect_rows(
    labels: Sequence[Any],
    annotations: Mapping[int, Annotation],
    *,
    base_boxes: Sequence[list[Box]] | None = None,
    include_suggested_boxes: bool = True,
    drop_suspicious: bool = True,
    approved_only: bool = False,
) -> Rows:
    """Apply reviews: drop rejected rows, apply label fixes, prefer reviewed boxes.

    Boxes on a reviewed (approved/unsure) row are "confirmed". Boxes on an unreviewed row
    (e.g. from `review import-boxes`) and `base_boxes` are suggestions, used only when
    `include_suggested_boxes` is set.
    """
    out = Rows()
    for idx, raw in enumerate(labels):
        ann = annotations.get(idx)
        if ann is not None and ann.status is Status.REJECTED:
            out.dropped_rejected += 1
            continue
        if approved_only and (ann is None or ann.status is not Status.APPROVED):
            out.dropped_unreviewed += 1
            continue
        label = normalize_label(raw)
        if ann is not None and ann.label:
            if ann.label != label:
                out.relabelled += 1
            label = ann.label
        if drop_suspicious and is_suspicious_label(label):
            out.dropped_suspicious += 1
            continue
        boxes: list[Box] = []
        if ann is not None and ann.boxes and ann.status is not Status.UNREVIEWED:
            boxes = list(ann.boxes)
        elif include_suggested_boxes:
            if ann is not None and ann.boxes:
                boxes = list(ann.boxes)
            elif base_boxes is not None:
                boxes = list(base_boxes[idx])
        out.indices.append(idx)
        out.labels.append(label)
        out.boxes.append(boxes)
    return out
