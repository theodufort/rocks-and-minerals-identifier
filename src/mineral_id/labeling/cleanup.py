"""Deterministic cleanup of suggested boxes: no model, same input -> same result.

Two safe fixes, both logged:

* `duplicate`  a box with IoU >= 0.8 with a bigger one is removed (same specimen twice).
* `tiny`       a box under 1% of the image is removed when another box is >= 10x larger.
               On mineralimage5K photos these are almost always the scale cube or a speck;
               a tiny box with no big sibling is left for the crop check.

Deliberately not done: merging or flagging images with many boxes, or nested boxes. Checked
on a sample, most 4+ box images are trays of separate specimens (the boxes are right), and
for training crops a nested or overlapping box still shows mineral. What hurts training is
a box that is *not on a mineral* (scale cube, label, vial, background): pixels alone cannot
tell a grey cube from a grey rock, so `verify.py` asks the vision model about each crop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mineral_id.review.store import Box

DUP_IOU = 0.8
TINY_AREA = 0.01
TINY_RATIO = 10.0

AUTO_TAG = "[auto]"
FLAG_TAG = "[flag]"
AUDIT_TAG = "[audit]"


def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a: Box, b: Box) -> float:
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a: Box, b: Box) -> float:
    i = inter(a, b)
    u = area(a) + area(b) - i
    return i / u if u > 0 else 0.0


@dataclass
class Cleanup:
    boxes: list[Box]
    removed: list[tuple[Box, str]] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.removed)

    def summary(self) -> str:
        why = sorted({r for _, r in self.removed})
        return f"removed {len(self.removed)} box(es): {', '.join(why)}"


def clean_boxes(boxes: list[Box]) -> Cleanup:
    out = Cleanup(boxes=[tuple(b) for b in boxes])  # type: ignore[misc]

    # duplicate: biggest first, drop anything that mostly repeats a box already kept
    keep: list[int] = []
    for i in sorted(range(len(out.boxes)), key=lambda i: area(out.boxes[i]), reverse=True):
        if any(iou(out.boxes[i], out.boxes[k]) >= DUP_IOU for k in keep):
            out.removed.append((out.boxes[i], "duplicate"))
        else:
            keep.append(i)
    out.boxes = [out.boxes[i] for i in sorted(keep)]

    # tiny, next to a much bigger box
    biggest = max((area(b) for b in out.boxes), default=0.0)
    for b in [b for b in out.boxes if area(b) < TINY_AREA and biggest >= TINY_RATIO * area(b)]:
        out.removed.append((b, "tiny"))
        out.boxes.remove(b)
    return out


def tag_note(note: str, tag: str, text: str) -> str:
    """Append `tag text` to a review note, once."""
    line = f"{tag} {text}"
    if line in note:
        return note
    return f"{note}\n{line}".strip()
