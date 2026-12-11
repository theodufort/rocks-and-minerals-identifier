"""Deterministic checks for boxes proposed by a vision-language model.

A VLM can answer with confident, well-formed boxes that are wrong: on the label instead of
the rock, on empty background, shifted because it used another coordinate convention, or
plain made up. None of the checks below use a model; they compare the boxes with the
pixels, so the same image + boxes always give the same verdict.

Two kinds of check:

* **Sanity (hard)**: a failure means the answer is unusable and is rejected.
  - `parsed`        the reply is JSON with 4 finite numbers per box
  - `in_frame`      coordinates fall inside the image (a common symptom of the wrong
                    coordinate convention or an invented box)
  - `geometry`      not degenerate: area between 0.5% and 97% of the image, aspect < 12:1
  - `count`         at most `max_boxes` boxes (long lists are usually confabulated)
  - `texture`       the box contains structure (luminance spread and edges), not a flat
                    patch of background
  - `on_specimen`   [plain backgrounds only] each box is at least 20% specimen pixels
  - `covers`        [plain backgrounds only] the boxes cover the specimen, not a corner
  - `stable`        [optional, 2nd request] the model gives the same box for the mirrored
                    image; boxes that move are guesses

* **Evidence**: independent signals that the box is *right*, not just plausible.
  - `covers`        boxes cover ≥ 70% of the segmented specimen
  - `agrees`        IoU ≥ 0.6 with the classical (background subtraction) detector box
  - `stable`        mirrored-image IoU ≥ 0.75

* **Info**: `contrast`, the box interior vs a ring just outside it. Logged only: it is too
  weak to prove a box right (a box on a white label passes) and, on close-ups where the
  mineral continues past the box, too noisy to prove it wrong.

Verdict: `reject` if any hard check fails. `accept` only if at least one evidence check
passes and none fails. Otherwise `review`: plausible, but nothing independent backs it
(typical for busy close-ups, where only `stable` can help), so a person should look.

"No box" answers: a "fills the frame" reply, or boxes whose union covers >= 90% of the
image (same meaning: train on the whole image), are `accept`ed as "no box" unless the
classical detector clearly sees a small isolated specimen.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from mineral_id.labeling import foreground as fgm
from mineral_id.labeling.vlm import VlmAnswer
from mineral_id.review.store import Box

IN_FRAME_TOL = 0.02
MIN_AREA, MAX_AREA, MAX_ASPECT = 0.005, 0.97, 12.0
MIN_LUMA_STD, MIN_EDGE_FRAC = 6.0, 0.01
# Each box: fraction of its pixels that are specimen. 0.2 rather than higher because thin
# or branching crystals fill little of their own box. Calibrated on 300 real boxes: 91%
# accepted, while 600 shifted / corner-only corruptions were never accepted.
ON_SPECIMEN_MIN = 0.2
COVERS_FAIL, COVERS_PASS = 0.4, 0.7  # union of boxes: fraction of specimen covered
AGREE_IOU = 0.6
CONTRAST_LAB = 12.0
FULL_FRAME = 0.9  # union of boxes at least this big = "the whole image" = no box
STABLE_FAIL, STABLE_PASS = 0.5, 0.75
DUP_IOU = 0.85


class Verdict(StrEnum):
    ACCEPT = "accept"
    REVIEW = "review"
    REJECT = "reject"


@dataclass
class Check:
    name: str
    passed: bool | None  # None = not applicable / skipped
    hard: bool  # a failure rejects the answer
    evidence: bool = False  # a pass counts as independent support
    value: float | None = None
    detail: str = ""

    def __post_init__(self) -> None:  # numpy scalars -> plain types (JSON logging)
        if self.passed is not None:
            self.passed = bool(self.passed)
        if self.value is not None:
            self.value = float(self.value)


@dataclass
class Report:
    verdict: Verdict
    boxes: list[Box]  # cleaned boxes to keep ([] for "no box")
    checks: list[Check] = field(default_factory=list)

    @property
    def reasons(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if c.passed is False and c.detail]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "boxes": [list(b) for b in self.boxes],
            "checks": [asdict(c) for c in self.checks],
        }


# -- geometry helpers -------------------------------------------------------------------
def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def union_box(boxes: list[Box]) -> Box:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def mirror(b: Box) -> Box:
    return (1 - b[2], b[1], 1 - b[0], b[3])


def _clip(b: Box) -> Box:
    x0, y0, x1, y1 = (min(1.0, max(0.0, v)) for v in b)
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _px(b: Box, w: int, h: int) -> tuple[int, int, int, int]:
    return (
        int(b[0] * w),
        int(b[1] * h),
        max(int(b[0] * w) + 1, int(np.ceil(b[2] * w))),
        max(int(b[1] * h) + 1, int(np.ceil(b[3] * h))),
    )


def _box_mask(boxes: list[Box], shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    m = np.zeros(shape, dtype=bool)
    for b in boxes:
        x0, y0, x1, y1 = _px(b, w, h)
        m[y0:y1, x0:x1] = True
    return m


# -- individual checks ------------------------------------------------------------------
def _texture(gray: np.ndarray, boxes: list[Box]) -> Check:
    h, w = gray.shape
    mag = np.hypot(ndi.sobel(gray, 0), ndi.sobel(gray, 1))
    worst = (np.inf, np.inf)
    for b in boxes:
        x0, y0, x1, y1 = _px(b, w, h)
        patch, pm = gray[y0:y1, x0:x1], mag[y0:y1, x0:x1]
        stats = (float(patch.std()), float((pm > 30).mean()))
        worst = min(worst, stats)
    ok = worst[0] >= MIN_LUMA_STD and worst[1] >= MIN_EDGE_FRAC
    return Check(
        "texture",
        ok,
        hard=True,
        value=round(worst[0], 2),
        detail="" if ok else f"flat box (luma std {worst[0]:.1f}, edges {worst[1]:.1%})",
    )


def _contrast(lab: np.ndarray, boxes: list[Box]) -> Check:
    """Mean Lab colour inside the union box vs a ring around it."""
    h, w = lab.shape[:2]
    u = union_box(boxes)
    x0, y0, x1, y1 = _px(u, w, h)
    pad = max(3, int(0.06 * max(x1 - x0, y1 - y0)))
    ring = np.zeros((h, w), dtype=bool)
    ring[max(0, y0 - pad) : y1 + pad, max(0, x0 - pad) : x1 + pad] = True
    ring[y0:y1, x0:x1] = False
    if ring.sum() < 0.02 * h * w:
        return Check("contrast", None, hard=False, detail="box reaches the edges")
    inside = lab[y0:y1, x0:x1].reshape(-1, 3).mean(0)
    d = float(np.linalg.norm(inside - lab[ring].mean(0)))
    return Check(
        "contrast",
        d >= CONTRAST_LAB,
        hard=False,
        value=round(d, 1),
        detail="" if d >= CONTRAST_LAB else f"box looks like its surroundings (ΔE {d:.0f})",
    )


def check_answer(  # noqa: PLR0911, PLR0912  (a linear pipeline of early rejects)
    im: Image.Image,
    answer: VlmAnswer,
    *,
    mirrored: VlmAnswer | None = None,
    max_boxes: int = 6,
) -> Report:
    """Validate `answer` (boxes for `im`, as sent to the model). `mirrored` is the model's
    answer for the horizontally flipped image, if a stability check was requested."""
    checks: list[Check] = []

    def reject(c: Check) -> Report:
        checks.append(c)
        return Report(Verdict.REJECT, [], checks)

    if answer.parse_error:
        return reject(Check("parsed", False, hard=True, detail=answer.parse_error))
    checks.append(Check("parsed", True, hard=True))

    # Independent evidence from the pixels, computed once.
    small = im.convert("RGB")
    small.thumbnail((fgm.WORK_SIZE, fgm.WORK_SIZE))
    arr = np.asarray(small).astype(float)
    gray = arr @ np.array([0.299, 0.587, 0.114])
    lab = fgm._srgb_to_lab(arr)
    seg = fgm.segment(small)
    spec = fgm.specimen_mask(seg) if seg.ok else None
    cbox, creason = fgm.classical_box(small)

    in_frame = all(min(b) >= -IN_FRAME_TOL and max(b) <= 1 + IN_FRAME_TOL for b in answer.boxes)
    if answer.boxes and in_frame and area(_clip(union_box(answer.boxes))) >= FULL_FRAME:
        answer = VlmAnswer([], answer.raw_boxes, True, answer.descriptions, answer.text)
    if not answer.boxes:
        if not answer.fills_frame:
            return reject(Check("count", False, hard=True, detail="no boxes and no close-up flag"))
        # "Close-up, no box": only doubt it when the pixels clearly show a small specimen.
        if cbox is not None and area(cbox) < 0.5:
            checks.append(
                Check(
                    "agrees",
                    False,
                    hard=False,
                    evidence=True,
                    value=round(area(cbox), 3),
                    detail=f"model says close-up, detector sees a specimen ({area(cbox):.0%})",
                )
            )
            return Report(Verdict.REVIEW, [], checks)
        checks.append(Check("agrees", None, hard=False, evidence=True, detail=creason))
        return Report(Verdict.ACCEPT, [], checks)

    # Sanity
    lo = min(min(b) for b in answer.boxes)
    hi = max(max(b) for b in answer.boxes)
    if lo < -IN_FRAME_TOL or hi > 1 + IN_FRAME_TOL:
        return reject(
            Check(
                "in_frame",
                False,
                hard=True,
                value=round(hi, 3),
                detail=f"coordinates outside the image ({lo:.2f}..{hi:.2f}); check --coords",
            )
        )
    checks.append(Check("in_frame", True, hard=True))
    boxes: list[Box] = []
    for b in map(_clip, answer.boxes):
        if any(iou(b, k) >= DUP_IOU for k in boxes):
            continue  # exact/near duplicate: keep the first
        boxes.append(b)
    if len(boxes) > max_boxes:
        return reject(
            Check("count", False, hard=True, value=len(boxes), detail=f"{len(boxes)} boxes")
        )
    for b in boxes:
        a = area(b)
        bw, bh = b[2] - b[0], b[3] - b[1]
        aspect = max(bw, bh) / max(1e-6, min(bw, bh))
        if not MIN_AREA <= a <= MAX_AREA or aspect > MAX_ASPECT:
            return reject(
                Check(
                    "geometry",
                    False,
                    hard=True,
                    value=round(a, 4),
                    detail=f"area {a:.1%}, aspect {aspect:.1f}",
                )
            )
    checks.append(Check("geometry", True, hard=True))
    tex = _texture(gray, boxes)
    if not tex.passed:
        return reject(tex)
    checks.append(tex)

    # Specimen mask: only on plain backgrounds.
    if spec is not None:
        worst = min(float(spec[_box_mask([b], spec.shape)].mean()) for b in boxes)
        if worst < ON_SPECIMEN_MIN:
            return reject(
                Check(
                    "on_specimen",
                    False,
                    hard=True,
                    value=round(worst, 3),
                    detail=f"a box is {1 - worst:.0%} background",
                )
            )
        checks.append(Check("on_specimen", True, hard=True, value=round(worst, 3)))
        cov = float((spec & _box_mask(boxes, spec.shape)).sum() / spec.sum())
        if cov < COVERS_FAIL:
            return reject(
                Check(
                    "covers",
                    False,
                    hard=True,
                    evidence=True,
                    value=round(cov, 3),
                    detail=f"boxes cover only {cov:.0%} of the specimen",
                )
            )
        checks.append(
            Check(
                "covers",
                cov >= COVERS_PASS,
                hard=False,
                evidence=True,
                value=round(cov, 3),
                detail="" if cov >= COVERS_PASS else f"boxes cover {cov:.0%} of the specimen",
            )
        )
    else:
        checks.append(Check("covers", None, hard=False, evidence=True, detail=seg.reason))

    if cbox is not None:
        j = iou(union_box(boxes), cbox)
        checks.append(
            Check(
                "agrees",
                j >= AGREE_IOU,
                hard=False,
                evidence=True,
                value=round(j, 3),
                detail="" if j >= AGREE_IOU else f"IoU {j:.2f} with the classical detector",
            )
        )
    else:
        checks.append(Check("agrees", None, hard=False, evidence=True, detail=creason))

    checks.append(_contrast(lab, boxes))

    if mirrored is not None:
        if mirrored.parse_error or not mirrored.boxes:
            j = 0.0
        else:
            back = [mirror(_clip(b)) for b in mirrored.boxes]
            j = iou(union_box(boxes), union_box(back))
        if j < STABLE_FAIL:
            return reject(
                Check(
                    "stable",
                    False,
                    hard=True,
                    evidence=True,
                    value=round(j, 3),
                    detail=f"mirrored image gives another box (IoU {j:.2f})",
                )
            )
        checks.append(
            Check(
                "stable",
                j >= STABLE_PASS,
                hard=False,
                evidence=True,
                value=round(j, 3),
                detail="" if j >= STABLE_PASS else f"mirrored IoU {j:.2f}",
            )
        )

    supported = any(c.evidence and c.passed for c in checks)
    doubted = any(c.evidence and c.passed is False for c in checks)  # info checks ignored
    ok = supported and not doubted
    return Report(Verdict.ACCEPT if ok else Verdict.REVIEW, boxes, checks)
