"""Classical foreground segmentation for specimen photos on a plain background.

No learning, fully deterministic: the image border is taken as the background colour model
(in CIE Lab), pixels far from it are foreground. Only meaningful when the border is fairly
uniform (studio shots on black/white/grey); for busy close-ups it reports why it gave up.

Used both as an independent box detector and as evidence for checking model boxes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from mineral_id.review.store import Box

WORK_SIZE = 256  # segmentation runs on a thumbnail this big
BORDER_PX = 4
BORDER_BUSY_P75 = 12.0  # Lab distance: 75th percentile of border deviation above this = busy
FG_DIST = 18.0  # Lab distance from background that counts as foreground


def _srgb_to_lab(a: np.ndarray) -> np.ndarray:
    a = a / 255.0
    a = np.where(a > 0.04045, ((a + 0.055) / 1.055) ** 2.4, a / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = a @ m.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack(
        [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1
    )


@dataclass
class Foreground:
    mask: np.ndarray | None  # bool HxW on the work-size thumbnail; None when unusable
    reason: str  # "ok", "busy-border" or "empty"
    sat: np.ndarray | None = None  # HSV saturation 0..255, same shape, for cube filtering

    @property
    def ok(self) -> bool:
        return self.mask is not None


def segment(im: Image.Image) -> Foreground:
    im = im.convert("RGB")
    im.thumbnail((WORK_SIZE, WORK_SIZE))
    lab = _srgb_to_lab(np.asarray(im).astype(float))
    b = BORDER_PX
    border = np.concatenate(
        [x.reshape(-1, 3) for x in (lab[:b], lab[-b:], lab[:, :b], lab[:, -b:])]
    )
    med = np.median(border, 0)
    if np.percentile(np.linalg.norm(border - med, axis=1), 75) > BORDER_BUSY_P75:
        return Foreground(None, "busy-border")
    # Per-row model from the side strips copes with vertical background gradients.
    row_bg = np.median(np.concatenate([lab[:, :b], lab[:, -b:]], 1), 1)
    dist = np.minimum(
        np.linalg.norm(lab - med, axis=2), np.linalg.norm(lab - row_bg[:, None, :], axis=2)
    )
    fg = ndi.binary_opening(dist > FG_DIST, iterations=2)
    fg = ndi.binary_fill_holes(ndi.binary_closing(fg, iterations=3))
    if not fg.any():
        return Foreground(None, "empty")
    sat = np.asarray(im.convert("HSV"))[..., 1].astype(float)
    return Foreground(fg, "ok", sat)


def specimen_mask(fg: Foreground) -> np.ndarray | None:
    """Foreground without small specks and grey reference cubes (same rules as the box
    cleanup): components < 1.5% of the image or < 5% of the largest are dropped, and so
    are small, square, unsaturated, solid blobs."""
    if fg.mask is None or fg.sat is None:
        return None
    labels, n = ndi.label(fg.mask)
    if n == 0:
        return None
    h, w = fg.mask.shape
    sizes = ndi.sum(fg.mask, labels, range(1, n + 1))
    big = float(sizes.max())
    keep = np.zeros(n + 1, dtype=bool)
    for k, sl in enumerate(ndi.find_objects(labels), start=1):
        s = float(sizes[k - 1])
        if sl is None or s < 0.015 * h * w or s < 0.05 * big:
            continue
        bh, bw = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        comp = labels[sl] == k
        cubeish = (
            s < 0.3 * big
            and 0.6 < bw / bh < 1.67
            and fg.sat[sl][comp].mean() < 45
            and s / (bw * bh) > 0.7
        )
        keep[k] = not cubeish
    out = keep[labels]
    return out if out.any() else None


def mask_box(mask: np.ndarray, pad_px: int = 2) -> Box:
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    return (
        max(0.0, (x0 - pad_px) / w),
        max(0.0, (y0 - pad_px) / h),
        min(1.0, (x1 + pad_px) / w),
        min(1.0, (y1 + pad_px) / h),
    )


def classical_box(im: Image.Image) -> tuple[Box | None, str]:
    """One union box around the specimen(s), or (None, why not)."""
    fg = segment(im)
    if not fg.ok:
        return None, fg.reason
    mask = specimen_mask(fg)
    if mask is None:
        return None, "none-kept"
    h, w = mask.shape
    box = mask_box(mask)
    area = (box[2] - box[0]) * (box[3] - box[1])
    if area > 0.85:
        return None, "fills-frame"
    if area < 0.02:
        return None, "tiny"
    edges = (box[0] <= 1 / w) + (box[1] <= 1 / h) + (box[2] >= 1 - 1 / w) + (box[3] >= 1 - 1 / h)
    if edges >= 3:
        return None, "touches-edges"
    return box, "ok"
