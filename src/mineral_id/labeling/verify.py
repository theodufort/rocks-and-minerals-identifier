"""Second opinion on existing boxes: ask a vision model what each *crop* shows.

Drawing a box and judging a box are different tasks. Shown only the cropped region, a model
answers a narrow question ("is this a mineral, a scale cube, a label…?") much more reliably
than it places boxes, and it does not see the rest of the photo to talk itself into an
answer. Hallucination guards, all deterministic:

* the reply must be JSON with a `kind` from a fixed list, else the box counts as `unsure`;
* a non-specimen answer is only trusted if the model gives the same kind for the mirrored
  crop (temperature 0, fixed seed: a guess tends to flip, a real cube stays a cube);
* only kinds that are unambiguous and harmless to drop (`AUTO_REMOVE`) are removed
  automatically; any other doubt raises a flag for a person.
"""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

from PIL import Image, ImageOps

from mineral_id.labeling.vlm import VlmClient, _extract_json
from mineral_id.review.store import Box


class Kind(StrEnum):
    SPECIMEN = "specimen"
    SCALE = "scale"
    LABEL = "label"
    CONTAINER = "container"
    HAND = "hand"
    STAND = "stand"
    BACKGROUND = "background"
    OTHER = "other"


# Removed without asking when the answer is stable. Scale cubes and labels are never the
# subject of a mineral photo; everything else non-specimen is flagged instead.
AUTO_REMOVE = frozenset({Kind.SCALE, Kind.LABEL})

PROMPT = """This image is a crop from a photo of a mineral specimen.
What does the crop mainly show? Pick exactly one kind:
- "specimen": a rock, mineral, crystal, gem or fossil (also if a little background shows)
- "scale": a scale cube, measuring cube, ruler, scale bar or coin
- "label": a paper label, printed or written text, or a number tag
- "container": a vial, jar, box or bag
- "hand": fingers or a hand
- "stand": a display stand, base or mount
- "background": empty background, table or cloth, nothing else
- "other": anything else

Answer with JSON only: {"kind": "<one of the kinds above>"}"""

PAD = 0.05  # crop margin, fraction of the box size
MIN_SIDE, MAX_SIDE = 224, 448


def crop(im: Image.Image, box: Box) -> Image.Image:
    w, h = im.size
    bw, bh = (box[2] - box[0]) * w, (box[3] - box[1]) * h
    x0 = max(0, int(box[0] * w - PAD * bw))
    y0 = max(0, int(box[1] * h - PAD * bh))
    x1 = min(w, int(box[2] * w + PAD * bw) + 1)
    y1 = min(h, int(box[3] * h + PAD * bh) + 1)
    c = im.crop((x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)))
    side = max(c.size)
    scale = MAX_SIDE / side if side > MAX_SIDE else (MIN_SIDE / side if side < MIN_SIDE else 1)
    if scale != 1:
        c = c.resize((max(1, round(c.width * scale)), max(1, round(c.height * scale))))
    return c


def parse_kind(text: str) -> Kind | None:
    try:
        obj = _extract_json(text)
    except ValueError:
        return None
    raw = obj.get("kind") if isinstance(obj, dict) else None
    try:
        return Kind(str(raw).strip().lower())
    except ValueError:
        return None


@dataclass
class BoxCheck:
    box: Box
    kind: Kind | None
    mirrored: Kind | None = None
    reply: str = ""

    @property
    def stable_kind(self) -> Kind | None:
        """The kind, if trusted: specimen at once, anything else only if the mirrored crop
        agrees."""
        if self.kind is Kind.SPECIMEN:
            return Kind.SPECIMEN
        if self.kind is not None and self.kind == self.mirrored:
            return self.kind
        return None


@dataclass
class Decision:
    keep: list[Box]
    removed: list[tuple[Box, str]] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def decide(checks: list[BoxCheck]) -> Decision:
    """Pure function of the answers: which boxes to keep, which to drop, what to flag."""
    d = Decision(keep=[])
    for c in checks:
        k = c.stable_kind
        if k is Kind.SPECIMEN:
            d.keep.append(c.box)
        elif k in AUTO_REMOVE:
            d.removed.append((c.box, k.value))
        else:
            d.keep.append(c.box)
            d.flags.append(f"box looks like {k.value}" if k else "model unsure about a box")
    if d.removed and not d.keep:
        d.flags.append("all boxes removed (whole image is used)")
    d.flags = sorted(set(d.flags))
    return d


def check_boxes(client: VlmClient, im: Image.Image, boxes: list[Box]) -> list[BoxCheck]:
    out = []
    for b in boxes:
        c = crop(im, b)
        reply = client.chat(c, PROMPT, max_tokens=64)
        chk = BoxCheck(b, parse_kind(reply), reply=reply)
        if chk.kind is not Kind.SPECIMEN:
            chk.mirrored = parse_kind(client.chat(ImageOps.mirror(c), PROMPT, max_tokens=64))
        out.append(chk)
    return out


def check_to_dict(c: BoxCheck) -> dict[str, Any]:
    d = asdict(c)
    d["box"] = list(c.box)
    d["kind"] = c.kind.value if c.kind else None
    d["mirrored"] = c.mirrored.value if c.mirrored else None
    return d


def check_from_dict(d: dict[str, Any]) -> BoxCheck:
    return BoxCheck(
        tuple(d["box"]),  # type: ignore[arg-type]
        Kind(d["kind"]) if d.get("kind") else None,
        Kind(d["mirrored"]) if d.get("mirrored") else None,
        d.get("reply", ""),
    )


def load_image(data: bytes) -> Image.Image:
    """Full-size, EXIF-rotated (boxes are relative to what a viewer sees)."""
    with Image.open(io.BytesIO(data)) as src:
        im = ImageOps.exif_transpose(src).convert("RGB")
    # Crops never need more than this; keeps memory and decode time down.
    im.thumbnail((2048, 2048))
    return im
