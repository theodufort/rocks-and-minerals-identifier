"""Automatic box labelling: a VLM proposes, deterministic checks decide.

See `vlm.py` (the OpenAI-compatible client), `checks.py` (how boxes are validated) and
`foreground.py` (the classical detector used as evidence).
"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import ImageOps

from mineral_id.labeling.checks import Report, check_answer
from mineral_id.labeling.vlm import VlmAnswer, VlmClient, prepare_image


@dataclass
class Proposal:
    answer: VlmAnswer
    mirrored: VlmAnswer | None
    report: Report


def propose_boxes(client: VlmClient, image_bytes: bytes, *, stability: bool) -> Proposal:
    """Ask the model for boxes on one image and validate them."""
    im = prepare_image(image_bytes, client.cfg.max_side)
    answer = client.ask(im)
    mirrored = None
    if stability and answer.boxes and not answer.parse_error:
        mirrored = client.ask(ImageOps.mirror(im))
    return Proposal(answer, mirrored, check_answer(im, answer, mirrored=mirrored))
