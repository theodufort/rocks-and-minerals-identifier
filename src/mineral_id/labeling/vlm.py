"""Ask a vision-language model behind any OpenAI-compatible server for specimen boxes.

Works with vLLM, llama.cpp server, Ollama (`/v1`), LM Studio, TGI, OpenRouter, OpenAI…:
anything that serves `POST {base_url}/chat/completions` with image_url content parts.

Configure with environment variables (or .env) or the CLI flags of `review vlm-boxes`:

    VLM_BASE_URL=http://localhost:8000/v1
    VLM_API_KEY=sk-...            # optional for local servers
    VLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct
    VLM_COORDS=pixel              # how the model writes coordinates, see Coords
    VLM_EXTRA_BODY={"chat_template_kwargs": {"enable_thinking": false}}  # optional
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import httpx
from PIL import Image, ImageOps

from mineral_id.review.store import Box


class Coords(StrEnum):
    """Coordinate convention of the model's answer. Get this right: a wrong convention is
    the most common source of "hallucinated" boxes (they land in the wrong place)."""

    NORM = "norm"  # 0..1 fractions (we ask for this unless told otherwise)
    NORM1000 = "norm1000"  # 0..1000 integers (Qwen2-VL / Qwen3-VL, InternVL, CogVLM…)
    PIXEL = "pixel"  # pixels of the image we sent (Qwen2.5-VL, many grounding models)


_COORD_TEXT = {
    Coords.NORM: "as fractions of the image width/height between 0 and 1",
    Coords.NORM1000: "as integers from 0 to 1000 relative to the image width/height",
    Coords.PIXEL: "in pixels of this {w}x{h} image",
}

PROMPT = """You are labelling a photo of a mineral specimen for an object-detection dataset.

Return a bounding box around each separate mineral specimen (the rock or crystal itself).
Do NOT box: labels, text, scale cubes or rulers, coins, hands, stands, boxes or vials,
the background, or reflections. If one specimen is in several touching pieces, use one box.
If many small crystals sit on one matrix, box the whole group once. Use at most 6 boxes.
If the specimen fills or is cropped by the frame (a close-up), return no boxes and set
"fills_frame" to true.

Write coordinates [x0, y0, x1, y1] (left, top, right, bottom) {coord_text}.

Answer with JSON only, no other text:
{{"specimens": [{{"box": [x0, y0, x1, y1], "what": "<3-6 words>"}}], "fills_frame": false}}"""


@dataclass
class VlmConfig:
    base_url: str
    model: str
    api_key: str | None = None
    coords: Coords = Coords.NORM
    max_side: int = 1024  # longest side of the image we send
    timeout: float = 120.0
    json_mode: bool = False  # send response_format=json_object (not every server has it)
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides: Any) -> VlmConfig:
        vals: dict[str, Any] = {
            "base_url": os.getenv("VLM_BASE_URL", ""),
            "model": os.getenv("VLM_MODEL", ""),
            "api_key": os.getenv("VLM_API_KEY") or None,
            "coords": Coords(os.getenv("VLM_COORDS", Coords.NORM.value)),
            "extra_body": json.loads(os.getenv("VLM_EXTRA_BODY") or "{}"),
        }
        vals.update({k: v for k, v in overrides.items() if v is not None})
        if not vals["base_url"] or not vals["model"]:
            raise ValueError("set VLM_BASE_URL and VLM_MODEL (or pass --base-url / --model)")
        vals["coords"] = Coords(vals["coords"])
        return cls(**vals)


@dataclass
class VlmAnswer:
    boxes: list[Box]  # normalised to 0..1, NOT yet validated (see checks.py)
    raw_boxes: list[list[float]]  # numbers exactly as the model wrote them
    fills_frame: bool
    descriptions: list[str]
    text: str  # the raw reply, for the log
    parse_error: str | None = None


def prepare_image(data: bytes, max_side: int) -> Image.Image:
    """Decode, apply EXIF rotation (boxes are relative to what a viewer sees), downscale."""
    with Image.open(io.BytesIO(data)) as src:
        im = ImageOps.exif_transpose(src).convert("RGB")
    im.thumbnail((max_side, max_side))
    return im


def _data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def _extract_json(text: str) -> Any:
    """Parse the first JSON value in `text`, tolerating code fences and chatter."""
    m = _FENCE.search(text)
    candidates = [m.group(1)] if m else []
    candidates.append(text)
    for raw_cand in candidates:
        cand = raw_cand.strip()
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
        for opener in "{[":
            start = cand.find(opener)
            if start < 0:
                continue
            try:
                return json.JSONDecoder().raw_decode(cand[start:])[0]
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON object in the reply")


def _to_norm(nums: list[float], coords: Coords, w: int, h: int) -> Box:
    x0, y0, x1, y1 = nums
    if coords is Coords.NORM1000:
        return (x0 / 1000, y0 / 1000, x1 / 1000, y1 / 1000)
    if coords is Coords.PIXEL:
        return (x0 / w, y0 / h, x1 / w, y1 / h)
    return (x0, y0, x1, y1)


def _box_of(spec: dict[str, Any]) -> Any:
    return spec.get("box") or spec.get("bbox") or spec.get("bbox_2d")


def parse_reply(text: str, coords: Coords, size: tuple[int, int]) -> VlmAnswer:
    w, h = size
    try:
        obj = _extract_json(text)
    except ValueError as exc:
        return VlmAnswer([], [], False, [], text, parse_error=str(exc))
    # Accept the shapes models actually produce: {"specimens": [...]}, a bare list of
    # specimens, or a single {"box": ...} object; a {"fills_frame": ...} entry may be
    # mixed into the list.
    if isinstance(obj, dict) and _box_of(obj) is not None:
        obj = [obj]
    if isinstance(obj, list):
        obj = {"specimens": obj}
    if not isinstance(obj, dict):
        return VlmAnswer([], [], False, [], text, parse_error="reply is not a JSON object")
    specs = obj.get("specimens") or obj.get("boxes") or []
    fills = bool(obj.get("fills_frame", False))
    raw: list[list[float]] = []
    descs: list[str] = []
    for spec in specs if isinstance(specs, list) else []:
        if isinstance(spec, dict) and _box_of(spec) is None and "fills_frame" in spec:
            fills = fills or bool(spec["fills_frame"])
            continue
        box = _box_of(spec) if isinstance(spec, dict) else spec
        try:
            nums = [float(v) for v in box or ()]
        except (TypeError, ValueError):
            return VlmAnswer([], raw, False, descs, text, parse_error=f"bad box {box!r}")
        if len(nums) != 4 or not all(math.isfinite(v) for v in nums):
            return VlmAnswer([], raw, False, descs, text, parse_error=f"bad box {box!r}")
        raw.append(nums)
        descs.append(str(spec.get("what", "")) if isinstance(spec, dict) else "")
    boxes = [_to_norm(n, coords, w, h) for n in raw]
    return VlmAnswer(boxes, raw, fills, descs, text)


class VlmClient:
    def __init__(self, cfg: VlmConfig) -> None:
        self.cfg = cfg
        headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
        self._http = httpx.Client(
            base_url=cfg.base_url.rstrip("/"), headers=headers, timeout=cfg.timeout
        )

    def close(self) -> None:
        self._http.close()

    def ask(self, im: Image.Image) -> VlmAnswer:
        """Ask for specimen boxes on `im` as sent."""
        w, h = im.size
        prompt = PROMPT.format(coord_text=_COORD_TEXT[self.cfg.coords].format(w=w, h=h))
        return parse_reply(self.chat(im, prompt, max_tokens=1024), self.cfg.coords, (w, h))

    def chat(self, im: Image.Image, prompt: str, *, max_tokens: int = 256) -> str:
        """One deterministic request (temperature 0, fixed seed): image + prompt -> text."""
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "temperature": 0,
            "seed": 0,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": _data_url(im)}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            **self.cfg.extra_body,
        }
        if self.cfg.json_mode:
            body["response_format"] = {"type": "json_object"}
        resp = self._http.post("/chat/completions", json=body)
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"].get("content") or "")
