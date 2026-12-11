from __future__ import annotations

import io
import json

import httpx
import numpy as np
import pytest
from PIL import Image

from mineral_id.labeling import propose_boxes
from mineral_id.labeling.checks import Verdict, check_answer
from mineral_id.labeling.vlm import Coords, VlmAnswer, VlmClient, VlmConfig, parse_reply

SPECIMEN = (0.3, 0.25, 0.7, 0.75)  # where the fake rock is, normalised


def _studio_photo(size: int = 400) -> Image.Image:
    """A textured 'rock' on a plain dark background."""
    rng = np.random.default_rng(0)
    a = np.full((size, size, 3), 20, dtype=np.uint8)
    x0, y0, x1, y1 = (int(v * size) for v in SPECIMEN)
    a[y0:y1, x0:x1] = rng.integers(90, 230, (y1 - y0, x1 - x0, 3), dtype=np.uint8)
    return Image.fromarray(a)


def _busy_closeup(size: int = 400) -> Image.Image:
    rng = np.random.default_rng(1)
    return Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8))


def _busy_with_object(size: int = 400) -> Image.Image:
    """Cluttered dark background (no clean border) with a bright object at 0.1..0.5."""
    rng = np.random.default_rng(2)
    a = rng.integers(0, 110, (size, size, 3), dtype=np.uint8)
    a[int(0.2 * size) : int(0.8 * size), int(0.1 * size) : int(0.5 * size)] = rng.integers(
        150, 255, (int(0.6 * size), int(0.4 * size), 3), dtype=np.uint8
    )
    return Image.fromarray(a)


def _ans(*boxes: tuple[float, float, float, float], fills: bool = False) -> VlmAnswer:
    return VlmAnswer(list(boxes), [list(b) for b in boxes], fills, [], "")


# -- parsing ---------------------------------------------------------------------------
def test_parse_fenced_json_and_coords() -> None:
    text = 'Sure!\n```json\n{"specimens": [{"box": [120, 100, 280, 300], "what": "rock"}]}\n```'
    a = parse_reply(text, Coords.PIXEL, (400, 400))
    assert a.parse_error is None
    assert a.boxes == [(0.3, 0.25, 0.7, 0.75)]
    b = parse_reply('{"specimens": [{"box": [300, 250, 700, 750]}]}', Coords.NORM1000, (9, 9))
    assert b.boxes == [(0.3, 0.25, 0.7, 0.75)]


def test_parse_shapes_seen_in_the_wild() -> None:
    mixed = '[{"box": [300, 250, 700, 750], "what": "rock"}, {"fills_frame": false}]'
    a = parse_reply(mixed, Coords.NORM1000, (1, 1))
    assert a.parse_error is None and a.boxes == [(0.3, 0.25, 0.7, 0.75)]
    single = parse_reply('{"box": [300, 250, 700, 750], "what": "rock"}', Coords.NORM1000, (1, 1))
    assert single.boxes == [(0.3, 0.25, 0.7, 0.75)]
    qwen = parse_reply('[{"bbox_2d": [300, 250, 700, 750], "label": "x"}]', Coords.NORM1000, (1, 1))
    assert qwen.boxes == [(0.3, 0.25, 0.7, 0.75)]


def test_parse_garbage() -> None:
    assert parse_reply("I cannot see a mineral.", Coords.NORM, (1, 1)).parse_error
    assert parse_reply('{"specimens": [{"box": [1, 2]}]}', Coords.NORM, (1, 1)).parse_error


# -- checks ----------------------------------------------------------------------------
def test_correct_box_accepted() -> None:
    r = check_answer(_studio_photo(), _ans((0.29, 0.24, 0.71, 0.76)))
    assert r.verdict is Verdict.ACCEPT, r.reasons
    assert {c.name for c in r.checks if c.passed} >= {"covers", "agrees", "on_specimen"}


@pytest.mark.parametrize(
    ("box", "check"),
    [
        ((0.0, 0.0, 0.35, 0.35), "on_specimen"),  # mostly background, a sliver of rock
        ((0.3, 0.25, 0.4, 0.35), "covers"),  # a small piece of the rock
        ((0.2, 0.2, 1.4, 0.9), "in_frame"),  # wrong coordinate convention
        ((0.5, 0.5, 0.51, 0.51), "geometry"),  # degenerate
    ],
)
def test_bad_boxes_rejected(box: tuple[float, float, float, float], check: str) -> None:
    r = check_answer(_studio_photo(), _ans(box))
    assert r.verdict is Verdict.REJECT
    assert r.checks[-1].name == check


def test_flat_box_rejected_on_busy_image() -> None:
    a = np.asarray(_busy_closeup()).copy()
    a[:100, :100] = 128  # a flat patch
    r = check_answer(Image.fromarray(a), _ans((0.0, 0.0, 0.25, 0.25)))
    assert r.verdict is Verdict.REJECT
    assert r.checks[-1].name == "texture"


def test_busy_image_needs_review_without_stability() -> None:
    r = check_answer(_busy_closeup(), _ans((0.2, 0.2, 0.8, 0.8)))
    assert r.verdict is Verdict.REVIEW  # nothing independent backs the box


def test_stability() -> None:
    box = (0.1, 0.2, 0.5, 0.8)
    stable = _ans((0.5, 0.2, 0.9, 0.8))  # same box, seen in the mirrored image
    moved = _ans((0.1, 0.2, 0.5, 0.8))  # did not follow the flip
    im = _busy_with_object()
    assert check_answer(im, _ans(box)).verdict is Verdict.REVIEW  # no evidence yet
    assert check_answer(im, _ans(box), mirrored=stable).verdict is Verdict.ACCEPT
    assert check_answer(im, _ans(box), mirrored=moved).verdict is Verdict.REJECT


def test_fills_frame() -> None:
    assert check_answer(_busy_closeup(), _ans(fills=True)).verdict is Verdict.ACCEPT
    # A whole-image box means the same as "fills the frame".
    full = check_answer(_busy_closeup(), _ans((0.0, 0.0, 1.0, 0.98)))
    assert full.verdict is Verdict.ACCEPT and full.boxes == []
    # The model calls a small isolated specimen a close-up: a person should look.
    assert check_answer(_studio_photo(), _ans(fills=True)).verdict is Verdict.REVIEW
    assert check_answer(_studio_photo(), _ans()).verdict is Verdict.REJECT


# -- client against a fake server --------------------------------------------------------
def test_client_round_trip() -> None:
    seen: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body)
        assert req.headers["authorization"] == "Bearer k"
        assert body["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/")
        reply = {"specimens": [{"box": [0.29, 0.24, 0.71, 0.76], "what": "rock"}]}
        if len(seen) == 2:  # mirrored request
            reply = {"specimens": [{"box": [0.29, 0.24, 0.71, 0.76]}]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})

    client = VlmClient(VlmConfig(base_url="http://fake/v1", model="m", api_key="k"))
    client._http = httpx.Client(
        base_url="http://fake/v1",
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer k"},
    )
    buf = io.BytesIO()
    _studio_photo().save(buf, "JPEG")
    p = propose_boxes(client, buf.getvalue(), stability=True)
    assert len(seen) == 2 and seen[0]["temperature"] == 0
    assert p.report.verdict is Verdict.ACCEPT, p.report.reasons
