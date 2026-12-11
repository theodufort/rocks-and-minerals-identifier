from PIL import Image

from mineral_id.labeling.cleanup import AUTO_TAG, clean_boxes, tag_note
from mineral_id.labeling.verify import BoxCheck, Kind, crop, decide, parse_kind

BIG = (0.1, 0.1, 0.6, 0.8)
CUBE = (0.7, 0.6, 0.75, 0.66)  # 0.3% of the image


def test_duplicate_removed_keeps_bigger():
    near = (0.11, 0.1, 0.6, 0.79)
    res = clean_boxes([near, BIG])
    assert res.boxes == [BIG]
    assert res.removed == [(near, "duplicate")]


def test_tiny_next_to_big_removed():
    res = clean_boxes([BIG, CUBE])
    assert res.boxes == [BIG]
    assert res.removed == [(CUBE, "tiny")]


def test_tiny_alone_or_among_small_kept():
    assert clean_boxes([CUBE]).boxes == [CUBE]
    other = (0.1, 0.1, 0.15, 0.17)  # tiny too: no box is 10x bigger
    assert not clean_boxes([CUBE, other]).changed


def test_separate_specimens_untouched():
    boxes = [(0.0, 0.0, 0.3, 0.3), (0.35, 0.0, 0.65, 0.3), (0.7, 0.0, 1.0, 0.3), (0, 0.5, 0.3, 0.8)]
    assert not clean_boxes(boxes).changed


def test_tag_note_once():
    note = tag_note("", AUTO_TAG, "removed 1 box(es): tiny")
    assert note == "[auto] removed 1 box(es): tiny"
    assert tag_note(note, AUTO_TAG, "removed 1 box(es): tiny") == note
    assert tag_note("mine", AUTO_TAG, "x") == "mine\n[auto] x"


def test_parse_kind():
    assert parse_kind('{"kind": "scale"}') is Kind.SCALE
    assert parse_kind('```json\n{"kind": " Specimen "}\n```') is Kind.SPECIMEN
    assert parse_kind('{"kind": "dinosaur"}') is None
    assert parse_kind("a scale cube") is None


def test_stable_kind_needs_mirror_agreement():
    assert BoxCheck(BIG, Kind.SPECIMEN).stable_kind is Kind.SPECIMEN
    assert BoxCheck(CUBE, Kind.SCALE, Kind.SCALE).stable_kind is Kind.SCALE
    assert BoxCheck(CUBE, Kind.SCALE, Kind.SPECIMEN).stable_kind is None
    assert BoxCheck(CUBE, None, None).stable_kind is None


def test_decide_removes_only_stable_cubes_and_labels():
    d = decide([BoxCheck(BIG, Kind.SPECIMEN), BoxCheck(CUBE, Kind.SCALE, Kind.SCALE)])
    assert d.keep == [BIG] and d.removed == [(CUBE, "scale")] and not d.flags

    d = decide([BoxCheck(BIG, Kind.SPECIMEN), BoxCheck(CUBE, Kind.SCALE, Kind.SPECIMEN)])
    assert d.keep == [BIG, CUBE] and d.flags == ["model unsure about a box"]

    d = decide([BoxCheck(BIG, Kind.CONTAINER, Kind.CONTAINER)])
    assert d.keep == [BIG] and d.flags == ["box looks like container"]


def test_decide_flags_when_nothing_left():
    d = decide([BoxCheck(CUBE, Kind.LABEL, Kind.LABEL)])
    assert d.keep == [] and d.flags == ["all boxes removed (whole image is used)"]


def test_crop_pads_and_scales():
    im = Image.new("RGB", (1000, 500))
    c = crop(im, (0.5, 0.5, 0.52, 0.54))  # 20x20 px -> upscaled to the minimum side
    assert max(c.size) == 224
    c = crop(im, (0.0, 0.0, 1.0, 1.0))
    assert max(c.size) == 448
