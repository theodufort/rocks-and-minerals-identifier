from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from mineral_id.data.prepare import collect_rows
from mineral_id.review.store import Annotation, ReviewStore, Status, clean_box


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ReviewStore]:
    s = ReviewStore(tmp_path / "ann.db")
    yield s
    s.close()


def test_clean_box_orders_and_clamps() -> None:
    assert clean_box([0.8, 1.2, 0.2, -0.1]) == (0.2, 0.0, 0.8, 1.0)
    with pytest.raises(ValueError, match="empty"):
        clean_box([0.5, 0.5, 0.5, 0.9])
    with pytest.raises(ValueError, match="4 numbers"):
        clean_box([0.1, 0.2])


def test_store_roundtrip(store: ReviewStore) -> None:
    assert store.get(3).status is Status.UNREVIEWED
    store.put(Annotation(idx=3, status=Status.APPROVED, label=" Pyrite ", boxes=[(0, 0, 1, 1)]))
    got = store.get(3)
    assert got.status is Status.APPROVED
    assert got.label == "pyrite"
    assert got.boxes == [(0, 0, 1, 1)]
    store.put_many_status([1, 2], Status.REJECTED)
    assert store.status_counts() == {"approved": 1, "rejected": 2}


def test_bind_dataset_detects_other_dataset(store: ReviewStore) -> None:
    store.bind_dataset("me/ds", "abc", 10)
    store.put(Annotation(idx=0, status=Status.APPROVED))
    store.bind_dataset("me/ds", "def", 10)  # new commit, same shape: accepted
    with pytest.raises(RuntimeError, match="annotations for me/ds"):
        store.bind_dataset("me/other", "x", 10)


def test_collect_rows_applies_reviews() -> None:
    labels = ["Quartz", "pyrite", "11", "gold", "gold"]
    anns = {
        1: Annotation(idx=1, status=Status.REJECTED),
        2: Annotation(idx=2, status=Status.APPROVED, label="calcite"),  # fixes a numeric label
        3: Annotation(idx=3, status=Status.APPROVED, boxes=[(0.1, 0.1, 0.5, 0.5)]),
    }
    base = [[], [], [], [(0, 0, 1, 1)], [(0.2, 0.2, 0.4, 0.4)]]
    rows = collect_rows(labels, anns, base_boxes=base)
    assert rows.indices == [0, 2, 3, 4]
    assert rows.labels == ["quartz", "calcite", "gold", "gold"]
    assert rows.boxes[2] == [(0.1, 0.1, 0.5, 0.5)]  # reviewed boxes win
    assert rows.boxes[3] == [(0.2, 0.2, 0.4, 0.4)]
    assert rows.dropped_rejected == 1
    assert rows.relabelled == 1


def test_collect_rows_drops_suspicious_and_unapproved() -> None:
    labels = ["11", "quartz", "pyrite"]
    anns = {2: Annotation(idx=2, status=Status.APPROVED)}
    assert collect_rows(labels, anns).labels == ["quartz", "pyrite"]
    approved = collect_rows(labels, anns, approved_only=True)
    assert approved.indices == [2]
    assert approved.dropped_unreviewed == 2
