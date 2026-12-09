from __future__ import annotations

import io
from pathlib import Path

import pytest
from datasets import Dataset
from fastapi.testclient import TestClient
from PIL import Image

from mineral_id.review.app import ReviewData, create_app
from mineral_id.review.store import ReviewStore


@pytest.fixture
def client(tiny_dataset: Dataset, tmp_path: Path) -> TestClient:
    store = ReviewStore(tmp_path / "ann.db")
    return TestClient(create_app(ReviewData.from_dataset(tiny_dataset, store)))


def test_summary_counts_normalised_labels(client: TestClient) -> None:
    s = client.get("/api/summary").json()
    assert s["total"] == 8
    counts = {c["label"]: c["count"] for c in s["classes"]}
    assert counts["quartz"] == 3  # "Quartz " normalised
    assert next(c for c in s["classes"] if c["label"] == "11")["suspicious"]


def test_items_filters(client: TestClient) -> None:
    r = client.get("/api/items", params={"label": "pyrite"}).json()
    assert [i["idx"] for i in r["items"]] == [2, 3, 7]
    suspect = client.get("/api/items", params={"suspect": "true"}).json()
    assert {i["label"] for i in suspect["items"]} == {"11", "gold"}  # numeric + rare
    with_boxes = client.get("/api/items", params={"boxes": "with"}).json()
    assert [i["idx"] for i in with_boxes["items"]] == [2]


def test_item_shows_dataset_boxes_as_suggestions(client: TestClient) -> None:
    item = client.get("/api/items/2").json()
    assert item["box_source"] == "suggested"
    assert item["boxes"] == [pytest.approx([0.1, 0.1, 0.6, 0.7])]


def test_save_relabel_and_boxes(client: TestClient) -> None:
    r = client.put(
        "/api/items/4",
        json={"status": "approved", "label": "Calcite", "boxes": [[0.9, 0.9, 0.1, 0.2]]},
    )
    assert r.status_code == 200
    item = client.get("/api/items/4").json()
    assert item["label"] == "calcite"
    assert item["original_label"] == "11"
    assert item["box_source"] == "review"
    assert item["boxes"] == [[0.1, 0.2, 0.9, 0.9]]
    assert client.get("/api/items", params={"label": "calcite"}).json()["total"] == 1
    assert client.get("/api/items", params={"status": "approved"}).json()["total"] == 1


def test_save_unchanged_label_is_not_an_override(client: TestClient) -> None:
    client.put("/api/items/0", json={"status": "approved", "label": "quartz"})
    item = client.get("/api/items/0").json()
    assert item["label"] == "quartz"
    assert client.get("/api/summary").json()["status_counts"] == {"approved": 1}


def test_bad_box_is_rejected(client: TestClient) -> None:
    r = client.put("/api/items/0", json={"status": "approved", "boxes": [[0.2, 0.2, 0.2, 0.2]]})
    assert r.status_code == 422


def test_bulk_status_keeps_existing_label(client: TestClient) -> None:
    client.put("/api/items/4", json={"status": "unsure", "label": "calcite"})
    client.post("/api/bulk-status", json={"indices": [4, 5], "status": "rejected"})
    assert client.get("/api/items/4").json()["label"] == "calcite"
    assert client.get("/api/summary").json()["status_counts"] == {"rejected": 2}


def test_images(client: TestClient) -> None:
    full = client.get("/api/image/1")
    assert full.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(full.content)).size == (64, 48)
    thumb = client.get("/api/image/1", params={"size": 32})
    assert max(Image.open(io.BytesIO(thumb.content)).size) == 32
    assert client.get("/api/image/99").status_code == 404


def test_index_page(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "Mineral review" in r.text
    assert client.get("/static/app.js").status_code == 200
