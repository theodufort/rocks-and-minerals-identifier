"""Label review web app: validate labels, reject bad images, draw mineral bounding boxes.

Run with `uv run mineral-id review` and open http://127.0.0.1:8765
"""

from __future__ import annotations

import io
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from datasets import Dataset, Image
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image as PILImage
from PIL import ImageFile, ImageOps
from pydantic import BaseModel, Field

from mineral_id.data.labels import is_suspicious_label, normalize_label
from mineral_id.data.prepare import dataset_boxes
from mineral_id.review.store import Annotation, Box, ReviewStore, Status, clean_box

ImageFile.LOAD_TRUNCATED_IMAGES = True
# Note tags written by `review clean-boxes`, `apply-verify` and `audit-sample`.
QUEUE_TAGS = {"flagged": "[flag]", "audit": "[audit]", "auto": "[auto]"}
STATIC_DIR = Path(__file__).parent / "static"


class AnnotationIn(BaseModel):
    status: Status = Status.UNREVIEWED
    label: str | None = None
    boxes: list[list[float]] = Field(default_factory=list)
    note: str = ""


class BulkStatusIn(BaseModel):
    indices: list[int]
    status: Status


@dataclass
class ReviewData:
    """In-memory view of the dataset used by the app."""

    raw: Dataset  # image column undecoded -> raw bytes
    labels: list[str]
    base_boxes: list[list[Box]] | None
    store: ReviewStore
    rare_threshold: int = 3

    @classmethod
    def from_dataset(cls, ds: Dataset, store: ReviewStore, rare_threshold: int = 3) -> ReviewData:
        labels = [normalize_label(x) for x in ds["label"]]
        raw = ds.select_columns(["image"]).cast_column("image", Image(decode=False))
        return cls(raw, labels, dataset_boxes(ds), store, rare_threshold)

    def effective(self, idx: int, ann: Annotation | None) -> str:
        return ann.label if ann is not None and ann.label else self.labels[idx]

    def boxes_for(self, idx: int, ann: Annotation | None) -> tuple[list[Box], str]:
        if ann is not None and ann.boxes:
            return list(ann.boxes), "review" if ann.status is not Status.UNREVIEWED else "suggested"
        if self.base_boxes is not None and self.base_boxes[idx]:
            return list(self.base_boxes[idx]), "suggested"
        return [], "none"

    def image_bytes(self, idx: int) -> bytes:
        cell: dict[str, Any] = self.raw[idx]["image"]
        if cell.get("bytes"):
            return cell["bytes"]
        if cell.get("path"):
            return Path(cell["path"]).read_bytes()
        raise HTTPException(404, "image has no data")


def create_app(data: ReviewData) -> FastAPI:
    app = FastAPI(title="Mineral label review")
    n = len(data.labels)

    def check_idx(idx: int) -> None:
        if not 0 <= idx < n:
            raise HTTPException(404, f"row {idx} out of range (0..{n - 1})")

    @lru_cache(maxsize=4096)
    def thumbnail(idx: int, size: int) -> bytes:
        with PILImage.open(io.BytesIO(data.image_bytes(idx))) as src:
            im = ImageOps.exif_transpose(src).convert("RGB")
            im.thumbnail((size, size))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=85)
            return buf.getvalue()

    @lru_cache(maxsize=512)
    def full_image(idx: int) -> bytes:
        # Re-encode so EXIF rotation is applied: boxes are relative to what the user sees.
        with PILImage.open(io.BytesIO(data.image_bytes(idx))) as src:
            im = ImageOps.exif_transpose(src).convert("RGB")
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=92)
            return buf.getvalue()

    @app.get("/api/summary")
    def summary() -> dict[str, Any]:
        anns = data.store.all()
        effective = [data.effective(i, anns.get(i)) for i in range(n)]
        counts = Counter(effective)
        rejected = Counter(effective[i] for i, a in anns.items() if a.status is Status.REJECTED)
        reviewed = Counter(
            effective[i] for i, a in anns.items() if a.status is not Status.UNREVIEWED
        )
        classes = [
            {
                "label": lab,
                "count": c,
                "reviewed": reviewed.get(lab, 0),
                "rejected": rejected.get(lab, 0),
                "suspicious": is_suspicious_label(lab),
            }
            for lab, c in counts.most_common()
        ]
        return {
            "total": n,
            "status_counts": data.store.status_counts(),
            "has_dataset_boxes": data.base_boxes is not None,
            "classes": classes,
        }

    @app.get("/api/items")
    def items(
        label: str | None = None,
        status: Literal["any", "unreviewed", "approved", "rejected", "unsure"] = "any",
        suspect: bool = False,
        boxes: Literal["any", "with", "without"] = "any",
        queue: Literal["any", "flagged", "audit", "auto"] = "any",
        q: str | None = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=500)] = 120,
    ) -> dict[str, Any]:
        anns = data.store.all()
        counts = Counter(data.effective(i, anns.get(i)) for i in range(n))
        needle = q.strip().lower() if q else None
        matched: list[int] = []
        for i in range(n):
            ann = anns.get(i)
            lab = data.effective(i, ann)
            st = ann.status if ann is not None else Status.UNREVIEWED
            if label is not None and lab != label:
                continue
            if needle and needle not in lab:
                continue
            if status not in ("any", st.value):
                continue
            if suspect and not (is_suspicious_label(lab) or counts[lab] < data.rare_threshold):
                continue
            if queue != "any" and (ann is None or QUEUE_TAGS[queue] not in ann.note):
                continue
            if boxes != "any":
                has = bool(data.boxes_for(i, ann)[0])
                if has != (boxes == "with"):
                    continue
            matched.append(i)
        page = matched[offset : offset + limit]
        return {
            "total": len(matched),
            "offset": offset,
            "indices": matched if len(matched) <= 20000 else None,
            "items": [
                {
                    "idx": i,
                    "label": data.effective(i, anns.get(i)),
                    "status": (anns[i].status if i in anns else Status.UNREVIEWED).value,
                }
                for i in page
            ],
        }

    @app.get("/api/items/{idx}")
    def item(idx: int) -> dict[str, Any]:
        check_idx(idx)
        ann = data.store.get(idx)
        boxes, box_source = data.boxes_for(idx, ann)
        return {
            **ann.to_dict(),
            "original_label": data.labels[idx],
            "label": data.effective(idx, ann),
            "boxes": [list(b) for b in boxes],
            "box_source": box_source,
        }

    @app.put("/api/items/{idx}")
    def save(idx: int, body: AnnotationIn) -> dict[str, Any]:
        check_idx(idx)
        try:
            boxes = [clean_box(b) for b in body.boxes]
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        label = normalize_label(body.label) if body.label else None
        if label == data.labels[idx]:
            label = None  # unchanged; keep following the dataset label
        ann = data.store.put(
            Annotation(idx=idx, status=body.status, label=label, boxes=boxes, note=body.note)
        )
        return ann.to_dict()

    @app.post("/api/bulk-status")
    def bulk_status(body: BulkStatusIn) -> dict[str, int]:
        for i in body.indices:
            check_idx(i)
        # Keep existing labels/boxes: only touch rows without an annotation or update status.
        existing = data.store.all()
        fresh = [i for i in body.indices if i not in existing]
        data.store.put_many_status(fresh, body.status)
        for i in body.indices:
            if i in existing:
                ann = existing[i]
                ann.status = body.status
                data.store.put(ann)
        return {"updated": len(body.indices)}

    @app.get("/api/image/{idx}")
    def image(idx: int, size: Annotated[int | None, Query(ge=32, le=1024)] = None) -> Response:
        check_idx(idx)
        body = thumbnail(idx, size) if size else full_image(idx)
        return Response(body, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
