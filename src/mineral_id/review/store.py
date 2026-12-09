"""SQLite store for label reviews and bounding boxes.

Rows are keyed by their index in the dataset's `train` split. The dataset revision the
annotations were made against is kept in the `meta` table so a re-uploaded (reordered)
dataset is detected instead of silently mixing annotations up.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path


class Status(StrEnum):
    UNREVIEWED = "unreviewed"
    APPROVED = "approved"
    REJECTED = "rejected"  # image is unusable (not a mineral, duplicate, junk...)
    UNSURE = "unsure"


# A box is (x0, y0, x1, y1), each normalised to [0, 1] relative to image width/height.
Box = tuple[float, float, float, float]


@dataclass
class Annotation:
    idx: int
    status: Status = Status.UNREVIEWED
    label: str | None = None  # corrected label; None means "keep the dataset label"
    boxes: list[Box] = field(default_factory=list)
    note: str = ""
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "idx": self.idx,
            "status": self.status.value,
            "label": self.label,
            "boxes": [list(b) for b in self.boxes],
            "note": self.note,
            "updated_at": self.updated_at,
        }


def clean_box(box: list[float] | tuple[float, ...]) -> Box:
    if len(box) != 4:
        raise ValueError("a box needs 4 numbers: x0, y0, x1, y1")
    x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in box)
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    if x1 - x0 < 1e-3 or y1 - y0 < 1e-3:
        raise ValueError("box is empty")
    return (round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5))


_SCHEMA = """
CREATE TABLE IF NOT EXISTS annotations (
    idx        INTEGER PRIMARY KEY,
    status     TEXT    NOT NULL DEFAULT 'unreviewed',
    label      TEXT,
    boxes      TEXT    NOT NULL DEFAULT '[]',
    note       TEXT    NOT NULL DEFAULT '',
    updated_at REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS annotations_status ON annotations(status);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class ReviewStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    # -- meta -------------------------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row[0])

    def set_meta(self, key: str, value: str) -> None:
        with self._tx() as c:
            c.execute(
                "INSERT INTO meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def bind_dataset(self, repo: str, revision: str, num_rows: int) -> None:
        """Record which dataset this store annotates; refuse a different one."""
        bound = self.get_meta("dataset")
        current = json.dumps({"repo": repo, "revision": revision, "num_rows": num_rows})
        if bound is None or not self.count():
            self.set_meta("dataset", current)
            return
        prev = json.loads(bound)
        if prev["repo"] != repo or prev["num_rows"] != num_rows:
            raise RuntimeError(
                f"{self.path} holds annotations for {prev['repo']} ({prev['num_rows']} rows) "
                f"but the loaded dataset is {repo} ({num_rows} rows). "
                "Use another --db or the matching dataset revision."
            )
        if prev["revision"] != revision:
            # Same shape, new commit: usually fine (README edits), but tell the user.
            self.set_meta("previous_revision", prev["revision"])
            self.set_meta("dataset", current)

    # -- annotations ----------------------------------------------------------------
    @staticmethod
    def _row_to_annotation(row: tuple[int, str, str | None, str, str, float]) -> Annotation:
        idx, status, label, boxes, note, updated_at = row
        return Annotation(
            idx=idx,
            status=Status(status),
            label=label,
            boxes=[tuple(b) for b in json.loads(boxes)],  # type: ignore[misc]
            note=note,
            updated_at=updated_at,
        )

    def get(self, idx: int) -> Annotation:
        row = self._conn.execute(
            "SELECT idx, status, label, boxes, note, updated_at FROM annotations WHERE idx = ?",
            (idx,),
        ).fetchone()
        return Annotation(idx=idx) if row is None else self._row_to_annotation(row)

    def all(self) -> dict[int, Annotation]:
        rows = self._conn.execute(
            "SELECT idx, status, label, boxes, note, updated_at FROM annotations"
        ).fetchall()
        return {r[0]: self._row_to_annotation(r) for r in rows}

    def put(self, ann: Annotation) -> Annotation:
        ann.updated_at = time.time()
        label = ann.label.strip().lower() if ann.label else None
        ann.label = label or None
        with self._tx() as c:
            c.execute(
                "INSERT INTO annotations(idx, status, label, boxes, note, updated_at) "
                "VALUES(?, ?, ?, ?, ?, ?) ON CONFLICT(idx) DO UPDATE SET "
                "status = excluded.status, label = excluded.label, boxes = excluded.boxes, "
                "note = excluded.note, updated_at = excluded.updated_at",
                (
                    ann.idx,
                    ann.status.value,
                    ann.label,
                    json.dumps([list(b) for b in ann.boxes]),
                    ann.note,
                    ann.updated_at,
                ),
            )
        return ann

    def put_many_status(self, indices: list[int], status: Status) -> int:
        now = time.time()
        with self._tx() as c:
            c.executemany(
                "INSERT INTO annotations(idx, status, updated_at) VALUES(?, ?, ?) "
                "ON CONFLICT(idx) DO UPDATE SET status = excluded.status, "
                "updated_at = excluded.updated_at",
                [(i, status.value, now) for i in indices],
            )
        return len(indices)

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0])

    def status_counts(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT status, COUNT(*) FROM annotations GROUP BY status"
        ).fetchall()
        return {str(s): int(n) for s, n in rows}
