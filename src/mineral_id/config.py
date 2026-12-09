"""Project paths and environment settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_DATASET_REPO = "tedqc/mineral-dataset"


def _find_project_root() -> Path:
    """Walk up from the CWD looking for pyproject.toml; fall back to the CWD."""
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return cwd


@dataclass(frozen=True)
class Settings:
    root: Path
    hf_token: str | None
    dataset_repo: str

    @property
    def data_dir(self) -> Path:
        """Everything under here is git-ignored."""
        return self.root / "data"

    @property
    def hf_cache_dir(self) -> Path:
        return self.data_dir / "hf-cache"

    @property
    def build_dir(self) -> Path:
        """Intermediate datasets produced by `mineral-id data build`."""
        return self.data_dir / "build"

    @property
    def review_db(self) -> Path:
        return self.data_dir / "review" / "annotations.db"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"


@cache
def get_settings() -> Settings:
    root = _find_project_root()
    load_dotenv(root / ".env")
    token = (
        os.getenv("HF_TOKEN")
        or os.getenv("HUGGING_FACE_HUB_TOKEN")
        or os.getenv("HUGGINGFACE_TOKEN")
        or None
    )
    if token:
        # datasets / huggingface_hub read this variable directly.
        os.environ.setdefault("HF_TOKEN", token)
    return Settings(
        root=root,
        hf_token=token,
        dataset_repo=os.getenv("MINERAL_DATASET_REPO", DEFAULT_DATASET_REPO),
    )
