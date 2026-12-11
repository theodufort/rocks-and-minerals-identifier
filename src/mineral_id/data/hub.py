"""Download / upload the mineral dataset from the Hugging Face Hub."""

from __future__ import annotations

from pathlib import Path
from typing import cast

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from huggingface_hub import HfApi

from mineral_id.config import Settings, get_settings


def resolve_revision(repo: str, revision: str | None, token: str | None) -> str:
    """Turn a branch/tag (or None = main) into a commit sha so runs are reproducible."""
    info = HfApi(token=token).dataset_info(repo, revision=revision)
    if info.sha is None:
        raise RuntimeError(f"could not resolve a revision for {repo}")
    return info.sha


def load_train_split(
    settings: Settings | None = None,
    *,
    repo: str | None = None,
    revision: str | None = None,
) -> tuple[Dataset, str]:
    """Download (first call) and load the `train` split. Returns (dataset, revision id).

    `repo` may also be a local directory written by `save_to_disk` (e.g. the output of
    `mineral-id data build`); its fingerprint is then used as the revision.
    Hub files are cached under `data/hf-cache/` which is git-ignored.
    """
    s = settings or get_settings()
    repo = repo or s.dataset_repo
    local = Path(repo)
    if local.is_dir():
        loaded = load_from_disk(str(local))
        ds = loaded["train"] if isinstance(loaded, DatasetDict) else loaded
        return ds, f"local-{ds._fingerprint}"
    sha = resolve_revision(repo, revision, s.hf_token)
    ds = load_dataset(
        repo,
        split="train",
        revision=sha,
        cache_dir=str(s.hf_cache_dir),
        token=s.hf_token,
    )
    return cast(Dataset, ds), sha


def push_dataset(
    ds: Dataset | DatasetDict,
    repo: str,
    *,
    private: bool = True,
    branch: str | None = None,
    message: str = "Update dataset",
    card: Path | None = None,
    settings: Settings | None = None,
) -> None:
    """Upload `ds`. With `card`, that file becomes the repo README first; push_to_hub then
    merges its own `dataset_info`/`configs` YAML into it, keeping the card's text."""
    s = settings or get_settings()
    if not s.hf_token:
        raise RuntimeError("HF_TOKEN is not set (put it in .env)")
    api = HfApi(token=s.hf_token)
    if branch:
        api.create_branch(repo, branch=branch, repo_type="dataset", exist_ok=True)
    if card is not None:
        api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(card),
            path_in_repo="README.md",
            repo_id=repo,
            repo_type="dataset",
            revision=branch,
            commit_message="Update dataset card",
        )
    ds.push_to_hub(
        repo,
        private=private,
        token=s.hf_token,
        revision=branch,
        max_shard_size="200MB",
        commit_message=message,
    )
