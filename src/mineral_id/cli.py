"""Command line entry point: `uv run mineral-id --help`."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from mineral_id.config import get_settings

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
data_app = typer.Typer(no_args_is_help=True, help="Download, inspect, build and push the dataset.")
review_app = typer.Typer(no_args_is_help=True, help="Label review UI and annotation tools.")
app.add_typer(data_app, name="data")
app.add_typer(review_app, name="review")
console = Console()

RevisionOpt = Annotated[
    str | None, typer.Option(help="Dataset branch, tag or commit (default: main).")
]


# ------------------------------------------------------------------------------ data
@data_app.command("download")
def data_download(revision: RevisionOpt = None) -> None:
    """Download the dataset from the Hub into data/hf-cache (git-ignored)."""
    from mineral_id.data.hub import load_train_split

    ds, sha = load_train_split(revision=revision)
    console.print(f"[green]ok[/] {get_settings().dataset_repo}@{sha[:8]}: {len(ds):,} rows")
    console.print(ds.features)


@data_app.command("stats")
def data_stats(
    revision: RevisionOpt = None,
    top: Annotated[int, typer.Option(help="How many classes to list.")] = 30,
) -> None:
    """Label distribution and suspicious labels (replaces analysis/analyze.ipynb)."""
    from mineral_id.data.hub import load_train_split
    from mineral_id.data.labels import is_suspicious_label, normalize_label

    ds, sha = load_train_split(revision=revision)
    labels = [normalize_label(x) for x in ds["label"]]
    counts = Counter(labels)
    values = list(counts.values())

    console.print(f"[bold]{get_settings().dataset_repo}@{sha[:8]}[/]")
    console.print(f"rows: {len(labels):,}   classes: {len(counts):,}")
    console.print(
        f"per class: min {min(values)}, max {max(values)}, "
        f"mean {statistics.mean(values):.2f}, median {statistics.median(values)}"
    )
    for n in (1, 2, 5, 10, 20, 50):
        kept = [c for c in values if c >= n]
        console.print(f"  classes with >= {n:>2} images: {len(kept):>5,}  ({sum(kept):,} rows)")

    table = Table("label", "count", title=f"Top {top} classes")
    for lab, c in counts.most_common(top):
        table.add_row(lab, str(c))
    console.print(table)

    bad = {lab: c for lab, c in counts.items() if is_suspicious_label(lab)}
    if bad:
        console.print(
            f"[yellow]{len(bad)} suspicious labels covering {sum(bad.values()):,} rows "
            "(numeric ids leaked from a ClassLabel, or empty):[/]"
        )
        console.print(", ".join(f"{k!r}x{v}" for k, v in sorted(bad.items(), key=lambda x: -x[1])))


@data_app.command("build")
def data_build(
    out: Annotated[
        Path | None, typer.Option(help="Output dir (default data/build/combined).")
    ] = None,
) -> None:
    """Rebuild the combined dataset from the upstream Hub datasets (with boxes)."""
    from mineral_id.data.sources import build_combined

    s = get_settings()
    out = out or s.build_dir / "combined"
    dd = build_combined(s)
    dd.save_to_disk(str(out))
    console.print(f"[green]saved[/] {len(dd['train']):,} rows -> {out}")


@data_app.command("push")
def data_push(
    path: Annotated[Path, typer.Argument(help="A dataset saved with save_to_disk.")],
    repo: Annotated[
        str | None, typer.Option(help="Target repo (default: MINERAL_DATASET_REPO).")
    ] = None,
    branch: Annotated[str | None, typer.Option(help="Push to this branch instead of main.")] = None,
    public: Annotated[bool, typer.Option(help="Create the repo as public.")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the confirmation.")] = False,
) -> None:
    """Upload a locally built dataset to the Hub."""
    from datasets import load_from_disk

    from mineral_id.data.hub import push_dataset

    repo = repo or get_settings().dataset_repo
    ds = load_from_disk(str(path))
    target = f"{repo}@{branch or 'main'}"
    if not yes:
        typer.confirm(f"Upload {path} to {target}?", abort=True)
    push_dataset(ds, repo, private=not public, branch=branch, message=f"Upload {path.name}")
    console.print(f"[green]pushed[/] -> https://huggingface.co/datasets/{repo}")


@data_app.command("export-reviewed")
def data_export_reviewed(
    out: Annotated[
        Path | None, typer.Option(help="Output dir (default data/build/reviewed).")
    ] = None,
    revision: RevisionOpt = None,
    approved_only: Annotated[bool, typer.Option(help="Keep only approved rows.")] = False,
) -> None:
    """Write a corrected copy of the dataset: rejected rows removed, label fixes and boxes
    applied, plus a `review_status` column. Push it afterwards with `data push`."""
    from datasets import Dataset, Features, List, Value

    from mineral_id.data.hub import load_train_split
    from mineral_id.data.prepare import collect_rows, dataset_boxes
    from mineral_id.review.store import ReviewStore, Status

    s = get_settings()
    ds, sha = load_train_split(s, revision=revision)
    store = ReviewStore(s.review_db)
    anns = store.all()
    rows = collect_rows(
        ds["label"],
        anns,
        base_boxes=dataset_boxes(ds),
        drop_suspicious=False,
        approved_only=approved_only,
    )
    out_ds: Dataset = ds.select(rows.indices).select_columns(["image"])
    out_ds = out_ds.add_column("label", rows.labels)  # type: ignore[arg-type]
    out_ds = out_ds.add_column("boxes", [[list(b) for b in bx] for bx in rows.boxes])  # type: ignore[arg-type]
    statuses = [(anns[i].status if i in anns else Status.UNREVIEWED).value for i in rows.indices]
    out_ds = out_ds.add_column("review_status", statuses)  # type: ignore[arg-type]
    out_ds = out_ds.cast(
        Features(
            {
                "image": out_ds.features["image"],
                "label": Value("string"),
                "boxes": List(List(Value("float32"))),
                "review_status": Value("string"),
            }
        )
    )
    out = out or s.build_dir / "reviewed"
    out_ds.save_to_disk(str(out))
    console.print(
        f"[green]saved[/] {len(out_ds):,} rows (from {sha[:8]}; "
        f"{rows.dropped_rejected:,} rejected removed, {rows.relabelled:,} relabelled) -> {out}"
    )


# ---------------------------------------------------------------------------- review
@review_app.command("serve")
def review_serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    revision: RevisionOpt = None,
    db: Annotated[
        Path | None, typer.Option(help="SQLite file (default data/review/annotations.db).")
    ] = None,
    limit: Annotated[int | None, typer.Option(help="Only load the first N rows.")] = None,
) -> None:
    """Start the label review / box drawing UI."""
    import uvicorn

    from mineral_id.data.hub import load_train_split
    from mineral_id.review.app import ReviewData, create_app
    from mineral_id.review.store import ReviewStore

    s = get_settings()
    ds, sha = load_train_split(s, revision=revision)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    store = ReviewStore(db or s.review_db)
    if not limit:
        store.bind_dataset(s.dataset_repo, sha, len(ds))
    data = ReviewData.from_dataset(ds, store)
    console.print(f"[bold]Review UI[/] for {s.dataset_repo}@{sha[:8]} ({len(ds):,} rows)")
    console.print(f"annotations: {store.path}")
    console.print(f"open [link]http://{host}:{port}[/link]")
    uvicorn.run(create_app(data), host=host, port=port, log_level="warning")


@review_app.command("import-boxes")
def review_import_boxes(
    revision: RevisionOpt = None,
    overwrite: Annotated[bool, typer.Option(help="Replace boxes already drawn in review.")] = False,
) -> None:
    """Pre-fill boxes from Nech-C/mineralimage5K-98's auto-detected `mineral_boxes`.

    Rows are matched by image hash, so order changes in the dataset do not matter.
    Imported boxes stay `unreviewed` until you confirm them in the UI.
    """
    from datasets import Image

    from mineral_id.data.hub import load_train_split
    from mineral_id.data.sources import image_digest, upstream_boxes_by_digest
    from mineral_id.review.store import ReviewStore, clean_box

    s = get_settings()
    ds, sha = load_train_split(s, revision=revision)
    console.print("hashing upstream images…")
    by_digest = upstream_boxes_by_digest(s)
    console.print(f"  {len(by_digest):,} upstream images with boxes")
    store = ReviewStore(s.review_db)
    store.bind_dataset(s.dataset_repo, sha, len(ds))
    existing = store.all()
    raw = ds.select_columns(["image"]).cast_column("image", Image(decode=False))
    matched = written = 0
    for start in range(0, len(raw), 1000):
        cells = raw[start : start + 1000]["image"]
        for offset, cell in enumerate(cells):
            boxes = by_digest.get(image_digest(cell))
            if not boxes:
                continue
            matched += 1
            idx = start + offset
            ann = existing.get(idx) or store.get(idx)
            if ann.boxes and not overwrite:
                continue
            try:
                ann.boxes = [clean_box(b) for b in boxes]
            except ValueError:
                continue
            store.put(ann)
            written += 1
    console.print(f"[green]matched {matched:,} rows, wrote boxes for {written:,}[/]")


@review_app.command("export")
def review_export(
    out: Annotated[
        Path | None, typer.Option(help="JSONL file (default data/review/annotations.jsonl).")
    ] = None,
) -> None:
    """Dump all annotations to JSON lines (for backup or other tools)."""
    from mineral_id.review.store import ReviewStore

    s = get_settings()
    store = ReviewStore(s.review_db)
    out = out or s.review_db.with_suffix(".jsonl")
    with out.open("w", encoding="utf-8") as fh:
        for ann in store.all().values():
            fh.write(json.dumps(ann.to_dict()) + "\n")
    console.print(f"[green]wrote[/] {store.count():,} annotations -> {out}")


# ----------------------------------------------------------------------------- train
@app.command()
def train(
    model: Annotated[
        str, typer.Option(help="Any timm model name.")
    ] = "convnext_tiny.in12k_ft_in1k",
    image_size: int = 224,
    epochs: int = 30,
    batch_size: Annotated[int, typer.Option(help="Per GPU.")] = 64,
    lr: Annotated[float, typer.Option(help="Per-GPU LR; multiplied by the number of GPUs.")] = 4e-4,
    min_per_class: Annotated[int, typer.Option(help="Drop classes with fewer images.")] = 10,
    val_fraction: float = 0.1,
    num_workers: Annotated[int, typer.Option(help="Data loader workers per GPU.")] = 6,
    crop: Annotated[str, typer.Option(help="Crop to boxes: none | reviewed | all.")] = "reviewed",
    approved_only: Annotated[bool, typer.Option(help="Train only on approved rows.")] = False,
    keep_suspicious: Annotated[bool, typer.Option(help="Keep numeric/empty labels.")] = False,
    grad_accum: int = 1,
    precision: Annotated[str, typer.Option(help="bf16 | fp16 | no (GPU only).")] = "bf16",
    compile_model: Annotated[
        bool, typer.Option("--compile", help="torch.compile the model.")
    ] = False,
    limit: Annotated[
        int | None, typer.Option(help="Use only the first N rows (smoke test).")
    ] = None,
    revision: RevisionOpt = None,
    run_name: str | None = None,
    seed: int = 42,
) -> None:
    """Fine-tune a classifier. For 3 GPUs launch through accelerate (see README)."""
    from mineral_id.training.train import CropMode, TrainConfig
    from mineral_id.training.train import train as run_train

    cfg = TrainConfig(
        model=model, image_size=image_size, epochs=epochs, batch_size=batch_size, lr=lr,
        min_per_class=min_per_class, val_fraction=val_fraction, num_workers=num_workers,
        crop=CropMode(crop), approved_only=approved_only, drop_suspicious=not keep_suspicious,
        grad_accum=grad_accum, compile=compile_model, precision=precision, limit=limit,
        revision=revision,
        run_name=run_name, seed=seed,
    )  # fmt: skip
    run_train(cfg)


@app.command()
def predict(
    images: Annotated[list[Path], typer.Argument(help="Image files.")],
    checkpoint: Annotated[Path, typer.Option(help="A run's best/ or last/ directory.")],
    top_k: int = 5,
) -> None:
    """Classify images with a trained checkpoint."""
    from PIL import Image

    from mineral_id.training.predict import Predictor

    predictor = Predictor.load(checkpoint)
    for path in images:
        with Image.open(path) as im:
            preds = predictor.predict(im, top_k=top_k)
        console.print(f"[bold]{path}[/]")
        for label, p in preds:
            console.print(f"  {p:6.1%}  {label}")


if __name__ == "__main__":  # `accelerate launch -m mineral_id.cli train ...`
    app()
