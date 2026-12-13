"""Command line entry point: `uv run mineral-id --help`."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from mineral_id.config import get_settings

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
data_app = typer.Typer(no_args_is_help=True, help="Download, inspect, build and push the dataset.")
review_app = typer.Typer(no_args_is_help=True, help="Label review UI and annotation tools.")
app.add_typer(data_app, name="data")
experiments_app = typer.Typer(no_args_is_help=True, help="Experiment registry (experiments/).")
app.add_typer(review_app, name="review")
app.add_typer(experiments_app, name="experiments")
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
    card: Annotated[
        Path | None,
        typer.Option(help="Dataset card to use as README.md (default: ./dataset_card.md)."),
    ] = Path("dataset_card.md"),
) -> None:
    """Upload a locally built dataset to the Hub."""
    from datasets import load_from_disk

    from mineral_id.data.hub import push_dataset

    repo = repo or get_settings().dataset_repo
    ds = load_from_disk(str(path))
    target = f"{repo}@{branch or 'main'}"
    if not yes:
        typer.confirm(f"Upload {path} to {target}?", abort=True)
    if card is not None and not card.is_file():
        console.print(f"[yellow]no card at {card}; keeping the repo's README[/]")
        card = None
    push_dataset(
        ds, repo, private=not public, branch=branch, message=f"Upload {path.name}", card=card
    )
    console.print(f"[green]pushed[/] -> https://huggingface.co/datasets/{repo}")


def _strip_image_metadata(ds):  # type: ignore[no-untyped-def]
    """Losslessly drop EXIF/XMP/IPTC/comments from every image (see data.metadata)."""
    import os

    from datasets import Image

    from mineral_id.data.metadata import strip_metadata

    def strip(batch: dict) -> dict:  # type: ignore[type-arg]
        return {
            "image": [
                {"bytes": strip_metadata(im["bytes"]), "path": None}
                if im["bytes"] is not None
                else im
                for im in batch["image"]
            ]
        }

    ds = ds.cast_column("image", Image(decode=False))
    return ds.map(
        strip,
        batched=True,
        batch_size=200,
        num_proc=min(8, os.cpu_count() or 1),
        desc="Stripping image metadata",
    )


@data_app.command("export-reviewed")
def data_export_reviewed(
    out: Annotated[
        Path | None, typer.Option(help="Output dir (default data/build/reviewed).")
    ] = None,
    revision: RevisionOpt = None,
    approved_only: Annotated[bool, typer.Option(help="Keep only approved rows.")] = False,
    keep_metadata: Annotated[
        bool, typer.Option(help="Keep EXIF/XMP/IPTC/comments embedded in the images.")
    ] = False,
) -> None:
    """Write a corrected copy of the dataset: rejected rows removed, label fixes and boxes
    applied, plus a `review_status` column. Image metadata (EXIF, XMP, IPTC, comments) is
    stripped unless --keep-metadata. Push it afterwards with `data push`."""
    from datasets import Dataset, Features, Image, List, Value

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
    if not keep_metadata:
        out_ds = _strip_image_metadata(out_ds)
    out_ds = out_ds.add_column("label", rows.labels)  # type: ignore[arg-type]
    out_ds = out_ds.add_column("boxes", [[list(b) for b in bx] for bx in rows.boxes])  # type: ignore[arg-type]
    statuses = [(anns[i].status if i in anns else Status.UNREVIEWED).value for i in rows.indices]
    out_ds = out_ds.add_column("review_status", statuses)  # type: ignore[arg-type]
    out_ds = out_ds.cast(
        Features(
            {
                "image": Image(),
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


def _answered_rows(log_dir: Path) -> set[int]:
    """Rows answered (no request error) by an earlier vlm-boxes run that wrote to the DB."""
    done: set[int] = set()
    for old in log_dir.glob("*.jsonl"):
        for line in old.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut off by a crash
            if "error" not in rec and not rec.get("dry_run"):
                done.add(int(rec["idx"]))
    return done


@review_app.command("vlm-boxes")
def review_vlm_boxes(
    base_url: Annotated[
        str | None, typer.Option(help="OpenAI-compatible base URL, e.g. http://host:8000/v1.")
    ] = None,
    model: Annotated[str | None, typer.Option(help="Model name the server expects.")] = None,
    api_key: Annotated[str | None, typer.Option(help="API key (default VLM_API_KEY).")] = None,
    coords: Annotated[
        str | None,
        typer.Option(help="How the model writes coordinates: norm, norm1000 or pixel."),
    ] = None,
    max_side: Annotated[int, typer.Option(help="Longest side of the image sent.")] = 1024,
    json_mode: Annotated[
        bool, typer.Option(help="Send response_format=json_object (if the server supports it).")
    ] = False,
    extra_body: Annotated[
        str | None,
        typer.Option(
            help="JSON merged into each request, e.g. "
            '\'{"chat_template_kwargs": {"enable_thinking": false}}\' (default VLM_EXTRA_BODY).'
        ),
    ] = None,
    stability: Annotated[
        bool,
        typer.Option(help="Also ask about the mirrored image and require the same box (2x cost)."),
    ] = False,
    start: Annotated[int, typer.Option(help="First row index.")] = 0,
    limit: Annotated[int | None, typer.Option(help="Process at most N rows.")] = None,
    indices: Annotated[
        Path | None, typer.Option(help="JSON file with a list of row indices to process.")
    ] = None,
    missing_only: Annotated[
        bool, typer.Option(help="Skip rows that already have boxes (review or dataset).")
    ] = True,
    overwrite: Annotated[bool, typer.Option(help="Replace boxes already in review.")] = False,
    write: Annotated[
        bool, typer.Option(help="Write accepted boxes to the review DB (else dry run).")
    ] = True,
    workers: Annotated[int, typer.Option(help="Parallel requests.")] = 4,
    resume: Annotated[
        bool,
        typer.Option(help="Skip rows already answered in earlier logs (data/review/vlm/)."),
    ] = False,
    revision: RevisionOpt = None,
) -> None:
    """Draw boxes with a vision-language model behind an OpenAI-compatible server.

    Every answer goes through deterministic checks (mineral_id.labeling.checks). Only
    `accept`ed boxes are written, as `unreviewed` suggestions; `review` and `reject`
    results are only logged. The full log (raw replies + every check) goes to
    data/review/vlm/<timestamp>.jsonl.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from rich.progress import MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

    from mineral_id.data.hub import load_train_split
    from mineral_id.data.prepare import dataset_boxes
    from mineral_id.labeling import propose_boxes
    from mineral_id.labeling.checks import Verdict
    from mineral_id.labeling.vlm import VlmClient, VlmConfig
    from mineral_id.review.app import ReviewData
    from mineral_id.review.store import ReviewStore

    s = get_settings()
    cfg = VlmConfig.from_env(
        base_url=base_url,
        model=model,
        api_key=api_key,
        coords=coords,
        max_side=max_side,
        json_mode=json_mode,
        extra_body=json.loads(extra_body) if extra_body else None,
    )
    ds, sha = load_train_split(s, revision=revision)
    store = ReviewStore(s.review_db)
    store.bind_dataset(s.dataset_repo, sha, len(ds))
    data = ReviewData.from_dataset(ds, store)
    base = dataset_boxes(ds)
    anns = store.all()

    todo = (
        [int(i) for i in json.loads(indices.read_text())]
        if indices
        else list(range(start, len(ds)))
    )
    if missing_only:
        todo = [
            i
            for i in todo
            if not (i in anns and anns[i].boxes) and not (base is not None and base[i])
        ]
    log_dir = s.review_db.parent / "vlm"
    if resume:
        done = _answered_rows(log_dir)
        before = len(todo)
        todo = [i for i in todo if i not in done]
        console.print(f"resume: {before - len(todo):,} rows already answered, skipped")
    if limit is not None:
        todo = todo[:limit]
    console.print(
        f"{len(todo):,} rows -> {cfg.model} @ {cfg.base_url} (coords={cfg.coords.value}, "
        f"stability={'on' if stability else 'off'}, {'write' if write else 'dry run'})"
    )

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    counts: Counter[str] = Counter()
    written = 0
    client = VlmClient(cfg)

    def run(idx: int):  # type: ignore[no-untyped-def]
        return propose_boxes(client, data.image_bytes(idx), stability=stability)

    def status() -> str:
        return (
            f"accept {counts['accept']:,} | no box "
            f"{counts['accept (no box)'] + counts['review (no box)']:,} | review "
            f"{counts['review']:,} | reject {counts['reject'] + counts['reject (no box)']:,}"
            f" | err {counts['error']:,}"
        )

    pool = ThreadPoolExecutor(workers)
    try:
        with (
            log_path.open("w", encoding="utf-8", buffering=1) as log,  # line-buffered
            Progress(
                *Progress.get_default_columns(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                TextColumn("{task.fields[status]}"),
                console=console,
                refresh_per_second=2,
            ) as progress,
        ):
            task = progress.add_task("labelling", total=len(todo), status=status())
            futures = {pool.submit(run, i): i for i in todo}
            for fut in as_completed(futures):
                idx = futures[fut]
                rec: dict[str, object] = {"idx": idx, "model": cfg.model, "dry_run": not write}
                try:
                    p = fut.result()
                except Exception as exc:  # network errors, server 5xx…
                    counts["error"] += 1
                    rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
                    log.write(json.dumps(rec) + "\n")
                    progress.update(task, advance=1, status=status())
                    continue
                verdict = p.report.verdict
                counts[verdict.value + ("" if p.report.boxes else " (no box)")] += 1
                rec |= {
                    "reply": p.answer.text,
                    "mirrored_reply": p.mirrored.text if p.mirrored else None,
                    **p.report.to_dict(),
                }
                if write and verdict is Verdict.ACCEPT and p.report.boxes:
                    ann = store.get(idx)
                    if not ann.boxes or overwrite:
                        ann.boxes = list(p.report.boxes)
                        store.put(ann)
                        written += 1
                        rec["written"] = True
                log.write(json.dumps(rec) + "\n")
                progress.update(task, advance=1, status=status())
    except KeyboardInterrupt:
        console.print("[yellow]stopped[/]; run again with --resume to continue")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        client.close()

    table = Table("verdict", "rows")
    for k, v in sorted(counts.items()):
        table.add_row(k, f"{v:,}")
    console.print(table)
    console.print(f"[green]wrote {written:,} boxes[/] (unreviewed suggestions); log: {log_path}")


def _unreviewed_with_boxes(store) -> dict[int, list]:  # type: ignore[no-untyped-def,type-arg]
    from mineral_id.review.store import Status

    return {
        i: list(a.boxes)
        for i, a in store.all().items()
        if a.status is Status.UNREVIEWED and a.boxes
    }


@review_app.command("clean-boxes")
def review_clean_boxes(
    write: Annotated[bool, typer.Option(help="Write the changes (else only count).")] = False,
) -> None:
    """Remove duplicate boxes and tiny boxes next to a much bigger one (no model).

    Only `unreviewed` rows are touched. Every change is logged to
    data/review/cleanup/<timestamp>.jsonl and noted on the row ("[auto] removed ...").
    """
    import time

    from mineral_id.labeling.cleanup import AUTO_TAG, clean_boxes, tag_note
    from mineral_id.review.store import ReviewStore

    s = get_settings()
    store = ReviewStore(s.review_db)
    rows = _unreviewed_with_boxes(store)
    counts: Counter[str] = Counter()
    log_dir = s.review_db.parent / "cleanup"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{time.strftime('%Y%m%d-%H%M%S')}{'' if write else '-dry'}.jsonl"
    with log_path.open("w", encoding="utf-8") as log:
        for idx, boxes in rows.items():
            res = clean_boxes(boxes)
            if not res.changed:
                continue
            counts["rows"] += 1
            for _, why in res.removed:
                counts[why] += 1
            log.write(
                json.dumps(
                    {
                        "idx": idx,
                        "before": [list(b) for b in boxes],
                        "after": [list(b) for b in res.boxes],
                        "removed": [[list(b), w] for b, w in res.removed],
                        "dry_run": not write,
                    }
                )
                + "\n"
            )
            if write:
                ann = store.get(idx)
                ann.boxes = res.boxes
                ann.note = tag_note(ann.note, AUTO_TAG, res.summary())
                store.put(ann)
    console.print(
        f"{len(rows):,} unreviewed rows with boxes; {counts['rows']:,} changed: removed "
        f"{counts['duplicate']:,} duplicate + {counts['tiny']:,} tiny boxes"
        f" ({'written' if write else 'dry run, nothing written'}); log: {log_path}"
    )


def _done_rows(log_dir: Path) -> set[int]:
    done: set[int] = set()
    for old in log_dir.glob("*.jsonl"):
        for line in old.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in rec:
                done.add(int(rec["idx"]))
    return done


@review_app.command("verify-boxes")
def review_verify_boxes(
    base_url: Annotated[
        str | None, typer.Option(help="OpenAI-compatible base URL, e.g. http://host:8000/v1.")
    ] = None,
    model: Annotated[str | None, typer.Option(help="Model name the server expects.")] = None,
    api_key: Annotated[str | None, typer.Option(help="API key (default VLM_API_KEY).")] = None,
    extra_body: Annotated[
        str | None, typer.Option(help="JSON merged into each request (default VLM_EXTRA_BODY).")
    ] = None,
    limit: Annotated[int | None, typer.Option(help="Check at most N rows.")] = None,
    workers: Annotated[int, typer.Option(help="Parallel requests.")] = 2,
    resume: Annotated[
        bool, typer.Option(help="Skip rows already checked in data/review/verify/.")
    ] = False,
    revision: RevisionOpt = None,
) -> None:
    """Ask the vision model what each box's crop shows (specimen, scale cube, label…).

    Read-only: answers and the resulting decision go to data/review/verify/<timestamp>.jsonl.
    Apply them with `review apply-verify` (it skips rows edited since), so this can run on
    another machine with a copy of the DB.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from rich.progress import MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

    from mineral_id.data.hub import load_train_split
    from mineral_id.labeling.verify import check_boxes, check_to_dict, decide, load_image
    from mineral_id.labeling.vlm import VlmClient, VlmConfig
    from mineral_id.review.app import ReviewData
    from mineral_id.review.store import ReviewStore

    s = get_settings()
    cfg = VlmConfig.from_env(
        base_url=base_url,
        model=model,
        api_key=api_key,
        extra_body=json.loads(extra_body) if extra_body else None,
    )
    ds, sha = load_train_split(s, revision=revision)
    store = ReviewStore(s.review_db)
    store.bind_dataset(s.dataset_repo, sha, len(ds))
    data = ReviewData.from_dataset(ds, store)
    rows = _unreviewed_with_boxes(store)
    todo = sorted(rows)
    log_dir = s.review_db.parent / "verify"
    log_dir.mkdir(parents=True, exist_ok=True)
    if resume:
        done = _done_rows(log_dir)
        before = len(todo)
        todo = [i for i in todo if i not in done]
        console.print(f"resume: {before - len(todo):,} rows already checked, skipped")
    if limit is not None:
        todo = todo[:limit]
    n_boxes = sum(len(rows[i]) for i in todo)
    console.print(f"{len(todo):,} rows / {n_boxes:,} boxes -> {cfg.model} @ {cfg.base_url}")

    log_path = log_dir / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    counts: Counter[str] = Counter()
    client = VlmClient(cfg)

    def run(idx: int):  # type: ignore[no-untyped-def]
        return check_boxes(client, load_image(data.image_bytes(idx)), rows[idx])

    def status() -> str:
        return (
            f"ok {counts['ok']:,} | remove {counts['remove']:,} | flag {counts['flag']:,}"
            f" | err {counts['error']:,}"
        )

    pool = ThreadPoolExecutor(workers)
    try:
        with (
            log_path.open("w", encoding="utf-8", buffering=1) as log,
            Progress(
                *Progress.get_default_columns(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                TextColumn("{task.fields[status]}"),
                console=console,
                refresh_per_second=2,
            ) as progress,
        ):
            task = progress.add_task("checking", total=len(todo), status=status())
            futures = {pool.submit(run, i): i for i in todo}
            for fut in as_completed(futures):
                idx = futures[fut]
                rec: dict[str, object] = {"idx": idx, "model": cfg.model, "boxes": rows[idx]}
                try:
                    checks = fut.result()
                except Exception as exc:
                    counts["error"] += 1
                    rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
                else:
                    d = decide(checks)
                    counts["remove"] += bool(d.removed)
                    counts["flag"] += bool(d.flags)
                    counts["ok"] += not (d.removed or d.flags)
                    rec |= {
                        "checks": [check_to_dict(c) for c in checks],
                        "removed": [[list(b), k] for b, k in d.removed],
                        "flags": d.flags,
                    }
                log.write(json.dumps(rec) + "\n")
                progress.update(task, advance=1, status=status())
    except KeyboardInterrupt:
        console.print("[yellow]stopped[/]; run again with --resume to continue")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        client.close()
    console.print(f"{status()}\nlog: {log_path}  (apply with `review apply-verify`)")


@review_app.command("apply-verify")
def review_apply_verify(
    logs: Annotated[list[Path], typer.Argument(help="verify-boxes log file(s).")],
    write: Annotated[bool, typer.Option(help="Write the changes (else only count).")] = False,
) -> None:
    """Apply verify-boxes results: drop boxes the model stably saw as a scale cube or label,
    and flag rows with any other doubt ("[flag] ..." in the note; filter Flagged in the app).

    A row is skipped if it was reviewed or its boxes changed since it was checked.
    """
    from mineral_id.labeling.cleanup import AUTO_TAG, FLAG_TAG, tag_note
    from mineral_id.labeling.verify import check_from_dict, decide
    from mineral_id.review.store import ReviewStore, Status

    s = get_settings()
    store = ReviewStore(s.review_db)
    latest: dict[int, dict] = {}  # type: ignore[type-arg]
    for path in logs:
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if "error" not in rec:
                latest[int(rec["idx"])] = rec
    counts: Counter[str] = Counter()
    for idx, rec in sorted(latest.items()):
        ann = store.get(idx)
        logged = [tuple(b) for b in rec["boxes"]]
        if ann.status is not Status.UNREVIEWED or list(ann.boxes) != logged:
            counts["skipped (changed since)"] += 1
            continue
        d = decide([check_from_dict(c) for c in rec["checks"]])  # re-decided: same rules
        if not (d.removed or d.flags):
            counts["ok"] += 1
            continue
        if d.removed:
            counts["boxes removed"] += len(d.removed)
            counts["rows with removals"] += 1
            kinds = ", ".join(sorted({k for _, k in d.removed}))
            ann.boxes = d.keep
            ann.note = tag_note(ann.note, AUTO_TAG, f"removed {len(d.removed)} box(es): {kinds}")
        if d.flags:
            counts["rows flagged"] += 1
            ann.note = tag_note(ann.note, FLAG_TAG, "; ".join(d.flags))
        if write:
            store.put(ann)
    table = Table("result", "count")
    for k, v in counts.items():
        table.add_row(k, f"{v:,}")
    console.print(table)
    console.print("written" if write else "[yellow]dry run[/]: nothing written (use --write)")


@review_app.command("audit-sample")
def review_audit_sample(
    n: Annotated[int, typer.Option(help="How many rows.")] = 100,
    seed: int = 0,
) -> None:
    """Tag N random unreviewed rows with boxes as "[audit]" (filter Audit in the app).

    Reviewing them measures the error rate of the machine boxes you did not look at.
    """
    import random

    from mineral_id.labeling.cleanup import AUDIT_TAG, FLAG_TAG, tag_note
    from mineral_id.review.store import ReviewStore

    s = get_settings()
    store = ReviewStore(s.review_db)
    pool = sorted(
        i for i, _ in _unreviewed_with_boxes(store).items() if FLAG_TAG not in store.get(i).note
    )
    picked = random.Random(seed).sample(pool, min(n, len(pool)))
    for i in picked:
        ann = store.get(i)
        ann.note = tag_note(ann.note, AUDIT_TAG, f"random sample (seed {seed})")
        store.put(ann)
    console.print(
        f"tagged {len(picked)} of {len(pool):,} unflagged unreviewed rows as {escape(AUDIT_TAG)}"
    )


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
    drop_path: Annotated[float, typer.Option(help="Stochastic depth rate.")] = 0.0,
    mixup: Annotated[
        float, typer.Option(help="Probability of mixup/cutmix per batch (0 = off).")
    ] = 0.0,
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
        revision=revision, drop_path=drop_path, mixup=mixup,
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


@app.command("evaluate")
def evaluate_cmd(
    checkpoint: Annotated[Path, typer.Argument(help="A run's best/ or last/ directory.")],
    out: Annotated[
        Path | None, typer.Option(help="Output directory (default: <run>/metrics).")
    ] = None,
    batch_size: int = 64,
    num_workers: int = 6,
) -> None:
    """Accuracy, top-5, balanced accuracy, macro/weighted P/R/F1 and per-class scores
    on the checkpoint's own validation split."""
    from mineral_id.training.evaluate import evaluate_checkpoint

    out_dir = out or checkpoint.parent / "metrics"
    s = evaluate_checkpoint(checkpoint, out_dir, batch_size=batch_size, num_workers=num_workers)
    m, w = s["macro"], s["weighted"]
    console.print(
        f"{s['classes']} classes, {s['val_images']:,} val images\n"
        f"  accuracy {s['accuracy']:.1%}  top-5 {s['top5_accuracy']:.1%}  "
        f"balanced {s['balanced_accuracy']:.1%}\n"
        f"  macro    P {m['precision']:.1%}  R {m['recall']:.1%}  F1 {m['f1']:.1%}\n"
        f"  weighted P {w['precision']:.1%}  R {w['recall']:.1%}  F1 {w['f1']:.1%}\n"
        f"written to {out_dir}"
    )


@experiments_app.command("record")
def experiments_record(
    runs_dir: Annotated[
        Path | None, typer.Option(help="Directory of runs (default: runs/).")
    ] = None,
    out: Annotated[Path, typer.Option(help="Tracked registry directory.")] = Path("experiments"),
) -> None:
    """Copy every run's parameters and metrics into experiments/ and rebuild the leaderboard."""
    from mineral_id.config import get_settings
    from mineral_id.experiments import record_runs

    entries = record_runs(runs_dir or get_settings().runs_dir, out)
    console.print(f"{len(entries)} runs in {out / 'runs'}; leaderboard {out / 'README.md'}")


if __name__ == "__main__":  # `accelerate launch -m mineral_id.cli train ...`
    app()
