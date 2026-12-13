# Rocks and minerals identifier

Image classifier for rocks and minerals, trained on the private Hugging Face dataset
[`tedqc/mineral-dataset`](https://huggingface.co/datasets/tedqc/mineral-dataset)
(~62k images, ~5k labels). The project contains:

- **Dataset tools**: download, stats, rebuild from the upstream sources, push to the Hub.
- **Training**: timm + Hugging Face Accelerate, multi-GPU (DDP, bf16), tuned for 3 x RTX A4000 16 GB.
- **Review UI**: a local web app to validate labels, reject bad images and draw bounding boxes
  around the rocks/minerals in each photo.

Everything runs through [uv](https://docs.astral.sh/uv/). Data, caches, annotations and
checkpoints are written to `data/` and `runs/`, which are git-ignored.

## Setup

```bash
uv sync                     # Python 3.13 venv in .venv, CUDA 12.8 PyTorch on Linux/Windows
cp .env.example .env        # then set HF_TOKEN (read access; write only for pushing)
```

## Layout

```
src/mineral_id/
  cli.py               # `mineral-id` command (typer)
  config.py            # paths + .env settings
  data/
    hub.py             # load/push the Hub dataset (cached in data/hf-cache)
    sources.py         # rebuild the combined dataset from upstream Hub datasets
    labels.py          # label normalisation, rare-class filter, stratified split
    prepare.py         # merge dataset rows with review annotations
    metadata.py        # lossless EXIF/XMP/IPTC stripping for exports
  labeling/
    vlm.py             # OpenAI-compatible vision-model client (box proposals)
    checks.py          # deterministic checks that accept/review/reject model boxes
    foreground.py      # classical background-subtraction detector (used as evidence)
  training/
    train.py           # Accelerate training loop (DDP, bf16, cosine LR, top-1/top-5)
    data.py            # torch Dataset, augmentations, crop-to-box
    predict.py         # load a checkpoint and classify images
  review/
    app.py             # FastAPI backend of the review UI
    store.py           # SQLite annotation store (data/review/annotations.db)
    static/            # UI (HTML/CSS/JS, no build step)
configs/accelerate_3gpu.yaml
tests/
```

## Dataset

```bash
uv run mineral-id data download        # pull tedqc/mineral-dataset into data/hf-cache
uv run mineral-id data stats           # label distribution + suspicious labels
uv run mineral-id data build           # rebuild from Nech-C/mineralimage5K-98 (+ boxes)
```

Known issues in the current Hub dataset:

- Some labels are numeric strings (`"9"`, `"11"`...). These are ClassLabel ids from
  `Nech-C/mineralimage5K-98` that leaked through the old notebooks. Training drops them by
  default (`--keep-suspicious` to keep them). Fix them in the review UI (filter
  "Suspicious only") or rebuild.
- The second source, `Quanli1/Minerals_type_images1`, has been removed from the Hub. Your
  dataset is now the only copy of those images, so `data build` only rebuilds the
  mineralimage5K part.

## Review UI: validate labels and draw boxes

```bash
uv run mineral-id review import-boxes   # optional: pre-fill boxes (see below)
uv run mineral-id review serve          # http://127.0.0.1:8765
```

- **Grid**: pick a class in the sidebar to see all its images at once. Hover a tile for
  quick ✓/✗, shift+click rejects, "Approve unreviewed on page" approves the rest.
- **Detail** (click an image): edit the label (with autocomplete), approve/reject/unsure,
  and draw boxes: drag to draw, click to select, drag a selected box to move it, drag a
  corner to resize, `Del` to remove.
  Keys: `A` approve, `R` reject, `U` unsure, `←`/`→` navigate, `L` edit label, `Esc` grid.
- Filters: status, with/without boxes, and "suspicious" (numeric/empty or very rare labels).

`Nech-C/mineralimage5K-98`, one of the sources, ships auto-detected `mineral_boxes` that the
old notebooks dropped. `review import-boxes` matches them to your dataset rows by image
hash and stores them as *suggestions* (dashed). Approving an image confirms its boxes.

Annotations live in `data/review/annotations.db` (SQLite, keyed by row index; the dataset
revision is recorded). `review export` dumps them to JSONL. To publish the corrections:

```bash
uv run mineral-id data export-reviewed            # -> data/build/reviewed
uv run mineral-id data push data/build/reviewed --branch reviewed
```

`export-reviewed` strips embedded image metadata (EXIF, XMP, IPTC, comments) losslessly:
pixels and colour profiles are kept (`--keep-metadata` to skip). `data push` uploads
`dataset_card.md` as the dataset's README, including the *Sources & licences* section.

### Boxes from a vision model

Point `review vlm-boxes` at any OpenAI-compatible server (vLLM, llama.cpp, Ollama `/v1`,
LM Studio, OpenRouter, OpenAI…) that serves a vision model:

```bash
# in .env, or as --base-url / --model / --api-key / --coords
VLM_BASE_URL=http://gpu-box:8000/v1
VLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct
VLM_COORDS=pixel        # norm (0-1) | norm1000 (0-1000) | pixel; must match the model
# Optional JSON merged into each request, e.g. to turn off "thinking" (much faster):
VLM_EXTRA_BODY={"chat_template_kwargs": {"enable_thinking": false}}

uv run mineral-id review vlm-boxes --limit 50 --no-write   # dry run, look at the log
uv run mineral-id review vlm-boxes --stability             # label rows without boxes
```

Get `VLM_COORDS` right for your model (Qwen2.5-VL: `pixel`; Qwen2-VL / Qwen3-VL / Qwen4 /
InternVL: `norm1000`; general chat models: `norm`). To find out, ask the model for a box
in its own format on an image whose box you know, and compare the numbers. A wrong value looks exactly like
hallucinated boxes, and the `in_frame` / `on_specimen` checks will reject most answers.

Model boxes are never trusted on their own. Each answer is run through deterministic
checks against the pixels (`src/mineral_id/labeling/checks.py`), giving a verdict:

| verdict | meaning | written to the DB? |
|---|---|---|
| `accept` | sane, and backed by independent evidence (covers the segmented specimen, agrees with the classical detector, or is stable when the image is mirrored) | yes, as an unreviewed suggestion |
| `review` | plausible, but nothing independent backs it | no (logged) |
| `reject` | fails a sanity check: unparseable, outside the frame, degenerate, flat background, mostly background, misses most of the specimen, or moves when mirrored | no (logged) |

On busy close-ups the background-based checks cannot run, so only `--stability` (a second
request on the mirrored image) can lift a box to `accept`. Every reply and check result
is logged to `data/review/vlm/<timestamp>.jsonl`. Calibration on 300 known-good boxes
and 600 deliberately shifted/shrunk ones: 91% of good boxes accepted, 0 corrupted ones
accepted.

Tested with Qwen4-35B-A3B (llama.cpp, `norm1000`, thinking off, `--stability`, about
2 s per image):

- 60 images with known boxes: 47 accepted, every one within IoU 0.72 of the true box
  (median 0.95); the rest were rejected, sent to review or answered "no box".
- 80 images without boxes: 15 boxes accepted (all on the specimen when checked by eye),
  62 "close-up, no box", 3 rejected. Results can differ slightly between runs even at
  temperature 0 (llama.cpp batching).

### Checking boxes without reviewing all of them

Tens of thousands of suggested boxes are too many to look at. What hurts training is a box
that is not on a mineral (scale cube, label, vial, background), so the checks target that
and leave a short queue for a person:

```bash
uv run mineral-id review clean-boxes --write          # no model: duplicates, tiny boxes
uv run mineral-id review verify-boxes                 # model: what does each crop show?
scripts/run_verify_boxes.sh                           # ... or overnight in tmux
uv run mineral-id review apply-verify data/review/verify/*.jsonl --write
uv run mineral-id review audit-sample --n 100         # random rows to measure the error rate
```

- `clean-boxes` removes a box that repeats a bigger one (IoU ≥ 0.8) and a box under 1% of
  the image next to one ≥ 10× larger (on mineralimage5K these are scale cubes or specks).
  Many boxes or nested boxes are left alone: most such images are trays of separate
  specimens.
- `verify-boxes` sends only the cropped box and asks for one kind: specimen, scale, label,
  container, hand, stand, background, other. A non-specimen answer counts only if the
  mirrored crop gets the same answer. It only writes a log, so it can run on another
  machine with a copy of the DB.
- `apply-verify` removes boxes stably seen as a **scale** or **label**, and tags rows with
  any other doubt `[flag]` in the note. Rows reviewed or edited since the check are skipped.
- In the app, **Queue → Flagged by checks** lists the flagged rows, **Audit sample** the
  random ones, **Auto-fixed** rows the tools changed (every change is also logged under
  `data/review/cleanup/` and `verify/`).

Calibrated on 120 hand-reviewed rows (165 boxes): every scale cube was caught, including 3
the reviewer had missed, and no box on a mineral was removed. The one miss was a clear
acrylic stand, answered "specimen".

## Training

Training reads the dataset and the review database, then:

- drops rejected images and suspicious labels, and applies label fixes;
- keeps classes with at least `--min-per-class` images (default 10);
- splits per class (stratified) with `--val-fraction` (default 0.1);
- with `--crop reviewed` (default), crops to the confirmed boxes. Use `--crop all` to also
  crop to suggested boxes, or `--crop none` to turn cropping off.

```bash
# 3 x RTX A4000 (DDP, bf16). The LR scales with the number of GPUs.
uv run accelerate launch --config_file configs/accelerate_3gpu.yaml -m mineral_id.cli train

# Single GPU / quick test
uv run mineral-id train --limit 2000 --epochs 2

# Bigger model / resolution (still fits 16 GB in bf16)
uv run accelerate launch --config_file configs/accelerate_3gpu.yaml -m mineral_id.cli train \
    --model convnext_small.in12k_ft_in1k --image-size 288 --batch-size 48
```

Default: `convnext_tiny.in12k_ft_in1k`, 224 px, 64 images per GPU (effective batch 192),
AdamW, cosine LR with warmup, label smoothing, bf16. Each run writes `runs/<name>/best` and
`last` (`model.safetensors` + `meta.json` with labels and config) and `history.json`.

Regularisation is off by default: `--drop-path 0.1` adds stochastic depth and `--mixup 0.5`
applies mixup or cutmix to half of the batches (soft targets, label smoothing included).

To run several experiments in a row (one tmux session, safe to restart):

```bash
# queue.txt: one run per line, "<run-name> <train options...>"
scripts/run_queue.sh queue.txt   # progress in runs/queue.log
```

Each finished run is evaluated and recorded. To do it by hand:

```bash
uv run mineral-id evaluate runs/<name>/best   # accuracy, top-5, macro/weighted P/R/F1, per class
uv run mineral-id experiments record          # copy params + metrics into experiments/
```

`runs/` is git-ignored; `experiments/` is committed. `experiments/README.md` is the leaderboard
and `experiments/runs/<name>.json` holds each run's full config and results. What the runs
taught us is in [LEARNINGS.md](LEARNINGS.md).

```bash
uv run mineral-id predict photo.jpg --checkpoint runs/<name>/best
```

On Linux, DDP uses NCCL. Windows PyTorch has no NCCL and its multi-process launcher does not
work in the current wheels, so run multi-GPU training on Linux (or WSL2).

## Development

```bash
uv run ruff format . && uv run ruff check .
uv run pyright
uv run pytest
```
