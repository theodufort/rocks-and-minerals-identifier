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
