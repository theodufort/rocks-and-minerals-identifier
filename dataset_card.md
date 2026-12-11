---
license: other
license_name: mixed-upstream
task_categories:
- image-classification
- object-detection
tags:
- minerals
- geology
pretty_name: Rocks and minerals (reviewed)
---

# Rocks and minerals (reviewed)

Photographs of mineral specimens with a species label and, where available, bounding
boxes around the specimen. Built for training the
[rocks-and-minerals-identifier](https://github.com/theodufort/rocks-and-minerals-identifier)
classifier.

## Columns

| column | type | meaning |
|---|---|---|
| `image` | image | the photograph (JPEG/PNG) |
| `label` | string | mineral species |
| `boxes` | list of `[x0, y0, x1, y1]` | specimen boxes, normalised to 0–1; empty = use the whole image |
| `review_status` | string | `approved`, `unsure` or `unreviewed` (rejected rows are removed) |

Boxes on `unreviewed` rows are suggestions that have not been checked by a person. Close-up
photos where the specimen fills the frame have no box on purpose.

## Sources & licences

This dataset is a curated derivative of two public datasets. **We do not own the
photographs.** Copyright stays with the original photographers, collections and dataset
authors, and any reuse must respect their terms.

| source | rows | licence as published |
|---|---|---|
| [`Nech-C/mineralimage5K-98`](https://huggingface.co/datasets/Nech-C/mineralimage5K-98), a 98-class subset of **MineralImage5k** (Nesteruk et al., *MineralImage5k: A benchmark for zero-shot raw mineral visual recognition and description*; code: [ai-forever/mineral-recognition](https://github.com/ai-forever/mineral-recognition)) | ~18.3k | none stated for the images (the code repository is MIT) |
| `Quanli1/Minerals_type_images1` (no longer on the Hub) | ~43.8k | none stated; the repository has since been removed |

Many images carry visible credits or watermarks from their photographers or collections;
these are left in place. Embedded file metadata (EXIF, XMP, IPTC, comments) has been
stripped from the image files, losslessly: pixels are unchanged, and colour profiles are
kept.

If you hold rights to an image here and want it removed or credited differently, open a
discussion on this dataset page.

## What this dataset adds

Our own contributions on top of the sources:

- **Combined and normalised** the two sources into one `train` split with string labels.
- **Label review** (in progress): rows are checked in a review tool; rejected images are
  removed and corrected species labels applied on export. Progress is recorded per row in
  `review_status` — most rows are still `unreviewed`.
- **Box cleanup**: the auto-detected boxes shipped with mineralimage5K were de-duplicated
  and boxes on scale cubes and labels removed.
- **New box suggestions**: ~7.4k boxes for images that had none, drawn by a
  background-subtraction detector and visually checked; boxes that missed the specimen were
  dropped.
- **Vision-model box suggestions**: ~6.4k more boxes drawn by a vision-language model
  (Qwen4) on the remaining boxless images, kept only when deterministic checks agreed
  (box on the specimen, stable when the image is mirrored, matching the detector or
  covering the foreground). About 32k of the 62k rows now have boxes; the rest are mostly
  close-ups where the specimen fills the frame.
- **Box checks on unreviewed rows**: every box on the ~32k unreviewed rows was cropped
  and classified by the same vision model (specimen, scale cube, label, container, stand,
  ...). Duplicate boxes and tiny boxes next to a much larger one were removed first (595
  boxes). Boxes called a scale cube or label on both the crop and its mirror were removed
  (1,805 boxes on 1,798 rows). The 603 rows with any other doubt were checked visually by
  an AI assistant (Claude) rather than a person: stands, trays and label strips under the
  specimen were removed (76 boxes), 16 large specimen boxes wrongly called scale or label
  were restored, and 6 non-photographic or decorative images were marked `unsure`.
  These rows are `approved` even though no person checked them.
- **Box error rate**: a random sample of 100 unreviewed rows that passed the checks was
  reviewed by a person; none needed a box change (0/100, 95% upper bound ≈ 3%).
- **Metadata stripping** as described above.

## Citation

If you use this dataset, please cite the MineralImage5k paper above as well as this
dataset.
