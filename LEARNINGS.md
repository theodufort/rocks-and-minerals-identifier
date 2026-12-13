# Training learnings

What the classifier runs have taught us so far. Each claim points to the runs in
[experiments/](experiments/README.md) that support it. Update this file when a new run changes
or confirms a conclusion.

All numbers are on the run's own validation split (10% of each class, stratified), dataset
`tedqc/mineral-dataset@a383f722`, boxes cropped (`--crop all`), labels as the source dataset
gives them (only synonyms merged). Percentages are accuracy unless stated.

## Current best

`tiny224-min20-clean-reg`: convnext_tiny.in12k_ft_in1k, 224 px, 40 epochs, mixup 0.5, drop
path 0.1, classes with 20+ images (338 classes).

| Accuracy | Top-5 | Balanced acc. | Macro P / R / F1 | Weighted P / R / F1 |
|---|---|---|---|---|
| 63.0 | 80.5 | 41.3 | 41.7 / 41.3 / 39.7 | 61.5 / 63.0 / 61.4 |

## Measuring

- **Noise is about ±1 point.** The same setup with seeds 42 and 7 scored 62.3% and 61.0%
  (`tiny224-min20-clean`, `tiny224-min20-clean-seed7`). A different seed also draws a
  different validation split. Treat a difference under ~1.5 points as no difference unless
  it repeats across seeds.
- **Report more than accuracy.** Accuracy is dominated by the 16 largest classes (969 of
  2,413 validation images). Macro F1 and balanced accuracy show how the long tail does; they
  sit ~20 points below accuracy.
- **Rare-class scores are unreliable.** A class with 18–20 training images has 2 validation
  images, so its F1 is 0, 0.5 or 1. Many such classes score a perfect 1.0, which suggests
  near-duplicate photos of the same specimen in train and validation. Judge rare classes by
  their bucket average, not one by one.
- **35 of 338 classes are never predicted** by the best run; all are rare.
- **Only compare runs with the same class set.** Changing `--min-per-class` or the label
  cleanup changes the task (340 vs 338 vs 62 classes). The leaderboard groups runs by class
  count for this reason.

## What helped

- **Fixing the LR schedule** (biggest single fix). Under Accelerate a prepared scheduler steps
  once per process, so on 3 GPUs the cosine schedule ended at epoch 10 and the last 20 epochs
  trained at LR 0. The schedule is now sized by `num_processes`. `baseline-min20-lr0bug` is
  kept, marked invalid.
- **Mixup/cutmix 0.5 + drop path 0.1, 40 epochs:** +1.4 accuracy, +1.9 top-5 and +1.0 macro
  F1 over the mean of the two plain tiny runs, and best on every metric. Validation loss fell
  from ~2.0 to 1.78. A small but real gain; plain runs overfit (train loss 1.0, val 2.0).
- **Merging label synonyms** (German/short names such as `analcim` → `analcime`) and dropping
  the junk label `credit`: about +1 point, within noise, but the right thing to do.

## What did not help

- **A bigger model.** convnext_small at 288 px never beat convnext_tiny at 224, with or without
  regularisation (60.1 vs 61.1 on old names; 61.8 vs 63.0 regularised), and is ~1.5× slower.
  Do not scale the model again until the data changes.

## What limits accuracy

- **Images per class.** Accuracy by number of training images (best run):

  | Training images | Classes | Accuracy |
  |---|---|---|
  | 18–49 | 250 | 34.6 |
  | 50–99 | 36 | 51.5 |
  | 100–299 | 36 | 66.4 |
  | 300+ | 16 | 79.9 |

  Three quarters of the classes are in the bottom row.
- **Restricting to well-covered classes** (`small288-min100`, 62 classes with 100+ images)
  gives 72.7% accuracy, 90.1% top-5 and 66.9% macro F1. The large classes themselves did not
  improve (~80% either way): the gain comes from removing the hard rare ones.
- **A ceiling near 80% even with 300+ images**, from minerals that look alike in photos:
  chalcedony/agate, the feldspars, calcite/quartz/aragonite, the sulfides (sphalerite F1 0.07).
- **Label noise.** Labels come from captions and are not reviewed; only boxes were reviewed.

## Implications

- More photos of existing species raise accuracy most, especially for species under 100
  images. Adding new species with ~20 photos each lowers the average.
- Hyperparameter tuning on the 338-class task has little left to give (all runs 60–63%).
- Possible next steps, not yet tried: group labels (feldspar, carbonate, …) trained jointly
  with species; de-duplicating near-identical photos before splitting; class-balanced sampling
  or loss for the long tail; a test split held out from all tuning.
