---
name: training-experiments
description: How to run, watch, evaluate and record classifier training experiments in this repo (queue on the GPU server, metrics, experiments/ registry, LEARNINGS.md). Use when asked to train, try a model or hyperparameter, compare runs, report accuracy/precision/recall/F1, or decide the next experiment.
---

# Training experiments

The loop: **pick** an experiment → **queue** it → **watch** it → **evaluate** → **record** →
**compare** → **write down what was learned** → pick the next one. Run it without asking the
user at each step, unless they say otherwise; report results when a batch of runs ends.

## 1. Pick

- Read `LEARNINGS.md` and `experiments/README.md` first. Do not repeat what is already settled
  there (e.g. bigger models did not help).
- Change **one thing** per run against the current best of the same class set, so the effect is
  attributable. Name runs after what they change: `tiny224-min20-clean-reg`, `...-seed7`.
- Any claimed gain under ~1.5 points needs a second seed (`--seed 7`) before it counts.
- Do not add an experiment the user has declined, and do not add code options "for later".

## 2. Queue

Training runs on the Linux GPU server (3 GPUs, Accelerate DDP), not on Windows. Server address,
user, project path and how to free the GPUs are in the user's memory, not in this repo.

```bash
# runs/queue.txt: one run per line, "<run-name> <train options...>"
tiny224-min20-clean-reg --crop all --min-per-class 20 --drop-path 0.1 --mixup 0.5 --epochs 40
```

```bash
tmux new -d -s queue 'scripts/run_queue.sh runs/queue.txt'
```

Sync changed code to the server before queueing. The queue skips runs whose
`runs/<name>/history.json` exists, so it can be restarted after fixing a crash.

## 3. Watch

Watch `runs/queue.log` (`start` / `ok` / `failed <code>` / `queue done`) and the tail of
`runs/<name>.log` for `Traceback`. Use a background watcher, never a sleep loop in the
foreground. On the first epoch of a new option, check that the loss and LR look sane (LR
must not reach 0 before the last epoch). If a run fails, fix it, resync, restart the queue.

## 4. Evaluate

`run_queue.sh` does this after every run. By hand:

```bash
uv run mineral-id evaluate runs/<name>/best
```

It rebuilds the checkpoint's own validation split and writes `runs/<name>/metrics/`:
`metrics.json` (accuracy, top-5, balanced accuracy, macro and weighted precision / recall /
F1, accuracy by training-set size) and `per_class.csv`.

## 5. Record (committed)

```bash
uv run mineral-id experiments record
```

`runs/` is git-ignored (checkpoints). `experiments/` is committed and is the source of truth:

- `experiments/runs/<name>.json`: full config, dataset revision, class count, training
  summary (best epoch, losses) and all evaluation metrics.
- `experiments/README.md`: generated leaderboard, one table per class count. Never edit it.

Set `status` and `notes` in the run's JSON by hand, then re-run `record` (they are kept):
`best` for the current best of its class set (only one), `ok`, `invalid` (a bug made it
meaningless; keep it, say why), `failed`. Notes say what the run tested and what it showed.

## 6. Compare and learn

- Compare only runs with the same number of classes.
- Report accuracy, top-5, balanced accuracy, macro P/R/F1 and weighted P/R/F1, plus the
  by-training-size buckets. Accuracy alone hides the long tail.
- Update `LEARNINGS.md`: what helped, what did not, with run names as evidence and the size
  of the effect against noise. Move the "Current best" section when the best changes.
- Ask before committing or pushing.
