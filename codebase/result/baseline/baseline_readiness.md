# Baseline benchmark readiness — 2026-09-04

> **Update, same day:** the sweep this document assessed has since run to completion
> (all 17 configs, split across both GPUs). Results and the selection decision are in
> [`model_selection.md`](model_selection.md) and [`baseline_report.md`](baseline_report.md).
> This document is kept as-is for the pre-run state it recorded.

**Verdict: ready to run.** Environment, data, and code all check out. No baseline
sweep has been executed in this checkout yet — `run/recipe` does not exist, and
`codebase/result` is empty (see [History](#history) for why). This document is
the readiness check requested; the benchmark itself has not been launched.

## What "baseline benchmark" means here

The repo already implements this: `train/train.py` + `train/train.yaml` train
one model per (family, variant), re-score each on val + test, and write
`run/recipe/<name>/eval.json` per run plus a combined `eval_table.csv`. That
*is* the model-selection benchmark — nothing new needs to be built, it needs
to be **run**.

Configured sweep (`train.yaml`):

| Family | Variants | Runs |
|---|---|---|
| yolo26 | n, s, m, l, x | 5 |
| yolo11 | n, s, m, l, x | 5 |
| yolov8 | n, s, m, l, x | 5 |
| rtdetr | l, x (only sizes it ships) | 2 |
| **Total** | | **17** |

100 epochs each, patience=100 (no early stop — required for YOLO26's ProgLoss
ramp), batch 16 with automatic OOM halving down to 4, eval on **val and test**.

## Environment checks

| Check | Result |
|---|---|
| Python venv | `.venv`, Python 3.12, present |
| torch | 2.13.0+cu130, `cuda.is_available() = True` |
| GPU | 2x NVIDIA RTX 6000 Ada, 49 GB each (GPU 0 free; GPU 1 has ~2 GB used by another process) |
| ultralytics | 8.4.131 installed |
| wandb | logged in as `akash-bappy` (`akash-bappy-university-of-oulu`) |
| Internet / GitHub reachable | yes — needed to auto-download COCO checkpoints for variants not cached locally |
| Local pretrained weights | only `yolo11s.pt`, `yolo26n.pt` present; the other 15 stems will be pulled on first use |
| Disk | 2.4 TB free |
| Data | `data/data.yaml` resolves; 977 train / 210 valid / 229 test images, 3 classes |

**Version drift to flag, not a blocker:** the diagnosis in `train_baseline.md`
(YOLO11 vs YOLO26 mechanism, MuSGD threshold math) was verified against
`ultralytics 8.4.60`; the installed version is `8.4.131`. The mechanisms are
read from source and documented as version-sensitive — re-check
`build_optimizer`'s 10000-step MuSGD threshold and the OOM exception spellings
in `_is_oom()` if numbers look off.

## History — why `codebase/result` is empty right now

This is not a from-scratch situation. A full 17-run sweep was already
completed once, on 2026-08-22, and produced a documented decision
(`model_selection.md`, since removed — see below): **`yolo26n`** selected for
edge deployment (best test mAP50 at lowest GFLOPs), with **`yolo11s`** as the
fallback if only Jetson-class hardware is targeted.

Ten minutes before this conversation started, commit `0f2b012 "purge old
test"` did two things at once:

1. **Fixed a real bug in `train.py`**: Ultralytics' own W&B/MLflow callbacks
   were not being stripped from the trainer (only from the model instance),
   so `project=` (a `Path`) reached MLflow's `set_experiment()` and raised, and
   Ultralytics' `wb.on_train_end()` closed the W&B run this script had opened,
   causing `_eval_checkpoint`'s summary write to land on a dead run. Both are
   now fixed (`_purge_trainer`, `_quiet_integrations` called before
   `model.train()`). `train.yaml` also now scores both `val` and `test`
   (was `test`-only).
2. **Deleted every generated result file** produced under the old, buggy
   script: `model_selection.md`, `table_baseline_results.md`,
   `table_kfold_paired.md`, `tuning_gain.md`, `recipe_eval_table.csv`, and
   associated JSON/tex files, plus a large batch of stale `tune/result/`
   sweep artifacts.

So the 2026-08-22 numbers are exactly the kind of result this repo's own
convention (see the withdrawn-sweep writeup in `bench/result/README.md`) treats as
**not quotable**: produced under a script with a since-fixed correctness bug.
Re-running under the current `train.py` is the right move, not optional
cleanup.

**One loose end from that same commit, left uncommitted:**
`codebase/result/model_zoo_table.py` — the script that reads
`run/recipe/*/eval.json` and renders the model-zoo comparison table — is
staged as deleted in the working tree (`git status` shows ` D`) but the
deletion was never committed. I did not touch it. If that deletion was
intentional (e.g. you're replacing it with something else), fine; if not, it's
recoverable with `git checkout -- codebase/result/model_zoo_table.py` and
still works against a fresh `run/recipe/` — its `load()` function reads
exactly the `eval.json` shape `train.py` still produces.

## Cost estimate

No timing data exists yet on this machine for a full recipe run. The nearest
comparable data point in this checkout is a k-fold trial (`yolo11s`, batch 32,
~800-image fold) at **~3.6 s/epoch** on this GPU. Scaling to the full 977-image
train set at batch 16, and to larger variants (`l`/`x`) and `rtdetr`, a rough
estimate is:

- small variants (n/s): ~5-10 min each for 100 epochs
- mid/large (m/l/x): ~15-40 min each
- rtdetr-l/x: likely the slowest per run (higher GFLOPs, forced `mosaic=0.0`)

Total for all 17 runs, sequential (the script does not parallelize across the
two GPUs): **rough order of magnitude 3-6 hours**. This is an estimate, not a
measurement — first real run will calibrate it.

## Recommendation

Ready to launch `python train/train.py` (all four families) as a background
job, then generate the comparison report into `codebase/result` once
`run/recipe/*/eval.json` exists for all 17 configs. Scope and go/no-go are in
the accompanying question to you rather than assumed here, given the
multi-hour GPU commitment and that GPU 1 already has another process on it.
