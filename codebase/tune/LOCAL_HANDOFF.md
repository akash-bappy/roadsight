# Finishing stage 3 on a local workstation

> **SUPERSEDED 2026-09-05 -- historical record, do not follow.** This document
> describes the **yolo11s** round that `todo.md` restarted from zero on
> 2026-09-04. Every result directory it references
> (`result/pb-screening-v2/`, `result/tpe-screened/`, `codebase/run/`) has been
> deleted and is not regenerable -- recover tracked files from the
> `pre-redo-snapshot-2026-09-04` tag if needed. Its timings are quoted against an
> RTX 2080 Ti, which is **not** this machine (2 x RTX 6000 Ada; see the hardware
> note in `tune.yaml`). The live plan is `todo.md`; stage 1 screening is
> `pb_screening.md`.
>
> Kept because §"Four things that will bite" and the paired-k-fold notes record
> real defects and real reasoning that the current round still has to handle.

Stages 1 and 2 are complete and stage 3's expensive half is done. What remains is
one training run, and it is small enough to do on a single local GPU.

Written 2026-09-01, after Roihu job 974874. Roihu's GPU allocation is down to
~2,870 BU of 31,000, which is why the remainder moves to local hardware.

## Where things stand

| Stage | State |
|---|---|
| 1 -- PB screening | done, `result/pb-screening-v2/` |
| 2 -- TPE search | done, 265 trials, `result/tpe-screened/` |
| 3 -- replication | done, 5 finalists at seed 1, `result/tpe-screened/replication.*` |
| 3 -- verify | done, `result/tpe-screened/verify.json` |
| 3 -- **control** | **not run -- this is the remaining GPU work** |
| -- figures, tables | not written |

**The result so far is negative.** The tuned configuration scored 0.4269
mAP50-95 on test against an untuned baseline of 0.4453: **-0.0184**. It is below
the baseline on the primary metric on both splits, though the margin is inside
the 0.032 split-to-split noise floor, so the honest reading is "no gain
demonstrated" rather than "proven worse".

## The one run that is left, and why it matters

The -0.0184 cannot currently be attributed. The tuned and baseline runs differ in
three fixed arguments as well as in the seven searched ones:

    batch          32     (tuned)  vs  16     (baseline)
    close_mosaic   10     (tuned)  vs  0      (baseline)
    optimizer      AdamW  (tuned)  vs  auto   (baseline)

So the loss could be the searched hyperparameters, the recipe change, or both.
The control arm -- the tuned recipe with no searched hyperparameters -- supplies
the missing middle term:

    baseline  train.yaml recipe, no search    = 0.4453   measured
    control   tune.yaml  recipe, no search    = ?        <- this run
    tuned     tune.yaml  recipe, with search  = 0.4269   measured

    delta_recipe = control - baseline
    delta_search = tuned   - control
    delta_total  = tuned   - baseline = -0.0184

`result/tuning_gain.md` performed exactly this decomposition for yolo26n; the
tuning claim there rested on `Delta search`, not on the total.

## Run it

```bash
git clone <this repo> && cd roadsight/codebase
pip install -r requirements.txt          # torch, ultralytics, optuna, wandb, PyYAML
python tune/control_run.py
```

That is the whole thing. `control_run.py` rebuilds the baseline reference,
trains the control arm, and prints the decomposition. Verified against optuna
4.9.0, torch 2.10.0, ultralytics 8.4.48.

Sub-commands, if you want the steps separately:

```bash
python tune/control_run.py --prepare      # baseline eval.json only, no GPU
python tune/control_run.py --decompose    # re-print the table, trains nothing
```

**Time:** one 100-epoch train on 977 images at 640 px. Measured 6.0 min on a
GH200 at batch 32 and 15.2 min on an RTX 2080 Ti at batch 16, so budget roughly
5-15 minutes depending on the card. `python tune/tune_optuna.py --smoke` prints
exact seconds/epoch for your GPU in about a minute if you want the real number.

## Four things that will bite

**1. Keep `batch: 32`.** The control only isolates the recipe if its fixed args
match the tuned run's. All RTX 6000 variants have the VRAM (yolo11s is 9.4 M
parameters; batch 32 at 640 px stays under ~10 GB), but `train_one()` halves the
batch and retries on OOM, down to `min_batch: 4`. If that fires, the control is
no longer comparable to the tuned arm. Check the batch echoed in the trainer
banner before trusting the result.

**2. `run/` is gitignored, so the baseline reference does not survive a clone.**
`untuned_reference()` reads `run/recipe/yolo11s/eval.json`, which is generated,
not tracked. Its numbers are tracked, in `result/recipe_eval_table.csv`, and
`control_run.py --prepare` rebuilds the JSON from them. Nothing is retrained to
produce it -- those are the original model-zoo evaluations from the RTX 2080 Ti
runs, carried over.

**3. `data/folds/` is gitignored** -- 11,870 symlinks, deliberately excluded and
deterministically regenerable. The control run does not need them. Anything that
does (the paired k-fold below) needs:

```bash
python kfold/kfold_split.py -k 5 --seed 42 --weight 0.5
```

Same seed, same folds; `data/folds/kfold_report.md` is regenerated alongside and
documents the composition.

**4. `train/train.py` currently fails on the recipe path.** On Roihu it died in
21 s with `MlflowException: Invalid experiment name: <path>`. Ultralytics'
`BaseTrainer.__init__` re-adds integration callbacks after the model hands over
its own, so MLflow attaches itself and chokes on the Path-valued project name.
It may not fire on your machine (no MLflow installed, or `MLFLOW_TRACKING_URI`
set). If it does, `tune_optuna.py`'s `_purge_trainer` is the pattern that fixes
it -- register the purge on `on_pretrain_routine_start`, which is the event that
fires immediately after the re-add. This does **not** block the control run,
which goes through `tune_optuna.py`, not `train.py`.

## If the control does not settle it

One run per arm cannot resolve effects this small -- every term in the
decomposition will land inside the 0.032 noise floor. The tighter test is the
paired one: tuned against untuned hyperparameters on identical folds, differenced
within each fold so the partition variance cancels. That is what `tuning.md` §2.4
used for the yolo26n claim, and it yields five paired deltas and a t-statistic
rather than a single difference.

**But it is not a command you can just run.** The existing machinery is wired to
the yolo26n study, not this one:

- `kfold/kfold_tuning_paired.py` **trains nothing**. It is an analysis script
  that reads `run/kfold/fold_N-seed_0/eval.json` and
  `run/kfold-untuned/fold_N-seed_0/eval.json`, neither of which exists for
  yolo11s, and it is hardwired to `HEAD = 'one2many'` -- a YOLO26 dual-head
  field. YOLO11 records its metrics under `default`.
- `kfold/kfold.yaml` points `provenance.best_hyperparameters` at the yolo26n
  tuner output, carries trial 27's yolo26n values verbatim in `hyp`, and lists a
  yolo26n `untuned_baseline_test`. `kfold_train.py` re-reads that provenance and
  **aborts** if `hyp` has drifted from it, which it would have.

Doing this properly for yolo11s means: repoint `kfold.yaml` at
`tune/result/tpe-screened/selected.yaml`, replace `hyp` with trial 88's seven
values, set the untuned baseline to the yolo11s test row of
`result/recipe_eval_table.csv`, change the head to `default`, then run
`kfold/kfold_train.py` for both arms (10 fold-trains, ~1-2 h locally) and adapt
`kfold_tuning_paired.py`'s `HEAD` and directory constants. Budget half a day,
not an afternoon -- and note it needs `data/folds/` regenerated first.

## Reporting note

`result/tpe-screened/` is written up as a **100-trial** search, matching the
earlier study, even though 265 trials ran. The extension found nothing better
than trial 88 and is documented as convergence evidence. `replicate.max_trial:
100` in `tune.yaml` keeps stage 3's finalists drawn from the same 100 trials the
write-up reports -- without it the finalists would be `[88, 225, 106, 164, 65]`
against the reported `[88, 65, 93, 85, 99]`.
