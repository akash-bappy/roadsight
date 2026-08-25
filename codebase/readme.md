# RoadSight Training Code

This folder contains the model training, tuning, and evaluation scripts used for road intersection detection with Ultralytics YOLO.

## What Is In This Folder

- train.py: Baseline training for selected model variants.
- kfold_split.py: Builds the site-grouped stratified K-fold trees under data/folds.
- kfold_train.py: K-fold cross-validation training, evaluation, and aggregation.
- kfold.yaml: K-fold configuration, holding the tuned hyperparameters.
- season/: Self-contained cross-season work — season_split.py + season_val.py
  (per-season evaluation of one pooled checkpoint), loso_split.py + loso_train.py
  + loso.yaml (leave-one-season-out validation, which trains), the tuned
  checkpoint, and result*/ with the tables and figures.
- tune_wandb.py: Hyperparameter sweep with Weights and Biases.
- tune/tune.yaml: Sweep search space configuration (with tune/tune.py).
- bench/: Self-contained edge benchmark — bench.py, the tuned checkpoint, and
  result/ with one CSV + Markdown table per board. Copy this folder to the device.
- requirements.txt: Python dependencies for these scripts.
- clear.sh: Utility cleanup script.
- run/: Output directory for experiment artifacts.

## Prerequisites

- Python 3.9+ recommended.
- NVIDIA GPU + CUDA for practical training speed.
- Dataset prepared in YOLO format under ../data.
- A W&B account for experiment tracking.

## Setup

From the code directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
wandb login
```

## Data Expectations

Training scripts expect a dataset YAML file at:

- ../data/data.yaml

For k-fold training, the fold trees must exist at:

- data/folds/fold_0/data.yaml
- ...
- data/folds/fold_4/data.yaml

If they are missing, build them with `python kfold_split.py`.

For cross-season validation, the per-season slices must exist at:

- data/season/val/{summer,winter,autumn}/data.yaml
- data/season/test/{summer,winter,autumn}/data.yaml

If they are missing, build them with `python season_split.py`. Both data/folds
and data/season are generated symlinks and are gitignored; rebuild rather than
commit them.

## Baseline Training

Run:

```bash
python train.py
```

Notes:

- The script currently trains variants listed in variants (default is only s).
- It uses Ultralytics YOLO and logs to W&B project Road-Intersection-rtx2080.
- Main hyperparameters are set inside train.py (epochs, augmentation, lr, batch size).
- Outputs are written under run/baseline.

## K-Fold Cross Validation

Build the folds once, then train:

```bash
python kfold_split.py -k 5 --seed 42 --weight 0.5
python kfold_train.py
```

Notes:

- Configuration is `kfold.yaml`. It carries the tuned hyperparameters from the
  100-trial `tune/tune.py` search verbatim; `kfold_train.py` re-reads the tuner's
  `best_hyperparameters.yaml` and aborts if the two have drifted apart. Pass
  `--no-provenance-check` to run a deliberate variant.
- Folds are discovered from `data/folds/`, not from a `k:` setting, so the config
  cannot claim a fold count the tree does not have.
- The 229 test images are held out of every fold, so all K checkpoints are scored
  on the same unseen split. **That test row is the reported result.** Per-fold
  validation mAP is also recorded, flagged as a selection statistic, because
  `best.pt` is chosen on it.
- Both YOLO26 heads are evaluated on every split; `common.primary_head`
  (`one2many`, the NMS head we deploy) picks which one the tables quote.
- Per-fold outputs go to `run/kfold/fold_i-seed_s/`. Aggregation runs
  automatically at the end and writes `run/kfold/kfold_summary.json`,
  `run/kfold/kfold_table.csv`, and a booktabs table at
  `paper/fig/results/table_kfold_results.tex`. There is no separate merge step.
- The console verdict compares the fold mean against the untuned baseline and
  says outright whether the difference clears the fold-to-fold standard
  deviation. A gain smaller than the spread is reported as a tie.

Useful flags:

```bash
python kfold_train.py --folds 0,3      # resume a killed sweep
python kfold_train.py --seeds 0,1,2    # add optimisation variance (3x wall clock)
python kfold_train.py --eval           # re-aggregate existing checkpoints
```

## Cross-Season Validation

Evaluation only — nothing is trained. One already-trained checkpoint is scored on
each season separately, because a single pooled mAP can hide a season the
detector is bad at.

```bash
cd season
python season_split.py            # builds data/season
python season_val.py
```

`codebase/season/` is self-contained:

```
season/
  season_split.py             builds the per-season slices in data/season
  season_val.py               the evaluation
  season.yaml                 its configuration
  loso_split.py               builds the LOSO fold trees in data/loso
  loso_train.py               the LOSO experiment (this one TRAINS)
  loso.yaml                   its configuration
  best.pt                     the tuned checkpoint, copied from run/tune/
  best_hyperparameters.yaml   the search result that produced it
  tune_verify.json            the figures tune/tune.py published for it
  result/                     season_val.py tables and figures
  result_loso/                loso_train.py tables and figures
```

Everything needed to re-run and audit the evaluation is in that folder except the
images, which stay under `data/` and are shared. `best.pt` is copied rather than
symlinked so the folder survives `run/` being cleaned.

Notes:

- `season_split.py` slices the **existing** val and test splits by the `season`
  field of `metadata.json`. It moves no image between splits: the three val cells
  partition `data/valid` exactly and the three test cells partition `data/test`
  exactly, verified at build time. A per-season row and the pooled row therefore
  describe the same images.
- **This is not leave-one-season-out.** Every score comes from one checkpoint
  trained on all three seasons, so these rows say how well it does on each
  season, not how it would do on a season it had never seen. Site recurrence
  across seasons is not leakage here — the model never trained on any val or
  test image. For the unseen-season question, see the LOSO section below.
- The pooled row is measured alongside the cells and checked against
  `tune_verify.json`. If it stops reproducing, the `val:` settings have drifted
  and the per-season rows are on a different scale than the published figure.
- Cells are 57-103 images. Per-season means are usable; per-class per-season AP
  is thin, marked in the tables and hatched in the figures (`test/autumn` has 7
  roundabout instances).
- The `val` rows are a selection statistic — `best.pt` was chosen on that split —
  and are labelled everywhere they appear. Quote test.
- Outputs in `season/result/`: `season_summary.json`, `season_table.csv`,
  `table_season_results.tex`, and five figures as PNG + PDF + a companion JSON of
  the plotted numbers. The `.tex` and its JSON are also copied to
  `paper/fig/results/`, where the manuscript's `\input{}` points; set
  `paper_dir:` to null in `season.yaml` to stop that.
- Add checkpoints under `models:` in `season.yaml` to score more than one — it
  costs seconds, not a training run. The untuned baseline is there commented out.

Useful flags:

```bash
python season_val.py --splits test           # test only
python season_val.py --seasons winter        # one season
python season_val.py --weights path/to/best.pt --name my-run
```

## Leave-One-Season-Out (LOSO) Validation

The experiment the section above cannot be. **This one trains.** Three folds, one
per season: each trains the tuned recipe from scratch on the other two seasons and
is tested on the held-out one, so the test season is genuinely out of distribution.

```bash
cd season
python loso_split.py              # builds data/loso (once)
python loso_train.py              # 3 seasons x 3 seeds ~ 3.5 h on the 2080 Ti
```

Notes:

- `loso_split.py` **discards** the train/valid/test partition and regroups all 1416
  images by season. That partition exists to give one pooled model an unbiased test
  set; a fold retrains from scratch, so keeping it would waste 70% of each held-out
  season on a split no LOSO model may see.
- The held-out season reaches the model through **no** door. The quiet one is
  validation: Ultralytics selects `best.pt` on the val set, so the val slice is
  carved out of the two *training* seasons only, with `kfold_split`'s site-grouped
  stratified assigner. Every invariant is verified at build time and violations
  raise rather than warn.
- Three numbers per fold. `plain` (the whole held-out season) is the headline;
  `matched` is the held-out season's valid+test images, which the **pooled**
  checkpoint never trained on either, so both models can be scored on identical
  images; `val` is in-distribution and a selection statistic, marked as such
  everywhere.
- **Capture site is out of scope.** The held-out axis is season and only season.
  13 of 62 sites appear in more than one season and those images stay in the test
  set, because a drone surveying a road network flies over the same junctions in
  February that it flew in July — site recurrence across seasons is the deployment
  condition, not contamination. A fourth pass, `strict`, drops them; it is built
  and available but absent from `variants` in `loso.yaml`. Putting it back costs
  one eval pass and no retraining.
- Site **is** controlled inside each fold: no capture site spans the train/val
  boundary, where both sides are the same two seasons and orbit frames of one
  junction are genuine near-duplicates. That is enforced at build time and is
  unrelated to the scope decision above.
- The pooled control is **re-measured** on `matched` under the same `val:` settings
  rather than quoted from `season/result/`, and the paired difference is the
  seasonal generalisation gap.
- Three seeds per fold, unlike k-fold's one: there are only three LOSO folds and
  they differ in both training and test data, so fold spread confounds season
  difficulty with run-to-run noise. Seeds measure that noise directly, and every
  spread verdict is reported against it.
- Read `caveats` in the summary before quoting anything. Unequal training pools
  (806-1030 images), three folds is three points, and `hyp` was tuned on a pooled
  split containing every held-out season.
- Outputs in `season/result_loso/`: `loso_summary.json`, `loso_table.csv`,
  `table_loso_results.tex`, and two figures as PNG + PDF + a companion JSON. The
  `.tex` and its JSON are copied to `paper/fig/results/` as well.

Useful flags:

```bash
python loso_train.py --seasons winter --seeds 0   # one fold, to smoke-test
python loso_train.py --eval                       # re-aggregate, no training
python loso_train.py --no-pooled                  # skip the paired control
python loso_split.py --dry-run                    # fold sizes, no links written
```

## Hyperparameter Tuning (W&B Sweeps)

Run:

```bash
python tune_wandb.py
```

Notes:

- Sweep settings come from tune/tune.yaml.
- The script creates a sweep and runs an agent for number_of_trials.
- It trains from a model config (yolo11s.yaml) and logs each run to W&B.
- Sweep outputs are saved under run/tune.

## Benchmarking

Run this **on the target board** — Raspberry Pi 5, Jetson Orin Nano/NX — not on the
training machine.

```bash
cd bench && python bench.py
```

`codebase/bench/` is self-contained and is what you copy to the device:

```
bench/
  bench.py                    the benchmark
  best.pt                     the tuned checkpoint, copied from run/tune/
  tune_verify.json            what that checkpoint scored on the training box
  result/                     one CSV + one .md PER BOARD  <- outputs land here
```

`best.pt` is the one `.pt` the repo tracks — `.gitignore` excludes `*.pt` and
then re-includes `/codebase/bench/best.pt`, because the folder is copied to the
board as a unit and the weights have to travel with the script that measured
them. No `best_hyperparameters.yaml` here: lr0 and mosaic cannot change an
export's size or latency, so it would be a file nobody reads.

It imports nothing from the rest of the repo, so the board needs only this folder
plus the dataset. `--data` defaults to `../data/data.yaml`, which resolves inside
the checkout; point it elsewhere on a device where you copied only this folder.

Notes:

- **Results are named after the detected board**, not timestamped:
  `result/raspberry-pi-5.csv`, `result/orin-nano.csv`, `result/jetson.md`. One
  stem per device, so the paper's multi-device table is `result/*.csv`. Board
  detection reads the device-tree model string and falls back to the hostname.
- Re-running on the same board replaces that board's files, moving the previous
  pair to `result/archive/<board>-<timestamp>.*` first. An edge sweep is slow
  enough that a silent overwrite would hurt.
- Each precision (FP32 / FP16 / INT8) is a separate `benchmark()` call, because
  `half=` and `int8=` are flags rather than a mode.
- mAP is scored on the **test** split by default, matching the accuracy tables.
  `benchmark()` has no `split=` argument and always validates `val:`, so bench.py
  writes a copy of the data yaml whose `val:` key points at the test images.
- No subprocess isolation: `benchmark()` catches Python exceptions per format, so
  a failed export becomes a row, but a hard crash (segfault, OOM-killer) takes
  the process down. Re-run the rest with `--format <name>`.
- The results header records the checkpoint's md5, computed from the file, and
  the reference accuracy from `tune_verify.json`. `benchmark()` validates at
  batch=1 conf=0.001 and lands ~0.013 below the published figure for *every*
  format including PyTorch, so compare formats against each other and against the
  PyTorch row — not against the paper's number.
- "Inference time (ms/im)" excludes pre/postprocessing. That matters against
  YOLO26: its NMS-free head spends ~0.1ms postprocessing where the other
  families spend 1.2-1.6ms, and this column does not show it.

Useful flags:

```bash
python bench.py --precisions 32 8      # skip FP16
python bench.py --format engine        # one format only
python bench.py --imgsz 640 --device cuda:0
python bench.py --split val            # default is test
```

## Important Path Configuration

Several scripts include absolute paths from a specific machine (for example /home/ubuntu/...).

Before running on your environment, review and update path variables in:

- train.py
- kfold_train.py

Recommended approach:

- Replace hardcoded roots with dynamic paths based on __file__ where possible.
- Keep relative references to ../data and ./run for portability.

## Common Outputs

- Weights: best.pt and last.pt inside each run folder.
- Metrics: results.csv and validation metrics from Ultralytics.
- Visuals: confusion matrices, curves, and prediction samples in run subfolders.

## Troubleshooting

- Benchmark crashed mid-sweep: re-run the remaining formats with `--format <name>`;
  whatever completed is already in `bench/result/<board>.csv`.
- Out-of-memory (CUDA): both train.py and kfold_train.py halve the batch and retry
  down to `min_batch`. A fold that fell back is flagged in the k-fold summary,
  because it is no longer strictly the tuned config.
- Missing fold files: run `python kfold_split.py` to rebuild data/folds/.
- W&B errors: run wandb login and verify network access.
- Slow first epoch: expected due to dataset/cache initialization.

## Suggested Workflow

1. Verify dataset structure and YAML files in ../data.
2. Run baseline training with train.py.
3. Run sweep tuning with tune/tune.py if further optimization is needed.
4. Run k-fold training to put error bars on the tuned result before reporting it.
5. Run cross-season validation to check no season is being hidden by the average.
