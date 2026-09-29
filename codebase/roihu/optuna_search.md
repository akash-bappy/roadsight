# Distributed Optuna search on Roihu

How `tune/tune_optuna.py` runs as a Slurm array across Roihu's GH200 nodes, what
it costs in billing units, and the order the pre-flight steps have to happen in.

Assumes [`roihu_setup.md`](roihu_setup.md) §§1-7 — SSH and the 24 h certificate,
VSCode Remote-SSH, the GitHub key, the dataset, `module load python-pytorch/2.10`,
the partition table, and `--account=project_XXXXXXX`. None of that is repeated
here.

---

## 1. Why this exists beside `tune/tune.py`

`tune/tune.py` runs Ultralytics' genetic `Tuner`. [`tune/tuning.md`](../tune/tuning.md)
§2.1 permutation-tests it over 20,000 shuffles at **p = 0.503** and **p = 0.988**:
it did no better than a random reordering of its own trials, and worse than plain
random sampling at the same budget.

§5 ranks the causes, and the sampler is *last*. The largest is the objective:

> Ultralytics fitness = box mAP50-95, read back out of `best.pt` — the **maximum
> over ~100 noisy epochs**, scored on one fixed 210-image val split.

The maximum of a noisy sequence is upward-biased by construction, and the split is
small enough that the search optimises its idiosyncrasies. The val→test gap on this
dataset is ~0.033 mAP50-95, **larger than the entire gain being searched for**.

That is structural rather than a setting: `Tuner` reads fitness from the
checkpoint, so a fold-averaged objective requires writing the trial loop. That is
all `tune_optuna.py` is. Per `tuning.md` §5, Optuna buys **the objective and a
smaller space, not a better search algorithm** — do not expect the sampler alone
to rescue anything.

What it adds:

| | `tune.py` | `tune_optuna.py` |
|---|---|---|
| objective | max epoch, 1 val split | mean over K folds, mean of last N epochs |
| space | 25 genes | 8 by default (`optuna.include`) |
| parallelism | 1 GPU | N-way Slurm array over one shared study |
| gene effects | one-off script | `--finalize` prints fANOVA + PedANOVA |

Both read **one `tune.yaml`**. `tune.py` uses `tuner:`, this uses `optuna:`, and
both use `train:` and `space:` — so the two searches cannot drift into training
different models or searching different ranges, which is what keeps them
comparable.

---

## 2. What it costs, and why you should not start the real search yet

Roihu bills **200 BU per GPU-hour**
([docs.csc.fi/computing/hpc-billing](https://docs.csc.fi/computing/hpc-billing/)).
Confirmed empirically: job `868812` ran 32 s on one GH200 and cost 2 BU
(0.0089 h × 200 = 1.8). Check the balance with `csc-projects`.

**Measured** on a GH200 with the calibration job in §3 (job `883235`, 5 workers x
1 trial x 5 folds, yolo11s at 977 images, batch 16):

```
marginal      5.48 s/epoch
fixed startup 11 s per fold-train
=> a 100-epoch fold-train is ~9.3 min = 31 BU
```

Note *marginal* s/epoch, from the gaps between epoch-end timestamps. Total wall
divided by epoch count is not the same number -- it folds in the fixed startup and,
at a 10-epoch smoke run, overstates a 100-epoch train by nearly 2x. The first
version of this calibration made exactly that mistake and reported 31.7 s/epoch.

| Configuration | fold-trains | GPU-h | BU |
|---|---|---|---|
| 100 trials x 5 folds | 500 | 78 | 15,500 |
| 70 trials x 5 folds | 350 | 54 | 10,900 |
| 100 trials x 2 folds | 200 | 31 | 6,200 |
| 100 trials x single val | 100 | 15.5 | 3,100 |

Check the balance with `csc-projects` before committing to any of these.

Selection bias from taking the best of N trials on a noisy objective grows as
`sigma_K * sqrt(2 ln N)`, where `sigma_K = FOLD_STD/sqrt(K)` and
`FOLD_STD = 0.0196` (`tuning_gain.py:53`). The real effect to beat is
`tuning.md` §2.4's paired k-fold gain, **+0.0289 mAP50-95**:

| K folds | sigma_K | best-of-50 | best-of-100 | best-of-300 |
|---|---|---|---|---|
| 1 | 0.0196 | 0.055 | 0.059 | 0.066 |
| 2 | 0.0139 | 0.039 | 0.042 | 0.047 |
| 3 | 0.0113 | 0.032 | 0.034 | 0.038 |
| **5** | **0.0088** | **0.025** | **0.027** | 0.030 |

Any cell above ~0.029 means the search is expected to "find" a winner from noise
alone that looks as good as the real effect. **Only K = 5 gets under it.** And
because the bias grows with `sqrt(ln N)`, going 50 -> 300 trials moves it by ~0.005
while multiplying cost 6x.

The calibration run corroborates `FOLD_STD` independently: its best trial scored
0.3719 / 0.3866 / 0.3573 / 0.3327 / 0.3503 across the five folds, **std 0.0206**
against the 0.0196 measured by the k-fold sweep. The fold spread is real, it is
the size the repo already says it is, and it is what a K-fold mean divides down.

### Feed the GPU before optimising anything else

The first version of this plan spent a lot of effort on statistics and none on
throughput, which had the larger error in it. `tune/bench_throughput.py` on a
GH200 (job `888212`, yolo11s, imgsz 640, `nbs: 64` held, deterministic):

| batch | s/epoch | peak GB | vs b16 | BU per 100-epoch fold-train |
|---|---|---|---|---|
| 16 | 5.01 | 3.7 | 1.00x | 29 |
| **32** | **3.27** | **7.3** | **1.53x** | **19** |
| 64 | 2.78 | 14.2 | 1.80x | 16 |
| 128 | 2.46 | 28.0 | 2.04x | 14 |

At batch 16 the job was using **3.7 GB of a 120 GB GPU**. Because `nbs: 64` holds
the optimizer's effective batch constant, raising `batch` changes the number of
forward/backward passes per step and the BatchNorm statistics -- not the update
rule, the learning rate, or the loss normalisation.

`batch: 32` is now the default. Not 64 or 128, deliberately: 32 is the top of the
[8, 32] range over which the yolo26n search measured batch to have no fitness
effect (corr = -0.09), so it is covered by evidence. Anything above is
extrapolation and wants a paired 5-fold check first.

Turning `deterministic: false` buys a further ~11% and is NOT taken: fixed seeds
are what make trials comparable, and 11% is not worth adding noise to an objective
this noise-limited.

### Making it affordable: prune at fold granularity

500 fold-trains is ~15,500 BU and does not fit. The saving does **not** come from
a cheaper partition — Roihu bills a flat 200 BU/GPU-hour and there is no smaller
GPU tier — so it has to come from not finishing trials that cannot win.

The calibration run's 25 fold-trains say that is safe. Ranking trials by a partial
fold mean, against their own final 5-fold mean:

| after | rank agreement with the 5-fold mean |
|---|---|
| 1 fold | rho **+0.90** |
| 2 folds | rho **+1.00** |
| 3 folds | rho +1.00 |

Read that honestly: n = 5 trials, and the +0.90 is carried by one catastrophic
config (0.060 vs ~0.33) that was last after a single fold. Among the four *good*
trials, one fold does **not** order them reliably. So fold screening kills losers
cheaply and does not finely rank contenders — which is exactly, and only, what a
pruner has to do.

Whether that pays was simulated over the measured noise (each fold score is
`theta_i + N(0, FOLD_STD)`, `FOLD_STD = 0.0196`), 2,000 replicates of a 100-trial
search:

| policy | fold-trains | BU | saving | regret | P(picks best) |
|---|---|---|---|---|---|
| none, 5 folds always | 500 | 15,500 | — | 0.0040 | 53% |
| median cut from fold 2 | 309 | 9,600 | 38% | 0.0041 | 52% |
| quartile at fold 1, median after | 271 | 8,400 | 46% | 0.0042 | 52% |
| **median from fold 1** | **238** | **7,400** | **52%** | **0.0039** | **53%** |

`regret` is the true quality given up against the best config in the pool.
**Pruning is close to free**: it halves the bill and moves regret by less than the
Monte Carlo error. It holds across dud rates from 2% to 30% (worst case +0.0002).

The reason is worth internalising. Selection error is dominated by noise in the
5-fold mean itself (`sigma_5 = 0.0088`), not by pruning — the configs a fold cut
discards were never going to be selected anyway.

#### What the pruner actually did, versus what was simulated

The simulation is optimistic. A 24-trial x 5-fold run with the policy enabled
(job `884999`) pruned 5 of the 10 trials that were *eligible* — the 50% cut rate
at fold 1 the model predicts — but the realised saving among those was **40%, not
52%**, because every survivor then ran all five folds. None were cut at folds 2-4.

The reason is the reference pool. `MedianPruner` compares against COMPLETE trials
at the same step, and with only a handful of completions the median at steps 2-4 is
too thin and noisy to cut anything. In a 100-trial run that pool is much larger and
intermediate cuts should fire more, so the true rate sits somewhere between the two:

| | folds/trial | 100 trials | BU |
|---|---|---|---|
| simulated | 2.4 | 240 | 7,400 |
| **measured, extrapolated** | **2.4 - 3.0** | **280 - 330** | **8,700 - 10,200** |
| unpruned | 5.0 | 500 | 15,500 |

Against an 11,000 BU balance the pessimistic end is uncomfortably tight once the
`--verify` retrain is added. **Budget 80 trials, not 100** (~7,800 BU at the
midpoint) and raise it only if the observed rate lands at the optimistic end. The
study resumes from its journal, so extending a finished search costs nothing but
another `sbatch` — the reverse is not true.

Two caveats on the measurement itself: the calibration ran 8 epochs, not 100, so
scores were low and noisier relative to signal; and `n_startup_trials: 15` meant
pruning was inactive for the first 15 of 24 trials, which is why the *overall*
saving on that job was only 13%.

One bug this surfaced: `should_prune()` was being consulted after the **last**
fold too, where the work is already bought. One trial ran all five folds and was
still recorded PRUNED — value discarded, and no longer counted toward the pruner's
reference distribution or the importance analysis. Fixed; the check is now skipped
on the final fold.

Note the last column. **Even at full price, a 5-fold search picks the genuinely
best config in its own pool only about half the time.** That is not an argument
against pruning; it is the same point `tuning.md` §5 makes about the objective,
and it is why the money belongs in folds rather than in more trials.

Two settings this forces, both of which are silent money leaks if missed:

- `pruner.n_warmup_steps` is an **epoch**-scale number. In folds mode `step` is a
  fold index of 0..4, so the shipped default of 50 can never fire: the search pays
  full price while appearing to prune. `folds` mode reads its own
  `n_warmup_steps_folds` keys, and `build_pruner()` warns if they are set too
  high to fire.
- `MaxTrialsCallback` must count **COMPLETE + PRUNED**. A pruned trial still ran
  a fold-train and still cost money; counting only completions means `trials: 100`
  keeps starting trials until 100 *survive*, which at the ~30% completion rate
  pruning produces is ~330 starts and ~3x the money.

TPE needs no change: Optuna >= 4 hard-codes `states = (COMPLETE, PRUNED)` in its
TPE sampler, so pruned trials still inform the model at their last reported fold
mean. The `consider_pruned_trials` flag that used to control this was removed in
4.0 and raises `TypeError` on the 4.9 in `python-pytorch/2.10`.

**Result, both levers together: 100 trials x 5 folds for ~26 GPU-h = ~5,200 BU,
against ~72 GPU-h / ~14,400 BU at the original batch 16 with no pruning.** On 8
workers that is ~3.3 h of compute plus queue time.

### What was considered and rejected

- **Fewer epochs per trial (search at 50, retrain the winner at 100).** Rejected
  on a confound rather than on cost: `warmup_epochs` and `lr0` are *in the search
  space*, and both interact with schedule length, so a 50-epoch search optimises
  a warmup for a run length the final model never uses. The epoch-level rank
  agreement measured on the calibration curves is also weak exactly where it
  would need to be strong (rho +0.75 at 6/13 epochs, only +0.92 by 10/13).
- **Epoch-level pruning inside a fold.** `tuning.md` §3 already measured this on
  46 full-length trials and it does not pay: rho is 0.196 at epoch 10 and 0.507 at
  50, so a cut early enough to save money kills good configs, and by the time
  ranking is trustworthy (epoch 50-70) there is little left to save. Kept
  available for `single` mode, still off.
- **A smaller model (yolo11n) as a proxy.** Hyperparameter optima do not transfer
  reliably across capacity, and the whole point of the exercise is a number that
  survives to the real model.
- **Fewer trials (50 x 5 folds = 7,750 BU).** This also fits, and it is the
  fallback if pruning misbehaves. It is strictly worse than pruned-100 at the same
  price: same cost, half the configurations examined.

So the parallelism is worth far more spent on **folds than on trials**, and the
sensible sequence is:

1. **Calibrate** (~100 BU) — done, numbers above. Re-run it if the model, batch
   size or image size changes, since every budget figure hangs off that constant.
2. **Pick a configuration that fits the balance.** Prefer spending on folds over
   trials: 70 x 5-fold (10,900 BU) beats 100 x 2-fold (6,200 BU) scientifically,
   because the latter's selection bias (0.042) still exceeds the real effect.
3. **Search**, then `--finalize` and `--verify`.

---

## 3. Pre-flight, in order

Every step is on the **login node**, and all of it is free except the last.

```bash
module load python-pytorch/2.10
cd ~/roadsight/codebase
```

**1. Build the folds.** `data/folds/` is gitignored and does not exist on a fresh
checkout. The fold-averaged objective needs it, and `discover_folds()` fails loudly
rather than silently falling back to the single split.

```bash
python3 kfold/kfold_split.py -k 5
```

> Rebuilding `rmtree`s `data/folds/` first. Never re-run it while a search is in
> flight — every in-progress trial is reading those symlinks.

**2. Pre-download the checkpoints.** Ultralytics' `check_amp()` fetches
`yolo11n.pt` into the CWD if it is missing. Sixteen workers doing that at once
gives a partial file, and it fails outright if the compute nodes have no egress.

```bash
python3 -c "from ultralytics import YOLO; YOLO('yolo11s.pt'); YOLO('yolo11n.pt')"
ls -l yolo11s.pt yolo11n.pt
```

**3. Log in to W&B.** Runs are written offline on the compute nodes, but the
credential is needed for `wandb sync` afterwards. `$HOME` is shared across nodes,
so once is enough.

```bash
wandb login          # key from https://wandb.ai/authorize
wandb login --verify
```

**4. Point the output at /scratch.** `$HOME` is a 15 GB quota; a fold-averaged
search writes tens of GB of checkpoints. `/scratch/project_XXXXXXX` is 250 GB and
shared across compute nodes, which the study journal also requires.

```bash
mkdir -p /scratch/project_XXXXXXX/tune-optuna/logs
mkdir -p run && ln -sfn /scratch/project_XXXXXXX/tune-optuna run/tune-optuna
```

> `/scratch` has a **180-day cleanup**. Copy `study_summary.json`,
> `best_hyperparameters.yaml` and `verify.json` back into the repo when a search
> finishes — they are small, and they are the result.

**5. Seed the study.** Creating it once here means every array worker takes the
pure-load path instead of racing to create it.

```bash
python3 tune/tune_optuna.py --create-only
```

**6. Calibrate** — the only step that costs anything, ~100 BU for the form below:

```bash
sbatch -p gpumedium -t 00:30:00 --array=0-4 \
  --export=ALL,OPTUNA_ARGS="--smoke --mode folds --n-trials 1 --epochs 12 --safety-margin-min 3" \
  roihu/tune_optuna.sbatch
```

Five workers, one 5-fold trial each. Three things about that command are not
obvious and each one cost a failed submission to find:

- **Not `gputest`.** Its association caps at `MaxSubmit=2, MaxJobs=1`
  (`sacctmgr show assoc user=$USER`), so any array wider than 2 is rejected with
  `AssocMaxSubmitJobLimit`. `gpumedium` allows 100/50.
- **`--safety-margin-min 3`.** The configured default (30 min) is sized for a
  5-fold 100-epoch trial. Applied to a 30-minute calibration job it consumes the
  entire walltime, and every worker correctly but uselessly declines to start.
  The margin is now capped at half the allocation, but pass it explicitly here.
- **`--smoke` writes to a separate `-smoke` study.** Smoke trials run at a
  fraction of the epoch budget, so their objective values are not comparable to a
  real trial's; seeding TPE with them would bias the real search silently.

Read the log for:

- `torch.cuda.is_available()` is true and the GPU is a GH200;
- both workers joined **one** study without corrupting the journal;
- whether W&B reached `api.wandb.ai` from the compute node — if it did, you can
  set `optuna.wandb.mode: online` in `tune.yaml` for live dashboards;
- the **`CALIBRATION` block**, which prints marginal s/epoch, fixed startup, and
  the projected BU for 2- and 5-fold searches at 100 trials.

Put those numbers back into §2 before deciding anything.

`--export` writes `trials.csv` and `trials.json` (one row per trial, one column
per hyperparameter, pruned trials included with the fold count they reached). It
is read-only and safe to run **while the search is live**, which `--finalize` is
not -- finalize fails stale RUNNING trials and deletes checkpoints. Use it for
mid-search analysis:

```bash
python3 tune/tune_optuna.py --export
```

Then clean up:

```bash
rm -rf /scratch/project_XXXXXXX/tune-optuna/RoadSight-optuna-yolo11s-smoke
```

---

## 4. Running the search

```bash
sbatch roihu/tune_optuna.sbatch
```

**The array is the parallelism.** One task = one GH200 = one worker; all workers
join one study over `journal.log`, so `--array=0-15` is a 16-way search. The
`%16` throttle matches `gpumedium`'s `MaxNodes=4` (16 GPUs) — a wider array just
queues.

`JournalStorage` with a symlink lock is used rather than SQLite: Optuna's own docs
warn against SQLite on NFS-style filesystems, and `/scratch` is Lustre.
`os.symlink` is atomic there.

**Resuming is automatic**, the same way `tune.py`'s is. The study directory and
its journal are stable across invocations, so re-submitting the same script
replays the journal and continues. There is no resume flag. To start clean, change
`optuna.study` in `tune.yaml` or move the study directory aside.

**Checking progress**, free, from the login node:

```bash
python3 tune/tune_optuna.py --create-only     # counts by state + best so far
squeue --me
tail -f /scratch/project_XXXXXXX/tune-optuna/logs/optuna-*_0.out
```

**Why the script respawns itself.** Ultralytics accumulates module-level state
across `YOLO()` instantiations, so each worker exits every
`optuna.worker.trials_per_process` trials and the sbatch loop starts a fresh
interpreter. Exit code `3` means "nothing left to start" and breaks the loop; `0`
means "recycled, run again"; anything else stops rather than crash-looping for
36 hours.

**Walltime safety.** Optuna checks its timeout only *between* trials, so
`optuna.worker.safety_margin_min` must exceed one whole trial — K folds, not one
train. Too small and the last trial is SIGKILLed mid-flight and left permanently
`RUNNING` in the study; `--finalize` cleans those up, but the GPU time is gone.

---

## 5. W&B

Runs are **offline by default**: CSC compute nodes commonly have no outbound
internet, and an online run there hangs rather than failing fast. Each worker
writes to its own `$WANDB_DIR` — a shared staging directory under 16 concurrent
writers on Lustre is a contention problem.

Upload from the login node when the job finishes:

```bash
wandb sync /scratch/project_XXXXXXX/tune-optuna/wandb/worker_*/offline-run-*
```

Every trial is one run, grouped under the study name, so the whole search reads as
one view. `--finalize` adds a study-level summary run with the parameter
importances and an artifact holding `journal.log` and `study_summary.json`.

Ultralytics' own W&B, MLflow, ClearML, Comet and DVC callbacks are **stripped
per model instance** in `_quiet_integrations()`. Two reasons, both concrete: its
`wb.on_train_end` calls `run.finish()`, which in fold mode would close the trial's
run after fold 0 and drop the rest; and its auto-init names the project after the
output *path*, which is where this account's three projects called
`-media-ubuntu-ssd-github-roadsight-codebase-run-tune-...` came from. Note it is
done per-instance and **not** via `settings.update()`, which persists to a single
shared `~/.config/Ultralytics/settings.json` that 16 tasks would race on — and
would silently change behaviour for `train.py` and `kfold/kfold_train.py` too.

---

## 6. Finishing: `--finalize`, then `--verify`

Both are separate invocations. `--finalize` is not something array task 0 does at
the end, because task 0 cannot know whether the other 15 have finished.

```bash
python3 tune/tune_optuna.py --finalize     # CPU, seconds -- login node is fine
```

It fails stale `RUNNING` trials (JournalStorage has no heartbeat, so a
walltime-killed trial stays `RUNNING` forever and `constant_liar` keeps steering
the sampler away from wherever it sat), deletes checkpoints outside the top-k,
computes fANOVA and PedANOVA importances, and writes `best_hyperparameters.yaml`
— under the name `Tuner` uses, so `kfold.yaml`'s provenance check reads it
unchanged — plus `study_summary.json`.

It also prints the honest caveat: if `best − median` is inside `FOLD_STD/√K`, it
says so. Given `tuning.md` §2.2, expect to see that message and take it seriously.

```bash
sbatch -p gpuinteractive -t 02:00:00 --gres=gpu:gh200:1 \
       --account=project_XXXXXXX --wrap \
       "module load python-pytorch/2.10 && cd \$HOME/roadsight/codebase && \
        python3 tune/tune_optuna.py --verify"
```

`--verify` **retrains** the winning configuration once on the full train split,
then scores val and test and compares against `run/recipe/<model>/eval.json`.
It retrains rather than re-scoring a checkpoint because a fold-averaged winner has
K checkpoints and none of them trained on the full training split — the result of
this search is a *configuration*, not any one set of weights. (This is the one way
it deliberately departs from `tune.py:141-178`.)

Test is used **only here, once, after the search has fully finished** — never as
an optimisation target.

---

## 7. What this document does not cover

This document is stage 2 — the TPE search. `tune/tune_optuna.py` now also drives
stage 1 (Plackett-Burman screening, `--pb-design` / `--pb-screen` / `--pb-analyse`,
launched by `roihu/pb_screen.sbatch`) and stage 3 (`--replicate`,
`--replication-table`, `--verify --params`). The plan, the run order and the budget
for those are in [`../tune/todo.md`](../tune/todo.md); the flags are documented in
`tune_optuna.py --help` and under `pb:` and `replicate:` in `tune/tune.yaml`.

Stage 1 comes BEFORE the search described here: it is what `optuna.include` is
supposed to be set from.

## 8. Note on `roihu_setup.md`

Its §8 references `tune/roihu_tune.sbatch` and `tune/smoke_test.sbatch`. **Neither
exists on disk** — they were described but never written. `roihu/tune_optuna.sbatch`
and `roihu/pb_screen.sbatch` are the launchers in the repo. Either write those two
or drop the references; this document does not fix it because that file is outside
this change.
