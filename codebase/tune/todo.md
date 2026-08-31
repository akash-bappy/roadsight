# TODO: PB -> TPE -> Final

**Objective.** Select and verify a YOLO11s training configuration for the
RoadSight detector through three stages:

1. Plackett-Burman (PB) screening over all 25 candidate hyperparameters.
2. TPE optimisation over only the active factors found by PB.
3. Seed replication, final training, and one held-out test evaluation.

Status (2026-08-31): **stage 1 and stage 2 complete; stage 3 not yet run.**
Spent ~27,567 of the 31,000 GPU BU allocation, **3,433 BU remaining** -- enough
for stage 3 (~550 BU: 25 replicate fold-trains + one verify) but not for another
search. The original estimate of ~17,200 BU for the whole plan was low, mostly
because stage 2 was extended from 100 to 250 trials mid-flight.

Every step below is a separate invocation of `tune/tune_optuna.py`. One driver
because the three stages share the measurement -- `train_one()` and
`score_curve()` define J(theta) once -- and separate steps because nothing else
about them is shared: a fixed design has no sampler, no pruner and no journal.

| Stage | Step | Needs | Command |
|---|---|---|---|
| 1 | design | CPU | `tune_optuna.py --pb-design` |
| 1 | screen | GPU | `tune_optuna.py --pb-screen` / `sbatch roihu/pb_screen.sbatch` |
| 1 | analyse | CPU | `tune_optuna.py --pb-analyse` |
| 2 | pre-flight | CPU | `tune_optuna.py --create-only` |
| 2 | search | GPU | `tune_optuna.py --worker N` / `sbatch roihu/tune_optuna.sbatch` |
| 2 | export | CPU | `tune_optuna.py --export` |
| 2 | finalize | CPU | `tune_optuna.py --finalize` |
| 3 | replicate | GPU | `tune_optuna.py --replicate` |
| 3 | select | CPU | `tune_optuna.py --replication-table` |
| 3 | verify | GPU | `tune_optuna.py --verify --params <selected.yaml>` |

No step runs another, and each is resumable: rerunning it picks up whatever is
already on disk. `--smoke` runs any of them at a few epochs, into a separate
directory, and reports measured seconds per epoch.

## Shared protocol

- Model: YOLO11s, pretrained, 640 px.
- Data: five site-grouped folds under `data/folds`; the 229-image test split is
  excluded from every PB and TPE decision.
- Candidate score:

      J(theta) = (1/5) sum_{k=1..5} (1/10) sum_{e=92..101}
                 mAP50-95(theta; fold k, epoch e)

- The fold mean reduces site-to-site variance; the final-ten-epoch mean avoids
  selecting a lucky maximum from a noisy validation curve.
- Use one fixed seed while comparing hyperparameters. Seed sensitivity is
  measured only after TPE has produced a small finalist set.
- Never report a PB contrast or TPE study value as final model accuracy. Only
  Stage 3 may open the held-out test split.

## 1. PB screening

**Question:** Which of the 25 ranges under `tune.yaml` materially affect the
cross-validated objective?

### Design

- Generate the N=28 Plackett-Burman design for 25 factors.
- Add four replicated centre points: **32 configurations total**.
- Use each factor's `space:` endpoints as its low/high levels; centre points use
  the midpoint of every range.
- Train every configuration on all five folds: **160 fold-trains**.
- Disable pruning. Removing incomplete PB rows destroys the design balance and
  invalidates its effect estimates.

### Analysis and decision

- Estimate main effects with standard PB contrasts.
- Estimate significance with Lenth's pseudo-standard error and produce a
  half-normal effect plot.
- Carry factors clearing Lenth's margin into TPE. A factor may also be retained
  for an explicit mechanistic reason, recorded alongside the statistical rule.
- Report the approximate 0.010 mAP50-95 resolution limit. “Inactive” means below
  this design's resolution, not proof of zero effect.
- Disclose that PB main effects alias two-factor interactions; centre points
  detect gross curvature but do not identify the interaction responsible.

### Deliverables

- [x] `--pb-design`: constructs the N=28 design (Paley I over GF(27), checked
      against `H H^T = N I` before use), adds the centre points, and writes
      `design.json` + `design.csv`. Deterministic, so every array task derives
      the identical matrix.
- [x] `--pb-screen`: trains the rows this process owns, reusing `train_one()`
      and `score_curve()`. Resumable per row, shardable across the array, no
      pruning. Configured under `pb:` in `tune.yaml`.
- [x] `--pb-analyse`: contrasts, Lenth PSE with both ME and SME margins,
      half-normal plot, centre-point curvature test, and an emitted `include:`
      list in `active_factors.yaml`. Refuses to analyse an incomplete design
      unless `--pb-allow-missing` is passed, and labels the result provisional
      when it is.
- [x] `roihu/pb_screen.sbatch`: fixed-size array job with no pruning or respawn
      loop.
- [ ] `tune/result/pb-screening/`: design, curves, effects, active set, timing,
      and README. **Waiting on the allocation.**

**Budget:** 32 configurations x 5 folds = 160 fold-trains, approximately
**3,200 BU**.

## 2. TPE optimisation

**Question:** What settings within the PB-screened factor set maximise the same
five-fold objective?

### Design

- Replace `optuna.include` with the active set emitted by PB.
- Start a new study; do not resume a journal created under a different search
  space or objective.
- Run 100 trials over all five folds.
- Re-enable fold-granular pruning. There is no factorial balance to preserve in
  this stage.
- Keep the test split sealed.

If PB retains substantially more than eight factors, decide before starting
whether to reduce the trial count or trim the weakest retained factors. Record
that choice; do not silently change the search density.

### Deliverables

- [x] Set `optuna.include` from `active_factors.yaml` and assign a new stable
      study name. include: commit 3c98eac. Study name: renamed to
      `RoadSight-optuna-yolo11s-screened` on 2026-08-30 -- 3c98eac had left it at
      `RoadSight-optuna-yolo11s`, which already held 143 round-1 trials (90
      complete, 53 pruned) over the pre-screen space. Left as-is, MaxTrialsCallback
      would have counted those 143 against `trials: 100` and every worker would
      have exited EXIT_DONE without running a single trial.
- [x] Verify `MaxTrialsCallback` and the worker exit check both count
      `BUDGET_STATES` before submission. Both reference the shared constant
      (tune_optuna.py:2484 and :2505); FAIL excluded by design.
- [x] Run/export/finalize the study with `tune_optuna.py`. Two submissions
      against one study: job 955966 (2026-08-30, 115 trials) and job 964527
      (2026-08-31, resumed to 265). 145 complete, 120 pruned, **0 failures**,
      850 fold-trains, 84.5 GPU-h, **~16,899 BU**. Best is trial 88 at 0.42586,
      found in the FIRST run -- the 150-trial extension did not improve on it.
      Smoke calibration 955955 measured 3.43 s/epoch at batch 32 = 20 BU per
      100-epoch fold-train.
- [x] Preserve pruned trials in exported tables; excluding them biases the
      observed search distribution. All 120 pruned trials are in trials.csv/json
      with their `n_folds_run`.
- [x] `tune/result/tpe-screened/`: trials.csv/json, study_summary.json,
      best_hyperparameters.yaml and a README covering both runs. The journal and
      per-trial curves stay on scratch (journal.log and 31 GB of checkpoints are
      too large for git; `**/run/` and `*.pt` are gitignored).

**Budget:** planned at most 100 trials x 5 folds = 500 fold-trains, ~9,950 BU.
**Actual: 265 trials, 850 fold-trains, ~16,899 BU** -- the budget was raised to
250 mid-stage as a recorded decision (see `tune.yaml optuna.trials`), and the
16-worker overshoot added 15 more. Pruning saved 36% overall, but the rate
depends on study history: 27% on the cold first run, 38% on the resume, because
`pruner.n_startup_trials` counts COMPLETE trials and 16 workers clear two waves
before it engages.

**Outcome:** the extension bought confirmation of convergence, not a better
configuration. Treat 0.42586 as this factor set's ceiling.

## 3. Final selection and evaluation

**Question:** Which top configuration is stable across seeds, and how well does
the resulting full-data model perform on the untouched test split?

### Selection

- Treat the leading TPE trials as a top group when their differences are small
  relative to fold and seed variation.
- Re-run the top five configurations across the five folds with an independent
  seed: **25 additional fold-trains**.
- Select using the predeclared aggregate of fold and seed results, not the best
  individual run.

### Final model

- Retrain the selected configuration on the full training split.
- Score validation for diagnostics and the held-out test split once for the
  reported result.
- Save the exact hyperparameters, seed, environment, checkpoint, val/test
  metrics, per-class metrics, and provenance.
- Report uncertainty from cross-validation and replication alongside the final
  test point estimate.

### Deliverables

- [x] `--replicate`: reruns the top-k trials over the folds at an independent
      seed (refuses the search seed), and `--replication-table` rebuilds the
      table without a GPU. The selection rule is predeclared in the code -- mean
      over both seeds, ties to the smaller pooled standard deviation -- and
      written out with the table, along with a note when the leader's margin is
      inside the spread of the runs themselves.
- [x] `--verify --params <selected.yaml>`: retrains the SELECTED configuration
      rather than the study maximum, which is the same thing only when
      replication happens to agree with the single-seed leader.
- [ ] Replication table and final verify actually run. **Waiting on the
      allocation.**
- [ ] `tune/result/final/`: selected configuration, checkpoint provenance,
      replication summary, `verify.json`, and README.
- [ ] Manuscript table/figure generated from the final source-of-record JSON.

**Budget:** approximately **500 BU** for replication and **200 BU** for final
training/evaluation.

## Budget

| Stage | Fold-trains | BU |
|---|---:|---:|
| Calibration and smoke tests | -- | 500 |
| 1. PB screening | 160 | 3,200 |
| 2. TPE optimisation, worst case | 500 | 9,950 |
| 3. Final replication and evaluation | 25 + final run | 700 |
| **Subtotal** | | **14,350** |
| Contingency (20%) | | 2,870 |
| **Total** | | **~17,200** |

The measured GH200 unit cost is 19.9 BU (5.96 minutes) per 101-epoch fold-train.
On a single local GPU, measure one complete representative fold and multiply its
wall time by 160 for PB or 500 for the unpruned TPE worst case.
