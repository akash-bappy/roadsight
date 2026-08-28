# TODO: PB -> TPE -> Final

**Objective.** Select and verify a YOLO11s training configuration for the
RoadSight detector through three stages:

1. Plackett-Burman (PB) screening over all 25 candidate hyperparameters.
2. TPE optimisation over only the active factors found by PB.
3. Seed replication, final training, and one held-out test evaluation.

Status: **planned, unfunded.** The full plan requires approximately 17,200 GPU
billing units including contingency; see
[`../roihu/bu_request_email.md`](../roihu/bu_request_email.md).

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

- [ ] `tune/pb_screen.py`: fixed PB design driver reusing
      `tune_optuna.train_one()` and `score_curve()`.
- [ ] `tune/pb_analyse.py`: contrasts, Lenth PSE, half-normal plot, and emitted
      `include:` list.
- [ ] `roihu/pb_screen.sbatch`: fixed-size array job with no pruning or respawn
      loop.
- [ ] `tune/result/pb-screening/`: design, curves, effects, active set, timing,
      and README.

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

- [ ] Set `optuna.include` from PB output and assign a new stable study name.
- [ ] Verify `MaxTrialsCallback` and the worker exit check both count
      `BUDGET_STATES` before submission.
- [ ] Run/export/finalize the study with `tune_optuna.py`.
- [ ] Preserve pruned trials in exported tables; excluding them biases the
      observed search distribution.
- [ ] `tune/result/tpe-screened/`: journal, trials, curves, importances, top
      configurations, timing, and README.

**Budget:** at most 100 trials x 5 folds = 500 fold-trains, approximately
**9,950 BU**. Budget the unpruned worst case even though pruning should reduce
the realized cost.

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

- [ ] Replication table for the finalist group and a documented selection rule.
- [ ] Final `--verify` run on the selected configuration.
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
