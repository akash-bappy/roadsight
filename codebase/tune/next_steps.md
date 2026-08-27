# Next steps: screening, then optimisation

**Objective.** Determine the optimal training configuration for the YOLO11s
road-object detector on aerial drone imagery, using a two-stage experimental
design -- Plackett-Burman screening to identify which of 25 training
hyperparameters actually affect accuracy, followed by Bayesian (TPE)
optimisation over only those that do -- with every candidate configuration
scored by 5-fold site-grouped cross-validation.

Status: **planned, unfunded.** Requires the 20,000 BU requested in
[`../roihu/bu_request_email.md`](../roihu/bu_request_email.md). Round 1 is
complete; see [`result/round1-optuna-8param/`](result/round1-optuna-8param/).

---

## 1. Why screening, and why now

Round 1 searched 8 of the 25 genes in `tune.yaml`. That restriction was
justified by `tuning.md` §2.3 -- a 25-gene analysis finding no gene resolvable
at 100-300 trials. **The report will not include the genetic-tuner work**, so
that justification is not available to a reader, and "we searched 8 of 25" is
left as an unsupported assumption. Screening replaces the assumption with a
result derived inside the paper.

Round 1 also showed the restriction was itself imperfect. By fANOVA:

    lr0 0.538   degrees 0.237   scale 0.147   warmup_epochs 0.029
    mosaic 0.027   weight_decay 0.012   cls 0.007   box 0.003

Three genes carry 92%. `box`, `cls` and `weight_decay` are inert -- roughly
three of eight dimensions did nothing, so on the order of 2,600 BU of round-1
search capacity went on dead parameters. Screening costs ~3,200 BU and prevents
that recurring, which is the argument to make in the funding request: it is cost
control, not an extra ask.

Caveat to carry into the writeup: fANOVA measures variance explained *within the
ranges searched*. A low score can mean "range too narrow" rather than "no
effect". `box` spans [1,20] and `cls` [0.2,4], both wide, so inert is the
likelier reading -- but the screening design should keep their full ranges
rather than assume the round-1 verdict.

## 2. Round 2 -- Plackett-Burman screening

**Design.** PB designs exist precisely for "which of many factors are active"
and need runs on the order of factors + 1, not factors x N. 25 factors -> the
N=28 design, plus 4 centre points for a pure-error estimate: **32 runs**.

**Levels.** Each gene at its `tune.yaml` `space:` endpoints (low/high). Centre
points at the midpoint of every range, replicated 4x -- these give an error
estimate independent of the effect estimates, and detect curvature.

**Scoring.** Same objective as round 1, unchanged so the two rounds stay
comparable:

    J(theta) = (1/5) sum_{k=1..5} (1/10) sum_{e=92..101} mAP50-95(theta; fold k, epoch e)

**No pruning.** A PB design is balanced by construction; pruning runs mid-design
destroys the balance and with it the effect estimates. Every run goes to
completion. This is why round 2 costs 5.0 folds/run rather than round 1's
measured 3.57.

**Analysis.** Effects via the standard PB contrast, significance via **Lenth's
method** (the standard test for unreplicated factorial designs, using the pseudo
standard error), reported as a half-normal plot. Active set = genes clearing
Lenth's margin, plus any gene with a mechanistic argument the paper wants to
keep regardless.

**Cost.** 32 runs x 5 folds = 160 fold-trains x 19.9 BU = **~3,200 BU**.

**Power.** At K=5 the per-observation noise is sigma = 0.0088. A PB effect
estimate over 28 runs has standard error ~2 sigma / sqrt(28) = 0.0033, so the
design resolves effects down to roughly 0.010 at 3 SE. Round 1's total tuning
gain was ~0.029 and `lr0` carries 54% of it, so `lr0`'s effect (~0.016) is
comfortably detectable; genes contributing under ~0.010 will read as inactive.
**State this resolution limit in the paper** -- "inactive" means "below the
resolution of this design", not "no effect".

**Known limitation to disclose.** PB estimates main effects only and aliases
two-factor interactions. That is the accepted screening trade-off; it is not a
flaw to hide, and the centre points at least detect gross curvature.

## 3. Round 3 -- TPE over the screened set

**Space.** The active set from round 2. If that comes out much larger than ~8,
the budget below buys proportionally fewer trials per dimension -- decide then
whether to cut trials or cut the tail of the active set, and say which in the
paper.

**Settings.** As round 1 (`tune.yaml` `optuna:`), with `include:` replaced by
the screened set. Pruning back **on** -- there is no design balance to protect
here, and it saved 29% in round 1.

**Budget 100 trials at K=5.** Cost at round-1's measured prune rate is ~7,100
BU; at the no-pruning worst case, ~9,950 BU. **Budget the worst case.** Round 1
was budgeted at the optimistic rate and overran 2x, about a third of it from a
respawn bug (fixed, `69b8619`) and the rest from pruning saving less than
modelled -- which happened *because* the search worked, since TPE converging
means fewer trials fall below the running median.

**Cost.** 100 trials x 5 folds = 500 fold-trains = **~9,950 BU** worst case.

## 4. Rounds 4-5 -- replication and final model

**Seed replication.** The top 5 configs of round 1 spanned 0.4242-0.4304 against
a fold_std of 0.021-0.035 -- statistically indistinguishable. Re-run the top
configurations across seeds before declaring a winner, or report the top group
rather than a single best. 25 fold-trains = **~500 BU**.

**Final model + held-out test.** `--verify` retrains the chosen config on the
full train split and scores val and test. **This is the number the paper
reports**, not any search objective. ~10 fold-train equivalents = **~200 BU**.

## 5. Budget

| stage | fold-trains | BU |
|---|---:|---:|
| calibration / smoke | -- | 500 |
| round 2, PB screening (32 runs x 5 folds, no pruning) | 160 | 3,200 |
| round 3, TPE (100 trials x 5 folds, worst case) | 500 | 9,950 |
| round 4, seed replication | 25 | 500 |
| round 5, final train + test | ~10 | 200 |
| **subtotal** | | **14,350** |
| contingency 20% | | 2,870 |
| **total** | | **~17,200** |

Unit cost **19.9 BU per fold-train** (5.96 min on GH200), measured over round
1's 510 fold-trains and confirmed two ways -- Slurm wall-clock and per-trial
timing -- agreeing to within 1%.

**The one real lever if this must shrink** is K in round 3: K=3 takes it from
9,950 to ~4,200 BU. Resist it. K=5 gives sigma = 0.0088 against a ~0.029 gain;
K=3 raises the noise floor to 0.0113 and starts to threaten the significance of
the headline result. **Cut trials before cutting folds.**

## 6. Implementation checklist

- [ ] `tune/pb_screen.py` -- generate the N=28 PB design over `tune.yaml`
      `space:`, add 4 centre points, run each at K=5 with pruning disabled,
      write `result/round2-pb-screening/` in the round-1 layout
- [ ] `tune/pb_analyse.py` -- PB contrasts, Lenth PSE, half-normal plot,
      emit the active set as a `tune.yaml`-ready `include:` list
- [ ] `roihu/pb_screen.sbatch` -- array job; reuse the round-1 worker pattern
      but **without** the respawn loop, since the run count is fixed and known
      in advance, which removes the failure mode that caused the round-1 overrun
- [ ] set round 3's `optuna.include:` from the round-2 active set
- [ ] re-run round 3 with `MaxTrialsCallback` and the exit check both on
      `BUDGET_STATES` (already fixed in `69b8619` -- verify before submitting)
- [ ] `--verify` and record the held-out test number

## 7. Reusable from round 1

`tune_optuna.py` already has the fold machinery, the objective, W&B offline
logging, OOM retry, checkpoint cleanup and the resumable journal. Round 2 needs
a different *driver* (a fixed design instead of a sampler) but the same
`train_one()` and `score_curve()`. Build `pb_screen.py` against those rather
than duplicating them, and the two rounds stay directly comparable -- which is
the point, since round 2's job is to justify round 3's search space.
