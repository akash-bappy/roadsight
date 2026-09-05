# Stage 1: Plackett-Burman screening, and the dispatch-order defect

**Status (2026-09-05): COMPLETE.** All 68 rows (64 factorial + 4 centre) x 5
folds x 100 epochs, on two RTX 6000 Ada cards as a 2-worker array; 923 min wall
per worker, no failed rows. Results in `result/pb-screening-yolo26n-musgd/`.
Findings in §7 below.

This document records the design, a defect found in how its rows were dispatched,
and what that defect did and did not cause. The correction matters for the paper
because the first diagnosis of it was wrong in a way that would have justified
narrowing the search space on no evidence.

---

## 1. The design

24 factors (`space:` in `tune.yaml`, `dfl` removed on the yolo26n switch) in a
64-run Hadamard design plus 4 replicated centre points. The factorial block is
`pb_matrix(24, 64)`: 64 rows x 63 contrast columns, of which 24 carry factors and
39 are dummy contrasts. The dummies are not spare capacity -- they are the pure
noise estimate Lenth's PSE reads.

Objective per row is `J`, the 5-fold CV score defined in `todo.md`. A row is
trained on every fold with no pruning: a partial row cannot enter a contrast.

## 2. The defect

Rows were dealt and executed in **ascending index order** -- `parse_runs` returned
`sorted(...)`, and the default shard was `i % n_tasks`. Row index is not a neutral
label here. `_hadamard(64)` is `kron(H2, _hadamard(32))`, so for every column
`j < 32` the factor `H2[i // 32, j // 32]` is `H2[b, 0] = 1` for both halves and
the column depends only on `i mod 32`: **rows `i` and `i + 32` are identical
across half the design.** A prefix that has not yet crossed row 32 therefore sees
each of those columns once, and never separates them.

Measured on this design (`test_pb_design.py`):

| factorial rows run | contrasts separable, index order | randomised order |
|---|---|---|
| 8  | 31 / 63 | 61 / 63 |
| 16 | **31** / 63 | 63 / 63 |
| 32 | **31** / 63 | 63 / 63 |

Index order saturates at 31 of 63 and never improves -- quadrupling the compute
buys nothing. The `i % n_tasks` shard collapses the same way whenever `n_tasks` is
a multiple of 8 (15 of 63 per worker at `n_tasks = 8`).

This matters because a partial screen is the **normal** state of this experiment,
not an accident: rows are trained incrementally, workers are truncated by
walltime, and `--pb-allow-missing` exists specifically to inspect a screen in
progress. The order rows are visited in is therefore part of the design.

## 3. What the defect did NOT cause -- a correction

The first attempt at this screen was stopped after rows 0, 1, 34 and 35. On those
four rows `box`, `degrees`, `scale` and `hsv_v` were all pinned at their high
level, and the analysis printed them as **"below resolution"** -- a positive claim
that the effect was measured and is small.

That reading was wrong, and so was the first explanation of *why* it was wrong.
The first diagnosis claimed those four rows were an unusually bad draw -- "15 of
63 columns constant, the worst attainable 4-row subset". That figure came from
assuming `H[i,j] = (-1)^popcount(i & j)`, which is what `pb_matrix`'s docstring
asserted. **The formula does not hold for this design** (`_hadamard(32)` is
Paley I, not Sylvester: 31 is prime and 31 = 3 mod 4). Measured directly:

- rows {0, 1, 34, 35} separate **7 of 63** contrasts, and pin 7 columns;
- random 4-row draws separate **exactly 7.0 on average**, and can do no better.

Four rows span at most `2^3 = 8` sign-normalised directions whichever four they
are. Those rows were **typical, not unlucky**. `box`/`degrees`/`scale`/`hsv_v`
looking constant was arithmetic, not sampling luck and not signal.

The practical consequence: **no range in `tune.yaml` should be narrowed on the
strength of that partial screen**, in either direction. In particular the
mixing-augmentation hypothesis it seemed to support is contradicted by the same
four rows -- the row with all of `mosaic`, `mixup`, `cutmix` at zero (row 34,
J = 0.0029) scored *worse* than the row with all three at maximum (row 0,
J = 0.0419), and three of the four rows sat at `lr0 = 1e-5`, where 100 epochs
does not train regardless of augmentation.

`train_baseline.md` also does not support narrowing `mosaic`: what it records is
that `close_mosaic` **hurts** here (`yolo11n`'s best epoch was 89, immediately
before mosaic turned off), with a stated mechanism -- objects are large (median
box area 3.1 % of frame) so mosaic's downscaling does useful work throughout.
That argues for keeping mosaic high, against the generic small-data advice.

## 4. The fix

Two halves, in `tune_optuna.py`.

**Dispatch.** `run_order` chooses a fixed permutation of the 68 rows by a
deterministic search over 200 candidate shuffles, scoring each by
`prefix_resolution` -- the fraction of contrasts its prefixes fail to separate.
Centre replicates are interleaved rather than left to the end, so an interrupted
screen still has the replicates its pure-error and curvature estimates need. The
order is stored in `design.json` as `run_order`; screens written before that key
existed recompute it deterministically rather than needing a rebuild.
`parse_runs` deals and sequences along it. The design matrix is untouched.

On the live screen:

| factorial rows run | 4 | 8 | 12 | 16+ |
|---|---|---|---|---|
| contrasts separable | 7 | 61 | **63** | 63 |

Full resolution is reached at 12 of 64 rows. Each of the two workers' shares is
*independently* full-rank (63/63), so losing a worker entirely costs no contrast.

**Reporting.** `alias_groups` groups contrast columns by how they act on the rows
actually run. Each contrast is then marked `estimable` (has both levels) and
`attributable` (no other column produces the same contrast). The analysis now:

- prints `UNESTIMABLE -- no low level in the rows run` or `aliased with N other
  contrasts` instead of `below resolution`, which is reserved for contrasts that
  really were measured and really are small;
- feeds Lenth's PSE **one representative per distinct direction**. On the 4-row
  screen it had been fed 63 contrasts that were really 7 distinct values repeated
  ~8x, reporting `df 18, ME 0.061`; the honest figures are `df 2, ME 0.121`;
- records `rank_deficient`, `unestimable` and `alias_groups` in `effects.json`;
- stamps `active_factors.yaml` as **PROVISIONAL -- DO NOT USE AS A STAGE-2
  HANDOFF** when the completed rows cannot attribute an effect, so an empty
  `include:` list cannot be mistaken for "screened and found inert".

**On a complete design all of this is a no-op**, which is the property that
matters for anything already published: every column is its own alias group, so
`attributable` is true for every estimable factor and the activity rule reduces
to the previous one exactly. Verified end to end on a synthetic complete 68-row
screen with three planted effects -- same PSE, same `ME` (0.002149), same `df`
(21), same active set.

## 5. Reproducing

```bash
.venv/bin/python codebase/tune/test_pb_design.py     # 17 tests, stdlib unittest
```

The tests pin the corrected diagnosis rather than the original one:
`test_four_rows_are_degenerate_for_any_choice_of_four` asserts random 4-row draws
average exactly 7.0 separable contrasts; `test_kronecker_split_is_what_causes_it`
asserts the Paley/Kronecker structure and that the natural-order Walsh-Hadamard
formula does **not** hold; `test_index_order_saturates_at_half_the_design` pins
the 31/63 ceiling; `test_complete_design_has_no_aliasing` pins the no-op property.

The screen itself, as launched:

```bash
for w in 0 1; do
  CUDA_VISIBLE_DEVICES=$w SLURM_ARRAY_TASK_COUNT=2 \
  nohup .venv/bin/python codebase/tune/tune_optuna.py --pb-screen --worker $w \
    > codebase/tune/result/pb-screening-yolo26n-musgd/logs/worker$w.log 2>&1 &
done
```

Rows already on disk are skipped, so a killed worker is restarted by re-running
its command. When all 68 rows are present:

```bash
.venv/bin/python codebase/tune/tune_optuna.py --pb-analyse
```

which refuses to run on an incomplete design unless `--pb-allow-missing` is
passed, and labels the output accordingly when it is.

## 6. What was deleted

The partial screen (`result/pb-screening-yolo26n-musgd/`, 61 MB, 4 rows plus an
interrupted 5th), its `-smoke` calibration directory (112 KB) and
`codebase/tune/wandb/` (14 MB) were removed on 2026-09-05 before the restart.
None was git-tracked. This departs from the "kept on disk as the record"
convention in `tune.yaml`'s `pb.name` notes, deliberately: 4 rows of a 64-row
design separate 7 of 63 contrasts, so there was no analysable record in them.

---

## 7. Results (design complete, 2026-09-05)

All 68 rows complete, 5 folds each, no failures. `rank_deficient: False`,
`unestimable: []`, `alias_groups: []` -- 63 of 63 contrasts independently
estimable, which is what the whole dispatch fix was for.

    grand mean 0.09937      best row 62, J = 0.36476
    Lenth PSE 0.01400 (df 21, over 63 independent contrasts)
    ME 0.02911    SME 0.05467

### 7.1 Active set

| factor | effect | verdict |
|---|---|---|
| `lr0` | +0.16495 | ACTIVE (simultaneous) |
| `momentum` | -0.08491 | ACTIVE (simultaneous) |
| `bgr` | -0.06373 | ACTIVE (simultaneous) |
| `mosaic` | +0.05387 | active (ME only) |
| `flipud` | -0.03049 | active (ME only) |

Everything else falls below ME = 0.029. `include:` at ME is
`[lr0, momentum, bgr, mosaic, flipud]`; at SME it is `[lr0, momentum, bgr]`.
**Choosing between them is a recorded decision and has not been made here.**

This is the first screen in this project to find anything. `tuning.md` §2.3
reported that two separate 100-trial genetic searches found no gene with a
detectable individual effect. A 64-run orthogonal design does, which is the
expected difference: local mutation from a good seed never visits the corners.

### 7.2 The result is NOT a linear response surface

Curvature is decisive and must be reported with the table above:

    centre 0.23262 vs factorial 0.09104    diff +0.14159    t = 120.8    significant
    pure error sd 0.00227 from 4 centre replicates (seeds 1-4, all distinct)

The pure-error estimate exists at all only because `pb_run_one` varies the seed
per centre replicate; last round it was exactly zero and the test was undefined.
Note what it measures: seed-to-seed variation at ONE design point. It is ~4x
smaller than `todo.md`'s 0.0088 fold-mean noise floor and must not be quoted as
the resolution of a comparison between configurations.

### 7.3 Why: 45% of the design does not train, and `lr0` is the reason

`pb_collapse_check.py` on the complete design:

    collapsed (J < 0.01): 29/64 rows (45%)
    factorial mean 0.0910; among the 35 that trained, 0.1650

    factor    d(collapse)    at hi    at lo
    lr0             -0.78     0.06     0.84     <- the driver
    (every other factor |d| <= 0.16, consistent with noise)

At `lr0 = 1e-5`, 84% of configurations fail to train in 100 epochs; at
`lr0 = 0.01`, 6% do. The collapse is a one-factor phenomenon.

Because the completed design is orthogonal, this does **not bias** the other
contrasts -- the dead rows split evenly across every other factor's levels and
cancel in the difference. What it costs is power (dead rows at the floor inflate
Lenth's PSE, so ME is larger than it needs to be) and the meaning of the
estimand: a main effect here is averaged over a region that is 45% dead.

Ranked among rows that trained (descriptive only -- conditioning on an outcome
breaks balance, so no margin applies):

    momentum -0.1871 | lr0 +0.1379 | bgr -0.0891 | mosaic +0.0707 | lrf -0.0559

`momentum` is the largest lever once the model trains at all, ahead of `lr0`.

### 7.4 What this says about the ranges

The one evidence-backed change: **`lr0`'s lower bound is too low.** `[1e-5, 1e-2]`
spends its bottom half on configurations that do not train. Narrowing it is
justified by a complete design; re-screening the remaining factors inside a
range where the model trains would target the intended question directly.

Equally important, the augmentation narrowing floated before this screen ran is
**refuted, not merely unsupported**:

- `mosaic` is ACTIVE and **positive** (+0.054 overall, +0.071 among trained
  rows). Lowering its ceiling would remove a factor the screen says helps. This
  agrees with `train_baseline.md`'s finding that `close_mosaic` hurts here.
- `mixup` and `cutmix` are both far below resolution and near zero on the
  collapse diagnostic. There is no evidence for capping either.

That is the substantive payoff of completing the design rather than acting on
the four-row prefix: the prefix suggested narrowing augmentation, and the
complete screen says the opposite for `mosaic` and nothing at all for
`mixup`/`cutmix`, while pointing at a factor (`lr0`) the prefix could not see.

---

## 8. The `lr0` lower bound, and the re-screen (2026-09-05)

§7.3 identified `lr0` as the sole driver of the 45% collapse rate but could not
say where its floor should go: a two-level design proves a cliff exists between
1e-5 and 1e-2 and locates nothing inside it.

### 8.1 What the sources say

| source | `lr0` |
|---|---|
| Ultralytics default (`get_cfg()`, 8.4.131) | 0.01 |
| Ultralytics `optimizer=auto` -> MuSGD (`trainer.py:1114`) | 0.01 |
| **YOLO26 training recipe, yolo26n, MuSGD, fine-tune from pretrained** | **0.0054** |
| Previous round's tuned winner (`kfold/kfold.yaml`) | 0.01001 |
| This project's 3-arm probe (`train/train.yaml`) | 0.01 -> .7707, 0.001429 -> .7466, 0.00038 -> .6870 |

The recipe value is the most directly applicable: it is yolo26n under MuSGD
fine-tuned from pretrained weights, which is this experiment. Nothing in any
source recommends below ~1e-3 for this model and optimizer.

Worth recording plainly: the 3-arm probe in `train/train.yaml` already found that
lowering `lr0` hurts monotonically, including a measured point at 3.8e-4. That
evidence predates the screen. The `space.lr0` comment defending `[1e-5, 1e-2]` as
something narrowing would "foreclose without evidence" was written anyway. The
16-hour screen partly re-derived what the repository already knew.

### 8.2 What the measurement says

`lr0_cliff.py` sweeps `lr0` at the design centre -- every other factor at its
midpoint, the exact configuration rows 64-67 trained -- over a half-decade log
grid, using the same `fold_datasets`, `train_one` and 5-fold objective as the
screen, so these numbers are comparable to a row's J without qualification.

    lr0        J
    1.00e-5    0.00121    collapsed
    3.16e-5    0.00645    collapsed
    1.00e-4    0.11231    knee
    3.16e-4    0.23262    <- the screen's own centre, n=4, sd 0.00227
    1.00e-3    0.30323
    3.16e-3    0.38003
    1.00e-2    0.39361

The centre value was not retrained; it is carried over from the screen and is
this sweep's consistency check -- the independently measured point lands exactly
on the curve.

**J rises monotonically across the entire range.** There is no interior optimum
and no plateau after the knee, so the floor cannot be chosen by bracketing a
maximum. It is chosen for what it EXCLUDES.

### 8.3 The decision

**`lr0: [1.0e-3, 1.0e-2]`** (was `[1.0e-5, 1.0e-2]`).

1e-3 is the lowest half-decade step that trains properly (0.303, against 0.112 at
1e-4 and ~0.006 below). The retained decade contains every recommended value in
§8.1. The upper bound is unchanged: 1e-2 scored best, is the vendor ceiling for
this optimizer, and nothing above it has been measured or advised.

**Limitation, stated rather than buried:** the sweep locates the knee AT THE
CENTRE. The screen's collapse was over corners, where interactions can move the
edge. 1e-3 therefore sits a full decade above the measured 1e-4 knee rather than
on it. If the re-screen still shows a material collapse rate, the corners are
harsher than the centre and the floor needs raising again -- that is the
observable that decides it.

### 8.4 A silent-failure mode found while making this change

Editing a range in `space:` changes the design's `levels` and leaves its `coded`
matrix byte-identical. `load_design` compared `factors` and `coded` only, so
reusing a screen's `pb.name` after a range change would have gone on training the
OLD bounds out of `design.json` -- with no warning, producing rows that look
valid. Narrowing a range after a first screen is exactly when that happens.

`load_design` now compares levels and refuses outright, naming the drifted
factors and both sets of bounds. This is why `pb.name` moves to
`pb-screening-yolo26n-musgd-lr0fix`: the rename is mandatory, not bookkeeping.
The completed `[1e-5, 1e-2]` screen stays on disk as a valid screen OF THAT
RANGE, which is what §7 reports.

### 8.5 Re-screen

Launched 2026-09-05, same 68-row design and same `run_order`, only `lr0`'s levels
changed. Prediction worth checking on arrival: the new centre is `lr0 = 3.16e-3`,
which §8.2 measured at J = 0.380, so the four centre replicates should land there.
If the collapse rate falls near zero, Lenth's PSE should shrink and effects that
sat below ME = 0.02911 in §7.1 may become resolvable.
