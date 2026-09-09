# Stage 1: Plackett-Burman screening, and the dispatch-order defect

**Status (2026-09-06): TWO screens complete. Cite the second.**

| screen | `lr0` range | rows | collapse | active set | section |
|---|---|---|---|---|---|
| `pb-screening-yolo26n-musgd` | [1e-5, 1e-2] | 68/68 | 45% | `[lr0, momentum, bgr, mosaic, flipud]` | §7 |
| `pb-screening-yolo26n-musgd-lr0fix` | **[1e-3, 1e-2]** | 68/68 | **3%** | **`[bgr, momentum, flipud, translate, degrees, mosaic]`** | **§9** |

The second supersedes the first for every stage-2 purpose: the first spent 45% of
its rows on configurations that never trained, because the bottom half of its
`lr0` range does not train (§8.2). The first is kept because it is a valid screen
OF THAT RANGE, it is what identified the problem, and the two together form a
paired experiment on one range bound -- 32 of 64 rows reproduce BIT-IDENTICALLY
between them (§9.1).

Both ran 68 rows x 5 folds x 100 epochs on two RTX 6000 Ada cards as a 2-worker
array, ~925 min per worker, no failed rows.

Read §9 before quoting anything from §7.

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

---

## 9. Re-screen results (`lr0` in [1e-3, 1e-2]), 2026-09-06

All 68 rows complete, 5 folds each, no failures. 63/63 contrasts estimable.

### 9.1 The paired structure, and what it proves

Only `lr0`'s LOW level moved (1e-5 -> 1e-3). Its high level was untouched, so the
32 rows coded `lr0 = +1` have byte-identical hyperparameters to §7's screen and
must reproduce exactly. They do:

    control rows (lr0 = +1):  32/32 reproduced BIT-IDENTICALLY
    treated rows (lr0 = -1):  32/32 increased
                              paired delta mean +0.1960, min +0.0571, max +0.3359

32 exact reproductions across a separate 16-hour run, a rebuilt design and a
renamed directory. Every difference between the two screens is attributable to
the one bound that changed; nothing drifted. The two screens together are a
paired experiment on a single range bound, with half the design as its control.

    collapse (J < 0.01):  45% -> 3%   (both survivors are CONTROL rows, i.e.
                                       pre-existing failures unrelated to lr0)
    factorial mean:       0.0910 -> 0.1890

### 9.2 The active set changed, and `lr0` left it

| factor | §7 effect | §9 effect | §7 / §9 |
|---|---|---|---|
| `bgr` | -0.06373 | **-0.09279** | ACTIVE / **ACTIVE (simultaneous)** |
| `momentum` | -0.08491 | -0.05710 | ACTIVE / ACTIVE |
| `flipud` | -0.03049 | -0.05291 | ACTIVE / ACTIVE |
| `translate` | -0.02782 | -0.04920 | - / **ACTIVE** |
| `degrees` | -0.02404 | -0.04836 | - / **ACTIVE** |
| `mosaic` | +0.05387 | +0.04578 | ACTIVE / ACTIVE |
| `lr0` | +0.16495 | -0.03102 | ACTIVE / **below resolution** |

    include: [bgr, momentum, flipud, translate, degrees, mosaic]
    at SME:  [bgr]

Removing the dead region did not just clean up the estimates, it changed which
factors are findable: `translate` and `degrees` surface, and `lr0` -- which
dominated §7 -- drops below resolution once its range no longer spans the cliff.

### 9.3 A prediction that was wrong

§8.5 predicted "Lenth's PSE should shrink and effects that sat below ME may
become resolvable." **The PSE grew**: 0.01400 -> 0.01745, ME 0.02911 -> 0.03629.

The reasoning was wrong in a specific way worth recording. With 45% of rows
pinned at the floor, those rows contributed almost no variance -- a floor is a
low-variance place -- which made contrasts SMALLER, not noisier. Once every row
trains, all 64 rows vary over a wide live range, and both the effects and the
PSE grow. More factors became resolvable anyway, because the effects grew faster
than the margin did, but that is not what was predicted and it is not the same
mechanism.

### 9.4 `lr0`'s sign flip is an interaction, not a contradiction

§8.2's sweep found J rising monotonically from 1e-3 (0.303) to 1e-2 (0.394) --
a 0.09 gap, well above ME. This screen puts `lr0`'s main effect at **-0.031**:
slightly negative, below resolution. These are not in conflict; they estimate
different quantities.

  * The sweep varies `lr0` at ONE point -- the design centre, every other factor
    at its midpoint.
  * The screen's main effect averages over all corner combinations of the other
    23 factors, and PB main effects are aliased with two-factor interactions.

The honest joint reading: **within [1e-3, 1e-2] `lr0` helps at sensible settings
and does not help when everything else is at an extreme.** That is an interaction,
and it is consistent with the curvature below.

Consequence for stage 2b: do NOT drop `lr0` from the search on the strength of
"below resolution" here. The sweep measures a 0.09 effect in the region a search
actually explores, which is larger than this screen's own ME. Below resolution is
a statement about the average over the design, not about the search region.

### 9.5 Curvature is unchanged -- and is not about `lr0`

    §7 (lr0 1e-5..1e-2):  centre 0.2326 vs factorial 0.0910   diff +0.1416  t 121
    §9 (lr0 1e-3..1e-2):  centre 0.3821 vs factorial 0.1890   diff +0.1931  t 342
    pure error sd:        0.00227 -> 0.00110  (df 3 both)

The gap WIDENED. Raising the floor lifted the centre by +0.150 and the factorial
mean by only +0.096. So the collapse and the curvature had different causes:

  * collapse WAS `lr0` -- 45% -> 3% once the floor moved;
  * curvature is NOT `lr0` -- it is intrinsic to putting 24 factors at their
    extremes simultaneously, and no bound on any one of them changes it.

This is a finding about two-level screening on this problem, not a caveat to be
worked around: **a first-order model will not describe this design region**, and
the contrasts above remain valid main-effect estimates that must not be read as
a response surface. §8.5's hope that fixing `lr0` would improve model adequacy
was mistaken; it improved the data, not the model's fit.

### 9.6 What to carry into stage 2b

1. `bgr` is the strongest factor and is NEGATIVE (-0.093, the only one active at
   the simultaneous margin). Channel swap hurts on this dataset. Consider fixing
   it at 0 rather than spending search budget on it.
2. `include: [bgr, momentum, flipud, translate, degrees, mosaic]` at ME. Keep
   `lr0` in the search regardless (§9.4).
3. `mosaic` is again ACTIVE and POSITIVE in both screens. The pre-screen
   suggestion to cap it is refuted twice over.
4. `mixup` and `cutmix` are below resolution in both screens. No evidence to cap.

---

## 10. References

Every DOI below was resolved against the Crossref REST API on 2026-09-06, and
the author lists, volumes and page ranges are as that API returned them -- the
same practice `tune.yaml`'s reference block follows. Where memory and Crossref
disagreed, Crossref won (Box & Wilson is pages 1-38, not the 1-45 often quoted).

**The design.**

[1] Plackett, R. L., & Burman, J. P. (1946). The Design of Optimum
    Multifactorial Experiments. *Biometrika*, 33(4), 305-325.
    doi:[10.1093/biomet/33.4.305](https://doi.org/10.1093/biomet/33.4.305)
    — the screening design itself: N runs resolving N-1 orthogonal contrasts,
    used here at N = 64 for 24 factors (§1).

[2] Sylvester, J. J. (1867). Thoughts on inverse orthogonal matrices,
    simultaneous sign-successions, and tessellated pavements in two or more
    colours, with applications to Newton's rule, ornamental tile-work, and the
    theory of numbers. *The London, Edinburgh, and Dublin Philosophical
    Magazine and Journal of Science*, 34(232), 461-475.
    doi:[10.1080/14786446708639914](https://doi.org/10.1080/14786446708639914)
    — the Kronecker doubling `H_2n = [[H,H],[H,-H]]`. This is the construction
    `_hadamard(64)` uses at the top level, and it is the direct cause of §2's
    defect: every column below the split depends only on `i mod 32`, so rows `i`
    and `i+32` are identical there and an index-ordered prefix saturates at
    31 of 63 separable contrasts.

[3] Paley, R. E. A. C. (1933). On Orthogonal Matrices. *Journal of Mathematics
    and Physics*, 12(1-4), 311-320.
    doi:[10.1002/sapm1933121311](https://doi.org/10.1002/sapm1933121311)
    — Paley I, which `_hadamard` uses for the order-32 block (31 is prime and
    31 = 3 mod 4). Its presence is why this design is NOT a natural-order
    Walsh-Hadamard matrix and why `H[i,j] = (-1)^popcount(i & j)` does not hold
    here -- the false assumption behind the first, wrong diagnosis in §3.

[4] Hedayat, A., & Wallis, W. D. (1978). Hadamard Matrices and Their
    Applications. *The Annals of Statistics*, 6(6), 1184-1238.
    doi:[10.1214/aos/1176344370](https://doi.org/10.1214/aos/1176344370)
    — survey of the constructions and their statistical use; the reference for
    why mixing Sylvester and Paley blocks still yields a valid orthogonal design
    even though the row-index arithmetic changes.

**The analysis.**

[5] Lenth, R. V. (1989). Quick and Easy Analysis of Unreplicated Factorials.
    *Technometrics*, 31(4), 469-473.
    doi:[10.1080/00401706.1989.10488595](https://doi.org/10.1080/00401706.1989.10488595)
    — the PSE and the ME/SME margins. Note the method assumes the contrasts are
    INDEPENDENT estimates, which is exactly what §4 enforces by feeding it one
    representative per alias group: the partial screen had 63 contrasts that
    were really 7 distinct values repeated ~8x, and reporting df 18 off them was
    fabricated precision.

[6] Daniel, C. (1959). Use of Half-Normal Plots in Interpreting Factorial
    Two-Level Experiments. *Technometrics*, 1(4), 311-341.
    doi:[10.1080/00401706.1959.10489866](https://doi.org/10.1080/00401706.1959.10489866)
    — the half-normal plot written to `effects_halfnormal.png`.

[7] Box, G. E. P., & Wilson, K. B. (1951). On the Experimental Attainment of
    Optimum Conditions. *Journal of the Royal Statistical Society: Series B*,
    13(1), 1-38.
    doi:[10.1111/j.2517-6161.1951.tb00067.x](https://doi.org/10.1111/j.2517-6161.1951.tb00067.x)
    — replicated centre points as the source of both a pure-error estimate and
    the curvature check against the factorial mean (§7.2, §9.5). The rejection
    of a first-order model in both screens is this test doing its job, and is
    the classical signal to move to a second-order design rather than to read
    the main effects as a surface.

**The budget.**

[8] Bergstra, J., & Bengio, Y. (2012). Random Search for Hyper-Parameter
    Optimization. *Journal of Machine Learning Research*, 13, 281-305.
    No DOI (JMLR mints none). https://jmlr.org/papers/v13/bergstra12a.html
    — the "rule of 59": n = ln(1-0.95)/ln(1-p) draws to land in the best p of
    the space with 95% confidence, giving 58 trials for the top 5% and 298 for
    the top 1%. The basis for cutting stage 2b from 250 trials to 100 once
    screening reduced the space from 24 factors to 7 (`tune.yaml`, `optuna.trials`).

---

## 10. The upper bound, and a trap between the two sweeps

`result/lr0-upper/` extends the measurement above 1e-2, which §8.3 flagged as
untested ("nothing above it has been measured and none is advised"):

    lr0        J
    1.00e-2    0.42029    peak
    1.78e-2    0.40194
    3.16e-2    0.40961
    5.62e-2    0.38673
    1.00e-1    0.21408    falling away sharply

So `[1e-3, 1e-2]` is now confirmed from BOTH directions: below 1e-3 the model
stops training (§8.2), above 1e-2 J declines. The upper bound is an optimum, not
an untested ceiling, and needs no change.

### 10.1 The two sweeps are NOT one curve

They share only the `lr0` axis. Every other hyperparameter differs, because they
were run from different base configurations. An earlier version of this section
called `lr0-upper`'s base "near Ultralytics defaults" -- that was wrong. It is the
**stage-2b TPE winner** (trial 89 of `RoadSight-optuna-yolo26n-musgd-screened`),
whose seven searched values match that sweep's `args.yaml` exactly. So `lr0-upper`
is not a default-config sweep; it is a sensitivity analysis of `lr0` AROUND THE
TUNED OPTIMUM, which is a different and more useful thing:

| | `lr0-cliff` (§8.2) | `lr0-upper` (§10) |
|---|---|---|
| base | design CENTRE | **the TPE winner** (stage 2b trial 89) |
| `bgr` | 0.5 | 0.0009 |
| `mixup` / `cutmix` | 0.5 / 0.5 | 0.0 / 0.0 |
| `shear` / `perspective` | 5.0 / 0.0005 | 0.0 / 0.0 |
| `mosaic` | 0.5 | 0.223 |
| `lrf` | 0.505 | 0.01 |
| **J at lr0 = 1e-2** | **0.39361** | **0.42029** |

That 0.027 gap at an identical `lr0` is the two base configurations, not
run-to-run noise -- it is ~24x the measured pure-error sd of 0.00110, so reading
it as noise would badly overstate the experiment's variability.

**Do not concatenate the two `points.jsonl` files into a single J-vs-lr0 plot.**
The result would look like one curve with a discontinuity at 1e-2 and would
misstate both the optimum and the effect size. Plot them as two series, labelled
by base configuration, or re-run one grid at the other's base.

Each sweep is internally valid: within `lr0-cliff` all points share the centre
config, within `lr0-upper` all share the TPE-winner config, so each locates its
own feature correctly. That both put the best value at or adjacent to 1e-2, from
different starting configurations, is the stronger claim -- and it is consistent
with §9.4's finding that `lr0`'s effect depends on where the other factors sit.

---

## 11. If you retry screening: what the literature offers, and one free result (2026-09-08)

Written after §9-10 and `todo.md` §2a-post established that the PB screen's
active set only partly replicated across three independent searches, with
`lr0` -- the single most important factor near the optimum -- ranked inactive
by the screen. This asks the natural follow-up: is there a better screening
design, and is it worth re-running?

### 11.1 Zero-cost result: fANOVA on the trials already collected

Before proposing any new experiment, the 63 COMPLETE TPE trials already sitting
in `run/tune-optuna/RoadSight-optuna-yolo26n-musgd-screened/` can be mined
directly with Optuna's built-in `FanovaImportanceEvaluator`
(Hutter, Hoos & Leyton-Brown, "An Efficient Approach for Assessing
Hyperparameter Importance," ICML 2014 -- fits a random-forest surrogate to the
trial data, then runs functional ANOVA over it, so importance reflects
INTERACTIONS the surrogate captures, not just first-order corner-averaged
effects). This was already an unchecked item in `todo.md` §2b ("fANOVA
importances exported") and costs nothing -- no retraining, seconds of CPU:

    lr0          0.2657
    momentum     0.2400
    translate    0.2043
    mosaic       0.1402
    flipud       0.0735
    bgr          0.0685
    degrees      0.0079

Compare to the screen's ranking (|effect|/ME): `bgr` 2.56 (SME), `momentum`
1.57, `flipud` 1.46, `translate` 1.36, `degrees` 1.33, `mosaic` 1.26, `lr0`
0.85 (INACTIVE). fANOVA puts `lr0` FIRST where the screen put it LAST and
inactive -- an independent confirmation of `todo.md` §2a-post's finding, from a
purpose-built method rather than an ad-hoc Spearman check on random-startup
trials. `degrees` also drops to near-zero here (0.0079) despite being
ME-active in the screen, consistent with it being the weakest sign-agreement
case in §2a-post's cross-search table.

**Action, no new GPU time required:** re-run this fANOVA whenever a stage-2b
study accumulates more COMPLETE trials (the GA and Ray runs cannot feed it
directly -- fANOVA needs Optuna trial objects, not raw ndjson/results.csv --
but their (config, score) pairs could be loaded into a throwaway Optuna study
via `enqueue_trial` + manual `tell()` if a combined-evidence importance ranking
is ever wanted).

### 11.2 If a new screen is wanted: the two designs that fix the diagnosed problem

The PB screen's specific failure was not execution (§7-9 confirm it: orthogonal,
balanced, 32/32 rows reproduced bit-identically). It is structural: a
resolution-III two-level design estimates a main effect as a difference of means
between the factor's CORNERS, aliased with two-factor interactions, and this
project's own curvature test (t=342, §9.5) already proved the true surface is
not linear there. Two designs exist specifically to fix this:

**Definitive Screening Design (DSD)** -- Jones & Nachtsheim, "A Class of
Three-Level Designs for Definitive Screening in the Presence of Second-Order
Effects," Journal of Quality Technology 43(1), 2011, doi:10.1080/00224065.
2011.11917841. Three levels per factor (not two), and the construction
guarantees:
  - main effects unbiased by ANY second-order (quadratic or interaction)
    effect -- the exact bias mechanism diagnosed in `lr0`'s case;
  - no two second-order effects are confounded with each other;
  - runs = 2k + 1 for k continuous factors -- **for this project's 24 factors,
    49 runs, fewer than the PB screen's 68**, while resolving more.

  Caveat, found while checking whether this is a free upgrade (Partial
  Replication Strategies for DSDs with Second-Order Models, 2025,
  doi:10.3390/math13223602): **the base (unreplicated) DSD gives ZERO error
  degrees of freedom for k EVEN -- 24 is even.** It cannot estimate pure error
  on its own, the same problem the PB screen originally had before centre-point
  seeding was fixed (§1, this file). The fix is the same one already in this
  project's toolkit: add replicated centre/interior points with distinct
  seeds, e.g. the same 4-replicate pattern `pb_run_one` already uses. With that
  addition, total cost is roughly 49 + 4 = 53 runs -- still fewer than PB's 68,
  with materially better resolution.

**Morris / Elementary Effects screening** -- Morris (1991); modern treatment in
any global sensitivity analysis reference (e.g. the `SALib`/`gsa-module`
implementations). Runs r trajectories of one-at-a-time steps through the space,
each trajectory costing k+1 runs, and reports per factor:
  - mu* (mean absolute elementary effect) -- overall importance, analogous to
    a PB main effect but NOT corner-restricted;
  - sigma (std of the elementary effects) -- **directly the diagnostic that
    would have flagged `lr0`**: a factor whose effect size varies a lot
    depending on where the other factors sit (i.e. it interacts, or its effect
    is nonlinear) shows high sigma even if mu* looks moderate. A PB screen has
    no equivalent per-factor signal; it only has one aggregate curvature test
    for the whole design.

  Cost: r*(k+1) runs. At k=24, r=4 trajectories -> 100 runs (comparable to PB
  once its centre points are counted); r=8 -> 200 runs, better trajectory-level
  power at higher cost. There is direct precedent for using Morris specifically
  on deep-learning parameter screening (Raj et al., "A deep learning approach
  to calculate elementary effects of Morris sensitivity analysis," PAMM 2024).

### 11.3 What NOT to reach for here

**Sobol' / variance-based global sensitivity analysis** is the more complete
answer (captures full-order interactions, not just pairwise) but needs
O(1000s) of model evaluations even in its efficient (Saltelli) sampling scheme
-- infeasible at this project's per-run cost.

**Sequential bifurcation** is built for regimes with MANY factors (dozens to
hundreds) where FEW are expected to matter and factors can be meaningfully
grouped a priori; with 24 factors and no natural grouping, it offers little
over DSD/Morris here.

### 11.4 Recommendation, if screening is revisited

1. Re-run the fANOVA in §11.1 on-demand as stage-2b studies grow -- free,
   already scriptable, already partially confirms/refines the active set.
2. If new screening runs are budgeted: **Definitive Screening Design with 4
   replicated centre points (~53 runs)** over Morris (~100+ runs for
   comparable power) -- fewer runs, unbiased main effects under curvature,
   explicit per-factor quadratic terms, and it reuses this project's own
   proven centre-point-with-distinct-seeds pattern for the noise estimate
   Morris does not natively provide.
3. Either way, feed the RESULT back into `space:` bounds the way `lr0`'s floor
   was fixed (§8), not just into `optuna.include` -- §9's biggest single lesson
   was that narrowing a range beats searching it blindly.

---

## 12. Definitive Screening Design over all 24 factors -- launched 2026-09-08

Implementation of the §11.2 recommendation. New file `dsd_screen.py`, same
training machinery as the PB screen (`fold_datasets`/`train_one`, same 5-fold
`J`), reused rather than reimplemented.

### 12.1 Construction, and why it is trusted

Built via the `definitive-screening-design` PyPI package (Ongari; ports Jones &
Nachtsheim 2011's Paley-matrix algorithm, citing Xiao/Lin/Bai 2012's
conference-matrix generalisation -- inspected source, not a black box). Not
trusted on the package's own "validated against JMP" claim alone:
`verify_dsd_properties()` independently re-checks, on this project's exact
k=24 instance, every property a DSD is supposed to have --

    column balance:              max |sum| = 0  (exact)
    main effects mutually orthogonal:      max off-diag cross-product = 0
    main effects orthogonal to ALL 2FIs:   max |dot product| = 0
      (checked: 276 factor pairs x up to 22 other factors each = 6072 dot
      products, all exactly zero)

the same discipline `pb_matrix()` applies to its own Hadamard construction
before use.

24 factors -> 48 factorial rows (2k) + 1 built-in centre from the package's
construction. The built-in centre is DROPPED and replaced with 4 replicated
centre points at distinct seeds (base_seed+1..+4), the same reason PB uses 4:
identical seeds under deterministic training give a spread of exactly zero and
an undefined curvature test (todo.md Stage 2a). **Total: 52 runs -- fewer than
the 68-run PB screen, at higher resolution** (unbiased main effects under any
second-order effect; no 2FI-2FI pair fully confounded, max correlation 0.36).

### 12.2 A bug found and fixed before launch

The first run-order construction interleaved centre replicates by iterating
row-by-row over the 48 factorial rows, which let a centre point land BETWEEN a
foldover pair's two rows if the interleaving step happened to fall there:
verified 2 of 24 pairs were split this way before the fix. Separately, the
naive 2-GPU dispatch (round-robin by raw row position) split every pair across
the two workers, since paired rows sit at adjacent positions and `k % 2`
alternates between them.

Both fixed by restructuring the design around BLOCKS rather than rows: a block
is one complete foldover pair (both rows, never split) or one centre replicate.
Blocks are shuffled and interleaved (never mid-pair by construction), and
dispatch deals whole blocks to each worker. Re-verified after the fix:

    pair-blocks that are not valid foldover pairs: 0 (of 24)
    pairs split by a centre insertion:              0 (of 24, was 2)
    pairs split across the two GPU workers:          0 (of 24, either worker)
    rank of main-effects design vs. prefix size: identical clean 2m+1 growth
      to the pre-fix check (4 rows->rank 3, 8->5, ..., 48->25) -- the fix cost
      nothing, it only removed a real defect

This is the same category of mistake the PB screen's `run_order` fix (§2 of
this file) exists to prevent, caught here by verifying the ACTUAL final
`run_order`/`run_blocks` output rather than only the pre-assembly intermediate
list -- worth recording as a general lesson: verify the thing that ships, not
the thing that goes into building it.

### 12.3 Ranges: checked against Ultralytics and the small-dataset literature before launch

Every range in `space:` matches Ultralytics' vendor default search space
exactly (confirmed from `Tuner.__init__`'s actual source) except `lr0`
(already narrowed on this project's own measured evidence, §8). Two vendor
factors (`cls_pw`, `copy_paste`) are absent without a removal comment;
`copy_paste` is defensibly excluded (needs segmentation masks; `cutmix`'s own
comment -- "handles the no-segments case" -- implies the deliberate
substitution) but `cls_pw` looks like an unexplained gap, flagged for a
one-line comment rather than acted on.

Cross-checked against Ultralytics' fine-tuning guide's explicit small-dataset
guidance -- "For very small datasets, heavy augmentation can hurt more than it
helps. Try mosaic=0.5 or mosaic=0.0" -- against `mosaic`'s current [0,1] range.
Kept unnarrowed: this project's OWN evidence already shows BOTH extremes
underperform an interior value (`arm_eval.py`: mosaic=1.0 scored -0.011 vs
mosaic=0.5; `train_baseline.md`: mosaic=0 late via close_mosaic also hurt), which
is a curve with an interior optimum -- the exact shape PB's linear corners
cannot see and DSD's quadratic terms can. Narrowing the range would remove the
region the design exists to characterise.

`degrees=[0,45]` is better justified for this domain than generic small-data
guidance suggests: flight yaw already spans the full +/-180 deg in the real
data (tune.yaml header), so rotation augmentation is extending a variation axis
the dataset already contains, not inventing an unrealistic one. `shear` and
`perspective` remain unexamined vendor defaults -- the real data's gimbal pitch
is fixed to a narrow 5 deg band (-60 to -65 deg), which could argue either for
MORE augmentation (compensating for low natural pitch diversity) or LESS
(avoiding geometrically implausible views); no existing evidence resolves this,
flagged rather than changed.

**Verdict: no range changes made.** Full reasoning per factor group in the
2026-09-08 chat log; nothing here overrode without evidence.

### 12.4 Cost and status

    52 runs x 5 folds = 260 fold-trains x ~5.4 min/fold (measured, PB screen's
    own fold_timings) = ~23.4 h total, ~11.7 h wall on 2 GPUs.

Smoke-tested (row 0, all 5 folds, real training) before committing the full
run; reproduced its coded hyperparameters exactly after the run_order fix
(coded matrix is independent of run order by construction, confirmed
byte-identical before/after). Launched on both GPUs 2026-09-08; results and
analysis to follow in a later section once complete.

### 12.5 Results (complete, 2026-09-09)

All 52 rows complete, 5 folds each, no failures. ~11.5 h wall on two GPUs
(697.6 and 673.6 min per worker). J range 0.01111 .. 0.38284.

**A validation worth recording:** the DSD's first centre replicate came back
BIT-IDENTICAL to the PB screen's centre replicate -- J=0.38238, same seed 1,
same hyperparameters -- despite being produced by a different script and a
different design. Independent confirmation of both the level-mapping logic and
training determinism.

    residual sd  0.07540 (df 23)   <- the yardstick the effects are tested against
    pure error   0.00110 (df 3)    <- seed-to-seed at the centre ONLY
    ME 0.02300   SME 0.03856
    lack-of-fit  F = 4725.5 on (23,3) df, p = 4.4e-06

    factor        effect       t     verdict
    bgr          -0.03940   -3.54    ACTIVE (simultaneous)
    translate    -0.02551   -2.29    active
    momentum     -0.01272   -1.14    below resolution
    box          +0.01193    1.07    below resolution
    scale        +0.01169    1.05    below resolution
    degrees      -0.01112   -1.00    below resolution
    mosaic       +0.01026    0.92    below resolution
    ... (all 17 remaining factors |t| < 0.8, down to close_mosaic at 0.02)

    active (ME):  [bgr, translate]
    active (SME): [bgr]
    curvature: centre 0.38211 vs factorial 0.19427, t=329, significant

### 12.6 An analysis bug, found in this file's own output

The first version of `dsd_analyse()` tested each coefficient against PURE
ERROR (0.00110) rather than the model's RESIDUAL error (0.07540) -- a 69x
understatement of the yardstick. It returned **22 of 24 factors "ACTIVE
(simultaneous)" with |t| up to 243**, which is what prompted the check: a
screen that flags 22 of 24 factors has not found signal, it has lost its error
term.

The mistake is the exact one `stage2b.md`'s closing section already warned
about in writing -- *"the pure-error estimate is seed-to-seed variation at a
SINGLE design point... must not be quoted as the resolution of a comparison
between configurations"* -- committed against this project's own documented
guidance. Testing coefficients against pure error assumes the model is
correct; the lack-of-fit F of 4725 says it is not, by three orders of
magnitude. Fixed to use residual MS with a lack-of-fit F reported alongside,
so the inadequacy is visible next to the effects rather than hidden inside
their significance.

### 12.7 What the DSD actually answers

**The question it was run to answer -- "is there another `lr0` hiding among
the 17 factors the PB screen never resolved?" -- comes back NO.** Every one of
those 17 sits below |t| = 1.1, most below 0.8. `weight_decay`, `warmup_*`,
`hsv_*`, `shear`, `perspective`, `cls`, `close_mosaic`, `lrf`, `fliplr`,
`mixup`, `cutmix` are all flat against a design specifically built to be
unbiased by the second-order effects that hid `lr0` from the PB screen. That
is the clean negative result the re-screen existed to produce.

**Two designs, independent constructions, agree on the strongest signal.**
`bgr` is the sole SME survivor in BOTH the PB re-screen (§9.2) and this DSD,
and `translate` is active in both. That agreement across a two-level
Plackett-Burman and a three-level Definitive Screening Design is the strongest
factor-level evidence this project has.

**`lr0` is below resolution here (t=-0.49), and that is consistent, not
contradictory.** §9.2 already found `lr0` fell below resolution once its range
was narrowed to [1e-3, 1e-2] -- the cliff that made it dominant was removed by
the range fix. Both screens now agree on that too.

**The dominant finding is the lack of fit itself.** F=4725 (p=4.4e-06) and a
curvature t of 329 say the same thing from two directions: on this problem the
response is governed by second-order structure -- interactions and curvature --
not by main effects, and no screening design that reports main effects will
capture it. The PB screen's curvature test said this at t=342; the DSD, built
specifically to be robust to second-order effects, reproduces it at t=329 and
adds a formal lack-of-fit test quantifying how badly a linear model fails.

That is a stronger and more publishable statement than either screen alone:
**two independent designs, one two-level and one three-level, both conclude
that main-effects screening cannot describe this response surface.**
