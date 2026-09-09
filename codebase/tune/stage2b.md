# Stage 2b: searching the screened factors

Running log of every stage-2b search, what it produced, and what is still
unmeasured. Stage 1 (screening) is `pb_screening.md`; this is what came after it.

The search space for every run below is the same seven factors the completed
screen selected, over the bounds it was screened on (`pb_screening.md` §9.2, §8.3):

    lr0 [1e-3, 1e-2] log | bgr [0,1] | momentum [0.7,0.98] | flipud [0,1]
    translate [0,0.9]    | degrees [0,45] | mosaic [0,1]

---

## Run 1 -- Optuna TPE, 101 trials, 5-fold J  (COMPLETE)

`run/tune-optuna/RoadSight-optuna-yolo26n-musgd-screened/`, via `tune_optuna.py`.
Objective: `J`, the mean mAP50-95 over 5 CV folds, last-10-epoch mean.

    trials 101 (all COMPLETE, none NaN)
    best   J = 0.42349  (trial 89)
    mean   J = 0.39202     median 0.40358     worst 0.19456
    best - mean = +0.03147

Winning configuration (trial 89):

    lr0        0.009995      <- at the TOP of its range, i.e. on the boundary
    bgr        0.00088       <- effectively 0
    momentum   0.895005
    mosaic     0.222886
    translate  0.150779
    degrees    19.884887
    flipud     0.105160
    fold_scores  0.4336 0.4489 0.4379 0.3711 0.4259   (fold_std 0.0304)

Two of the seven landed where the screen predicted they would. The screen found
`bgr` strongly NEGATIVE (-0.093, its only factor significant at SME) and TPE drove
it to ~0. It found `lr0` positive at the centre and TPE pinned it at the ceiling.
That is a genuine cross-method agreement between an orthogonal screen and a
Bayesian search, and it is the clearest evidence so far that the screen's active
set is real rather than a noise artifact.

`lr0` sitting ON the boundary is the standard warning sign that a range is
clipping an optimum -- todo.md §2b says to treat a boundary factor as a flat
direction, not a result. It is NOT clipping here, and this is measured rather than
assumed: `result/lr0-upper/` sweeps `lr0` above 1e-2 at this exact configuration
and J falls away (0.4203 at 1e-2, 0.4019 at 1.78e-2, 0.3867 at 5.62e-2, 0.2141 at
1e-1). The bound coincides with the optimum; it does not hide one.

### What this run does and does not establish

It does NOT yet show that tuning improved anything. `best - mean = +0.031` is the
spread of a search, not a gain -- it is the winner's-curse quantity, measured
against the search's own mean rather than against an untuned arm.

**The decisive comparison has not been run.** There is no measurement of the
DEFAULT configuration on the same 5-fold surface. Everything available is on a
different surface or a different config:

| quantity | value | surface |
|---|---|---|
| TPE best (trial 89) | 0.42349 | 5-fold J |
| screen centre (all factors at midpoint) | 0.38211 | 5-fold J |
| yolo26n untuned baseline | 0.433 | **test split**, single run |

The 0.433 is not comparable to the 0.42349 -- different split, different
protocol, and todo.md forbids mixing the three surfaces. Comparing them would
suggest tuning made things worse, which the data does not support either way.

### Controls measured 2026-09-07 -- the search DID improve

Three control arms, all on the same 5 folds, same seed, same last-10-epoch
reduction, via `arm_eval.py` (same `fold_datasets`/`train_one` the search used):

| arm | J | fold sd | per-fold |
|---|---|---|---|
| TPE trial 89 | **0.42349** | 0.030 | 0.4336 0.4489 0.4379 0.3711 0.4259 |
| `recipe-default` | 0.38495 | 0.034 | 0.3819 0.4072 0.4093 0.3269 0.3994 |
| `baseline-recipe` | 0.40233 | 0.021 | 0.4040 0.4232 0.4128 0.3664 0.4052 |
| `vendor-default` | 0.37387 | 0.042 | 0.3640 0.4041 0.4095 0.3050 0.3868 |

Paired within fold, which is the test with power here:

    delta_search  = TPE - recipe-default   = +0.03854  t(4)=8.03  5/5 folds  SIGNIFICANT
    delta_total   = TPE - baseline-recipe  = +0.02117  t(4)=4.86  5/5 folds  SIGNIFICANT
    delta_recipe  = recipe-default - baseline-recipe = -0.01738
    check: -0.01738 + 0.03854 = +0.02117 = delta_total

Both clear the 0.0088 noise floor on J, and 5/5 folds is what the previous round
never achieved (tuning.md §2.4: 3/5 on mAP50-95, t=1.48, not significant).

**The magnitude is an UPPER BOUND, not an estimate.** Trial 89's J was selected as
the maximum of 101 trials scored on these same folds; the controls were selected
on nothing. That is winner's curse, and its scale here is not negligible --
best-minus-mean within the search is +0.031, the same order as delta_search
itself. The SIGN is secure (5/5 folds, t=8.03 is not a selection artifact); the
SIZE is inflated by an unknown amount. An unbiased figure requires an independent
seed (stage 3 replication) or the untouched test split. Last round's leader fell
0.0103 on reseed.

### Two findings from the controls

**1. The tuning recipe is WORSE than the baseline recipe** (delta_recipe =
-0.0174). MuSGD + batch 32 + close_mosaic 10 underperforms AdamW-auto + batch 16
+ close_mosaic 0 on this dataset. The search's +0.0385 was partly spent climbing
out of a hole the recipe dug, and only +0.0212 of it reaches the baseline. Worth
one run: trial 89's seven values ON the baseline recipe.

**2. `mosaic` at a good config behaves OPPOSITE to its screened main effect.**
`recipe-default` and `vendor-default` differ ONLY in mosaic (0.5 vs 1.0), and
mosaic 1.0 is 0.011 WORSE -- while the screen put mosaic's main effect at +0.046,
favouring high. Not a contradiction, the same lesson as `lr0` in
`pb_screening.md` §9.4: a PB main effect averages over all corner combinations
and is aliased with two-factor interactions, so it does not predict behaviour at
one specific good configuration. This is a concrete instance of that, and belongs
in the paper as one rather than as an abstract caveat.

---

## Run 2 -- Ultralytics genetic tuner, 100 iterations, val-split fitness (RUNNING)

Launched 2026-09-07 on GPU 0 via `tune_ultralytics.py --backend ga`, one card,
sequential (the GA mutates from the fittest of prior iterations, so it does not
parallelise; MongoDB-coordinated multi-worker tuning exists in this Ultralytics
version but was not used). ~9 h at the measured 5.4 min per 100-epoch train.

Output: `result/tune-ga-screened/ga/` -- `best_hyperparameters.yaml`,
`tune_results.ndjson`, `tune_fitness.png`, `tune_scatter_plots.png`.

### RESULT (2026-09-08): the negative finding reproduces, cleanly

100/100 iterations completed, 29742 s (8.26 h), no failures.

    best fitness 0.41694  at iteration 8 of 100 -- never improved in the
                           remaining 92 iterations
    mean 0.39125  sd 0.01096  median 0.39055  worst 0.36561

That shape -- best found early, flat or worse for the rest of the budget -- is
exactly what tuning.md §2.1 tested for on the earlier 25-gene runs. Reapplying
its two tests to THIS run, on its own 7-factor space with the fixed lr0 range:

**Permutation test (§2.1 method).** AUC of the best-so-far curve in the actual
iteration order vs. 20,000 random reorderings of the same 100 fitness values:

    observed AUC 41.497   null mean 41.323   5-95% band [40.934, 41.658]
    p = 0.2000  -- NOT distinguishable from a random reordering of its own trials

**Best-of-N vs. random sampling (§2.2 method).** (best - mean)/sd against the
expected maximum of N iid standard normals:

    observed 2.345 sd   expected (random, N=100) 2.507 sd
    5-95% band [1.889, 3.280]  -- INSIDE; not better than random sampling

Both tests reproduce tuning.md's original verdict almost exactly (that round's
N=100 yolo26n result: observed 2.17 sd against expected 2.51). **Reducing the
space from 25 to 7 factors and fixing the dead lr0 range -- the two conditions
`tune_ultralytics.py`'s docstring named as reasons the old verdict might not
carry over -- did NOT change the outcome.** Both hypotheses are now tested and
neither rescues the method: the Ultralytics GA's mutation/evolution operators are
not exploiting the structure this project's own screen demonstrated exists.

### GA vs. TPE: the two searches disagree on where the optimum is

    factor       GA best (it.8)   TPE best (t.89)
    lr0               0.00661          0.01000
    bgr               0.00462          0.00088
    momentum          0.98000          0.89501
    flipud            0.00123          0.10516
    translate         0.10000          0.15078
    degrees           0.00069         19.88489     <- near-opposite
    mosaic            1.00000          0.22289     <- near-opposite

Cannot be read as "one is right, one is wrong" without more evidence -- different
objective (val-split single-run fitness vs. 5-fold J) and different noise level.
But `degrees` and `mosaic` are not close by any reading, which is itself a data
point: neither search has pinned down a stable optimum, consistent with a fitness
surface too flat/noisy for either method to resolve at this budget.

### Doing the SAME two tests on TPE, for a fair methodological comparison

Not comparing the two searches' raw fitness numbers -- different surfaces, ruled
out by design (see the module docstring). Comparing whether EACH search beat
random reordering of ITS OWN trials is surface-independent and fair:

    TPE (101 trials, 5-fold J):
      permutation p = 1.0000  -- best-so-far grows FASTER than every one of
                                 20,000 random reorderings. Order matters.
      best-of-N: observed 0.902 sd vs. expected 2.511 sd -- BELOW the random band

The two tests disagree for TPE, and the permutation test is the one to trust: it
is distribution-free, while best-of-N-sd assumes the trial values are
approximately normal. TPE's are not -- one trial scored 0.195 against a mean of
0.392, a fat low tail that inflates sd and depresses (best-mean)/sd without
reflecting worse search. The permutation result is unambiguous: p = 1.0 means
NONE of 20,000 reshuffles produced as fast a best-so-far climb as TPE's actual
trial order. That is what a working adaptive search looks like.

**Net verdict:** by the assumption-free test, TPE demonstrably exploits structure
across its 101 trials; the GA, on the same reduced 7-factor space that was
supposed to give it a fair chance, does not (p = 0.20, statistically
indistinguishable from randomly reordering its own 100 trials). Recommendation:
proceed with TPE's trial 89 as the stage-2b candidate; do not spend further
budget on the GA backend for this problem -- the negative result from
tuning.md §2.1-2.2 was not an artifact of dimensionality or the dead lr0 range,
it reproduces under the corrected conditions.

**Why the GA is being tried after TPE, and why tuning.md's negative result on it
does not carry over.** §2.1 of that document found the GA's operators contribute
nothing over a random reordering of its own trials, and §2.2 found it behind
plain random sampling. Both were measured under conditions that no longer hold:

  * 25 genes then, 7 now -- and §2.3's own conclusion blames dimensionality
    ("25 genes at 100 to 300 trials cannot resolve effects of this size");
  * no gene had a detectable effect then; six do now (`pb_screening.md` §9.2);
  * `lr0` then spanned [1e-5, 1e-2], where 45% of configurations do not train.
    The Ultralytics tuner selects parents WEIGHTED BY FITNESS, so nearly half its
    population was J ~ 0 -- enough on its own to produce §2.1's result without the
    operators being at fault.

**Surface caveat, which matters for comparing Run 1 to Run 2.** The GA scores by
Ultralytics `fitness` on the **val split from a single training run**. Run 1
scores by 5-fold `J`. These are different surfaces and different variances: the
GA's per-trial signal is noisier, so it should be expected to need more
iterations to resolve the same effect, and its best fitness must NOT be compared
numerically to Run 1's best J.

---

## Still unmeasured

1. ~~The default arm on 5-fold J~~ -- DONE 2026-09-07, see above.
2. ~~Tuned vs default, paired within fold~~ -- DONE, +0.0385 / +0.0212, both 5/5.
3. **Replication of trial 89 at an independent seed.** THE outstanding item: it
   is what converts delta_search from an upper bound into an estimate.
   `--replicate` exists for this and uses seed+1 by construction.
4. **Trial 89's hyperparameters on the BASELINE recipe** (~28 min), given
   delta_recipe is negative.
5. **Test.** 229 images, never seen by any fold (`kfold_report.md` guarantees
   it). Opened once, at the end, on the finally selected configuration.

### A leakage note that must reach the paper

The k-folds are cut from **pooled train + valid (1187 images)**, and both screens
used all five folds. So the factor list (`optuna.include`) was selected using the
same folds any tuned-vs-default comparison would be scored on. That bias is
one-directional -- it favours the tuned arm.

Consequence for reading the eventual result:

  * if tuned does NOT beat default on the folds, believe it -- a null on data
    biased toward tuning is a strong negative;
  * if tuned DOES beat default on the folds, treat it as provisional and let the
    test split decide.

The fully clean alternative would have been to screen on a subset of folds and
hold the rest back. That is a limitation to state, not something worth 32 GPU
hours to redo.


---

## Run 3 -- Ultralytics Ray Tune (ASHA + Optuna), 100 iterations, 2 GPUs (COMPLETE)

Launched via `tune_ultralytics.py --backend ray --iterations 100 --gpu-per-trial 1`
as ONE process with both GPUs visible -- `run_ray_tune` does not restrict which
GPUs it uses, Ray auto-detects everything the process can see and schedules
trials onto them itself. Running it as two processes each pinned to one GPU
(the pattern used for TPE and the GA) would have started two separate local Ray
clusters on the same ports and collided; confirmed via `nvidia-smi` mid-run that
one process correctly drove both cards concurrently.

Two bugs fixed before the real run, both caught by smoke-testing at 2-4
iterations first rather than trusting the vendor example: `result_grid.
get_best_result()` raised "No metric is provided" because Ultralytics sets the
scoring metric on the ASHA scheduler, not on `TuneConfig` -- fixed by passing
`metric=TASK2METRIC[model.task]` and `mode='max'` explicitly.

    100/100 iterations, 1h 19m 48s wall (started 00:50:05, finished 02:09:53)
    best metrics/mAP50-95(B) = 0.39802 at iteration 100 (trial 517f2d12)
    lr0=0.00357  bgr=0.374  momentum=0.919  flipud=0.241
    translate=0.441  degrees=0.109  mosaic=0.841

Roughly 6x faster than the GA's 8.26 h for the same 100-iteration budget: ~2x
from running both GPUs, ~3x more from ASHA pruning most trials before they reach
full budget. Rung distribution over the 100 trials -- 59 stopped at 10 epochs,
28 at 30, 9 at 90, 4 reached the full 100 -- means only ~26% of the maximum
possible epoch-budget (2640 of 10000 trial-epochs) was actually spent.

### Does the scheduler half work? Yes -- promotion tracks quality

Mean epoch-10 score by the final rung a trial reached:

    stopped at  10 epochs (n=59): mean epoch-10 score 0.2367
    stopped at  30 epochs (n=28): mean epoch-10 score 0.2991
    stopped at  90 epochs (n= 9): mean epoch-10 score 0.3199
    reached    100 epochs (n= 4): mean epoch-10 score 0.3172

Monotonically increasing (the tiny dip at 100 is 4 trials, noise). ASHA is
correctly promoting the trials that were already ahead at the common checkpoint,
which is what successive halving is supposed to do.

### Does the search half work? On the one fair test available -- no

**A trap, avoided deliberately.** ASHA gives different trials different training
budgets (10, 30, 90 or 100 epochs), so re-running GA's/TPE's permutation test on
the RAW per-trial fitness column would silently mix partial and full trains and
the result would be meaningless -- a run that got pruned at 10 is not a worse
config, it may just not have been given the chance the others got. The one
number every one of the 100 trials shares before any pruning decision is fired
is its score AT EPOCH 10. That is the fair, apples-to-apples series to test,
using the trials' actual start order (from `Trial ... started with
configuration:` in the log, n=100, all recovered).

    permutation test: observed AUC 33.842 vs null mean 34.048, 5-95% [33.379, 34.560]
                       p = 0.7302 -- NOT better than a random reordering of its
                       own trials (sits on the WORSE side of typical, though not
                       outside the 5-95% band)
    best-of-100 vs random: observed 1.406 sd  vs  expected (random) 2.503 sd,
                       band [1.886, 3.277] -- OUTSIDE, on the low side

Both point the same way: on this proxy, the sequence of proposals did not
improve over the run, and the best value found is below what plain random
sampling of 100 configurations would be expected to deliver.

**What this does and does not mean.** It does NOT simply reproduce the GA's
p=0.20 negative result under another backend. Optuna's search_alg here is not
optimizing epoch-10 performance -- it is fed whatever value ASHA reports when a
trial is pruned or completes, which is a mix of 10-, 30-, 90- and 100-epoch
scores across its history. A model trained on that heterogeneous-fidelity signal
has no particular reason to also improve on a FIXED 10-epoch proxy, so this test
answers "did the search improve on the one budget I could measure fairly across
all 100 trials," not "did Optuna's actual internal objective improve." It is
still the most informative test available without re-training anything, and it
gives no evidence of directed search on this run.

### Same-surface comparison: GA vs. Ray, both score plain val-split mAP50-95

Unlike TPE (5-fold J, a different surface by design -- see this file's header),
GA and Ray share the exact same metric (`metrics/mAP50-95(B)`, single run, val
split, same data.yaml) because `tune_ultralytics.py` requests that metric
explicitly for both backends. That makes this one comparison in this document
that IS apples-to-apples on raw fitness:

    GA  (100/100 iterations, every trial full 100 epochs, 1 GPU, 8.26 h): best 0.41694
    Ray (100/100 iterations, ASHA-pruned,             2 GPUs, 1.33 h):    best 0.39802

GA found a better peak on the metric both share, at ~6x the wall time on half
the hardware. Plausible reason: ASHA's grace_period=10 can prematurely kill a
config that starts slowly but would have been strong at 100 epochs -- a known
risk of successive halving on short, noisy early signals, and this dataset's
977 training images make early-epoch mAP50-95 particularly noisy. This is NOT
evidence the GA's search structure is sound (§Run 2 already showed p=0.20,
statistically indistinguishable from random, on its own trials) -- it is
evidence that exhaustive full-budget evaluation of 100 random-ish configs beats
aggressively-pruned evaluation of 100 random-ish configs, which is a claim about
budget allocation, not about either method's search intelligence.

### Three-way disagreement on the winning configuration

    factor       GA (it.8)   TPE (t.89)   Ray (it.100)
    lr0            0.00661      0.01000       0.00357
    bgr            0.00462      0.00088       0.37384    <- disagrees with both
    momentum       0.98000      0.89501       0.91896
    flipud         0.00123      0.10516       0.24084
    translate      0.10000      0.15078       0.44053
    degrees        0.00069     19.88489       0.10870
    mosaic         1.00000      0.22289       0.84051

Three independent search methods, three different answers, with `bgr` now the
starkest disagreement (Ray's winner has it at 0.37, both others near 0). Adds to
Run 2's `degrees`/`mosaic` disagreement: no method has located a stable optimum,
consistent with a fitness surface too flat or noisy at this budget for any of
the three approaches to resolve reliably.

### Recommendation

For accuracy, nothing here changes the answer: **TPE trial 89 remains the
stage-2b candidate**, still pending the seed-89 replication (this file's "Still
unmeasured" list). Ray/ASHA is the right tool when wall-clock budget is the
binding constraint and a several-percent risk of pruning a slow-starting good
config is acceptable; it is not a reason to prefer its winner over TPE's. The
GA is not recommended for this problem regardless of Run 3 -- its own
permutation test (Run 2) already showed no directed search, independent of
anything found here.
---

## Stage 3 -- replication and verify (COMPLETE, 2026-09-08)

### Replication: top-5 finalists at an independent seed (seed 1, search ran at seed 0)

    trial   search_J   replicate_J   mean_J    pooled_sd
     89      0.42349     0.42373     0.42361    0.02541
     37      0.41698     0.42358     0.42028    0.02478
     77      0.41787     0.41931     0.41859    0.02812
     79      0.41398     0.41301     0.41349    0.02023
     59      0.41244     0.41455     0.41349    0.02419

No finalist collapsed on reseed -- every delta fell between -0.00097 (trial 79)
and +0.00660 (trial 37), all near the noise floor. This is a materially
different outcome from the previous round, whose leader dropped 0.0103 on
reseed (a drop LARGER than the 0.0088 J noise floor -- the winner's-curse
failure `LOCAL_HANDOFF.md` records).

**Selected trial 89 by the predeclared rule** (mean over both seeds, tie-break
to smaller pooled sd) -- but honestly: its lead over runner-up trial 37
(gap 0.00333) is INSIDE 89's own pooled sd (0.02541). The tool's own check
flags this as not separable. Read trials 89 and 37 as a statistically
indistinguishable top pair, not a clean single winner; trial 89 is what the
predeclared rule selects and what was carried into `--verify`.

### Verify: retrained once on the full train split, val and test scored once

    split   mAP50    mAP50-95   precision   recall
    val     0.7720    0.4233     0.845      0.714
    test    0.7669    0.4397     0.796      0.737

    vs. untuned baseline (test):
      mAP50:     0.7793 -> 0.7669   (-0.0123)
      mAP50-95:  0.4330 -> 0.4397   (+0.0067)

    Both |delta| < 0.032 (single-split noise floor). NEITHER is resolvable
    from one 229-image test split.

Per-class test mAP50-95, tuned vs. the yolo26n baseline row
(`result/baseline/baseline_report.md`):

    class            baseline   tuned    delta
    roundabout         0.663    0.670   +0.007
    t_intersection      0.260    0.286   +0.026
    x_intersection      0.377    0.363   -0.014

`t_intersection` -- the weakest class at baseline -- moved the most, positively;
`x_intersection` moved negatively. No per-class noise floor has been
established for this project (class-level instance counts are far smaller than
the pooled test set), so none of these three should be read as resolved either;
they are reported for completeness, per `todo.md`'s "report all four cells"
and per-class rule, not as findings.

`verify.json` now carries checkpoint sha256
(`4877c33c495...31b51e`), environment versions (torch 2.13.0+cu130,
ultralytics 8.4.131, CUDA 13.0), and per-class test metrics, closing the gaps
`todo.md`'s Stage 3 checklist named.

### THE VERDICT

**No accuracy gain is demonstrated.** The primary predeclared metric (test
mAP50-95) moved +0.0067 in the favourable direction; the secondary one (test
mAP50) moved -0.0123 in the unfavourable direction; both are inside the
0.032 single-split noise floor established at the start of this round. This is
the terminal, honest answer to the question this entire campaign was run to
answer.

**What this result is NOT:** it is not evidence the pipeline is broken, and it
is not a wasted effort. Every piece of supporting evidence gathered this round
points the same way and calibrates expectations correctly in advance of this
number landing:

  - `todo.md`'s literature review (search "similar work"): a directly
    comparable 2026 YOLO-HPO paper reports 13-21% mAP gains, but on datasets
    5-7x this one's size and with NO variance reporting anywhere; the few-shot
    detection literature states plainly that with "few hundred training
    images, hyperparameter gains tend to be within the noise variance of the
    problem."
  - `delta_search` on the 5-fold surface (+0.0385, `stage2b.md` Run 1) was
    already flagged as an UPPER BOUND inflated by winner's-curse selection --
    the replication step existed specifically to find out how much of it was
    real. The test-split result above is consistent with most of it having
    been selection, not signal: J moved by tens of thousands more than test
    mAP50-95 did.
  - `pb_screening.md` §9.5's curvature finding (t=342) already said a
    first-order model cannot describe this problem; three independent
    stage-2b searches (TPE, GA, Ray) landing on three different "optimal"
    configurations was the second piece of the same evidence.

The methodologically strongest, most defensible claim available from this
project is: **on a 977-image detection dataset, careful multi-method
hyperparameter tuning -- two Plackett-Burman screens, three independent
searches (TPE, GA, Ray+ASHA), five-finalist replication at an independent
seed, and a single held-out-test verification -- does not produce an accuracy
gain distinguishable from the dataset's own measurement noise.** That is a
citable, useful negative result, not a failure to find one.

### What is still open, if a real answer is wanted

**Paired k-fold** (`todo.md` Stage 3, still unchecked) is the one remaining
test with the statistical power to actually resolve an effect this size --
five paired deltas and a t-statistic, differenced within fold so partition
variance cancels, the same design that gave the previous round's yolo26n
result a usable (if still non-significant) signal (tuning.md §2.4: mean
+0.0289, t=1.48). Everything needed to run it already exists (`kfold/
kfold_train.py`, `kfold/kfold_tuning_paired.py`) but was built for the old
yolo11s study and needs repointing at `selected.yaml` and the yolo26n head
(see `LOCAL_HANDOFF.md`'s "If the control does not settle it" section for the
exact adaptation needed). Budget: ~half a day, per that section's own
estimate.

---

## Stage 3b -- paired k-fold, tuned vs untuned (COMPLETE, 2026-09-09)

The test `todo.md` flagged as "the only comparison here with the power to
resolve an effect the size of the one being claimed." Five within-fold deltas
and a t-statistic, instead of one difference between two 229-image numbers.

### Design, and why two new runs were needed

An earlier paired comparison already existed (`stage2b.md`, "Controls
measured": delta_search +0.0385, t=8.03) but was **selection-biased**: trial
89's seed-0 fold scores ARE the data it was selected on, differenced against
controls that were selected on nothing. The clean test pairs at a seed
**neither arm was selected on** -- seed 1, where the tuned arm already had
fold scores from Stage 3 replication and the controls did not:

    arm                seed 0 (selection)      seed 1 (clean)
    tuned (trial 89)   0.42349  <- selection   0.42373  (from replication)
    recipe-default     0.38495                 0.38963  (run for this test)
    baseline-recipe    0.40233                 0.38845  (run for this test)

### PRIMARY RESULT (seed 1, unbiased)

    delta_search (tuned - recipe-default) -- did the SEARCH help?
      per-fold: +0.0493  +0.0025  +0.0580  +0.0488  +0.0119
      mean +0.03410   sd 0.02504   t(4) = 3.04   p = 0.0382   5/5 folds
      -> SIGNIFICANT at 0.05

    delta_total (tuned - baseline recipe) -- better than the baseline?
      per-fold: +0.0415  +0.0174  +0.0511  +0.0575  +0.0089
      mean +0.03528   sd 0.02121   t(4) = 3.72   p = 0.0205   5/5 folds
      -> SIGNIFICANT at 0.05

Both significant, both won 5/5 folds, both ~4x the 0.0088 J noise floor. This
is the first statistically significant tuning gain this project has produced --
the previous round's equivalent was t=1.48, 3/5 folds, not significant
(tuning.md §2.4).

### How much of the original number was winner's curse

    delta_search: +0.03854 (seed 0, biased)  ->  +0.03410 (seed 1, clean)   -12%

`delta_search` shrank only 12% when moved off the selection seed. The bulk of
that effect is real, not selection. (`delta_total` moved the other way,
+0.0212 -> +0.0353, but that is driven by the CONTROL, not the tuned arm --
see below.)

### The caveat that limits how hard this can be pushed

Seed-to-seed stability of each arm, same config, seeds 0 vs 1:

    tuned (trial 89)   0.42349 -> 0.42373   +0.00024
    recipe-default     0.38495 -> 0.38963   +0.00468
    baseline-recipe    0.40233 -> 0.38845   -0.01387   <-

The tuned configuration is remarkably stable across seeds (0.0002), but
`baseline-recipe` swings 0.0139 -- larger than the 0.0088 noise floor and
comparable to the effect being measured. A `delta_total` computed from any ONE
seed therefore carries that much uncertainty on top of what the within-fold
paired test reports, and its p-value is correspondingly optimistic. The five
paired deltas capture fold variance; they do not capture control-arm seed
variance. `delta_search` is the more trustworthy of the two numbers, both
because its control is the stabler arm and because it isolates the search from
the recipe change.

### THE TENSION WITH THE TEST-SPLIT RESULT, STATED PLAINLY

    paired 5-fold J   (this section):     +0.0341,  p = 0.038,  SIGNIFICANT
    single test split (Stage 3 verify):   +0.0067 mAP50-95, inside noise
                                          -0.0123 mAP50,     inside noise

These are not contradictory, and the difference is the whole point of the
leakage caveat this project has carried since `todo.md` §2a-post:

  * **The fold surface is the surface tuning was performed on.** The PB and DSD
    screens chose the factor list using these folds; TPE chose the values using
    these folds. J on these folds is not independent of the tuning process.
  * **The test split is the only untouched data.** 229 images, never seen by
    any fold, opened once.
  * **Power differs enormously.** Paired k-fold differences out partition
    variance; a single test comparison has none of that and a 0.032 noise floor.

So the honest joint reading is: **tuning produced a real, statistically
significant improvement on the cross-validation surface it was tuned against,
and that improvement did not reproduce at resolvable magnitude on held-out
test data.** Both halves are true and both belong in the write-up. The first
without the second would overstate the result; the second without the first
would understate the search's demonstrated effect on the objective it actually
optimised.

The direction agrees on the primary metric (test mAP50-95 moved +0.0067, same
sign), which is weakly consistent with a small real effect diluted by test-set
noise -- but 229 images cannot resolve it, and this project has no more
held-out data to spend on the question.
