# Tuning campaign: result summary and recommendation

This is the single place to read to answer three questions without
reconstructing the answer from `todo.md`, `tuning.md`, `pb_screening.md`,
`stage2b.md` and this directory's `result/` subfolders each time:

1. What optimization/tuning methods were actually tried?
2. Is there anything else worth doing?
3. Does any of it amount to a satisfactory, justifiable result?

Everything below is derived from files already on disk; nothing here retrains
anything. Where a number needs its exact provenance, the source file is named.

---

## 1. The answers, up front

**1. Seven independent methods were tried**, spanning two screening designs, three
global adaptive searches, one local exhaustive design, and a formal replication
+ verification protocol. This is not an under-explored search space.

**2. Nothing left in the hyperparameter-search family is worth doing.** Four
independent search methods (genetic algorithm, TPE/Optuna, Ray+ASHA, and a
fixed local grid) all reach the same place. The remaining open items (§5) are
cheap, incremental, and none of them is expected to change the answer. The one
thing that *would* plausibly move the number -- more or better-labeled training
data -- is outside the scope of a tuning campaign entirely.

**3. Yes, conditionally, and the condition matters.** On the surface tuning was
actually performed against (5-fold cross-validation, `J`), the gain is real and
statistically significant. On the one surface that was never touched during
search (the held-out test split), the gain is not distinguishable from noise.
Both statements are true simultaneously and both belong in any write-up (§4).
That joint statement -- not either half alone -- is the citable result, and it
is a stronger, more honest one than most published YOLO-HPO work offers (§4.3).

---

## 2. Everything that was tried

| Stage | Method | Scope | Budget | Headline finding |
|---|---|---|---|---|
| 0 | Baseline architecture sweep | 17 configs (yolo26/11/v8 x n-x, rtdetr l/x) | 17 x 100-epoch trains | `yolo26n` is 4th of 17 on test mAP50-95 at the lowest latency/GFLOPs of any competitive point (`result/model_selection.md`) |
| 1 | Model selection | Pareto frontier, accuracy vs. workstation latency | benchmark only | `yolo26n`, one2many (NMS) head selected; capacity does not buy accuracy on 977 training images (`result/model_selection.md` §1) |
| 2a | Plackett-Burman screen, round 1 | 24-25 factors, 64+4 rows x 5 folds | 340 fold-trains | 45% of rows failed to train -- driven by `lr0`'s dead low range; range fixed to [1e-3, 1e-2] (`pb_screening.md` §7) |
| 2a | Plackett-Burman screen, round 2 (re-screen) | same 24 factors, fixed `lr0` range | 340 fold-trains | collapse 45% -> 3%; active set (ME): `bgr, momentum, flipud, translate, degrees, mosaic`; curvature significant (t=342) -- first-order model does not fit (`pb_screening.md` §9) |
| 2a | Definitive Screening Design (DSD) re-screen | all 24 factors, 3-level, orthogonal to all 276 two-factor interactions | 52 rows x 5 folds = 260 fold-trains | confirms PB: active(SME) = `[bgr]`, active(ME) adds `translate`; all 17 factors PB never resolved come back flat; lack-of-fit F=4725 -- a second, independent design agreeing the surface is not linear (`pb_screening.md` §12) |
| 2b | Optuna TPE, screened 7-factor space | 101 trials, 5-fold `J` objective, pruned | 355 fold-trains (505 unpruned-equivalent) | best J=0.42349 (trial 89); permutation test p=1.0 -- demonstrably directed search (`stage2b.md` Run 1) |
| 2b | Ultralytics genetic tuner (GA) | same 7 factors, val-split fitness | 100 iterations, 1 GPU, 8.26h | best found at iteration 8, never improved in 92 more; permutation test p=0.20 -- indistinguishable from randomly reordering its own trials (`stage2b.md` Run 2) |
| 2b | Ray Tune (ASHA + Optuna) | same 7 factors, multi-fidelity | 100 iterations, 2 GPU, 1.33h | ASHA's promotion is sound (monotonic epoch-10 -> rung correlation); the search itself shows no directed improvement on the one fair fixed-fidelity proxy available (p=0.73) (`stage2b.md` Run 3) |
| 2c | **Local exhaustive grid** (this addendum, 2026-09-09) | 3 factors (`bgr`,`momentum`,`translate`) x 3 levels around trial 89, other 4 fixed | 27 points x 5 folds = 135 fold-trains, ~6h on 2 GPU | centre cell reproduces trial 89 bit-identically (0.42349); it is also the BEST of all 27 cells -- a fourth, non-adaptive method agrees (`tuning.md` §10, `result/tune-gridsearch/README.md`) |
| 3 | Replication at independent seed | top-5 TPE finalists, seed 1 vs. search seed 0 | 25 fold-trains | no finalist collapsed (unlike the previous project round); trial 89 selected, but its lead over runner-up trial 37 is inside its own pooled sd (`stage2b.md`) |
| 3 | Held-out test verification | trial 89, full retrain, val+test scored once | 1 train | test mAP50-95 +0.0067, test mAP50 -0.0123, both `< 0.032` noise floor -- **no accuracy gain demonstrated** on this split (`stage2b.md`) |
| 3b | **Paired k-fold, tuned vs. untuned** | 5 folds, differenced within fold, independent seed (1) | ~20 fold-trains | delta_search +0.0341, t(4)=3.04, p=0.038, 5/5 folds -- **significant**; delta_total +0.0353, t(4)=3.72, p=0.021, 5/5 folds -- significant (`stage2b.md` Stage 3b) |
| 4 | Deployment benchmarking (separate axis; not an accuracy lever) | Orin NX, Pi 5 fully re-run; Orin Nano withdrawn pending re-run | benchmark only | Orin NX clears the 30 FPS / 640px budget by 3-13x on every GPU format; Pi 5 cannot clear it with anything tested (`bench/result/result.md`) |

**Total independent search methods on the accuracy question: 4** (GA, TPE,
Ray/ASHA, local grid), plus 2 screening designs of different families
(Plackett-Burman, Definitive Screening) that agree with each other on the
active factor set. This is a materially more thorough search than a single
paper's worth of HPO -- most published YOLO-HPO work (see §4.3) runs one
method once.

---

## 3. Where the four search methods agree and disagree

Winning configuration per method (only Stage 2b/2c methods produce a full
7-value config; GA and Ray optimize the same val-split metric as each other,
TPE and the grid optimize 5-fold `J` -- see `stage2b.md`'s header for why these
are not numerically comparable across surfaces):

| factor | GA (it.8) | TPE (t.89) | Ray (it.100) | Grid (best cell) |
|---|---|---|---|---|
| lr0 | 0.00661 | 0.01000 | 0.00357 | 0.01000 (fixed) |
| bgr | 0.00462 | 0.00088 | 0.37384 | 0.00088 |
| momentum | 0.98000 | 0.89501 | 0.91896 | 0.89501 |
| flipud | 0.00123 | 0.10516 | 0.24084 | 0.10516 (fixed) |
| translate | 0.10000 | 0.15078 | 0.44053 | 0.15078 |
| degrees | 0.00069 | 19.88489 | 0.10870 | 19.88489 (fixed) |
| mosaic | 1.00000 | 0.22289 | 0.84051 | 0.22289 (fixed) |

Three independent adaptive searches land on three different "optimal"
configurations, disagreeing most starkly on `bgr` (0.005 / 0.001 / 0.37) and
`degrees`/`mosaic` (GA near zero on both, TPE near-opposite). That disagreement
is itself evidence, not noise to explain away: it is what a fitness surface
with significant curvature and no strong linear structure (`pb_screening.md`
§9.5, §12: lack-of-fit F=4725) is expected to produce -- three samplers
exploring a flat-ish, bumpy region will each settle wherever they happened to
start climbing.

**What they do agree on:**
- `lr0` near or at 0.01 (GA, TPE, grid) -- Ray's 0.00357 is the outlier, and
  Ray's own search showed no directed improvement (p=0.73), so its point
  carries less weight.
- `bgr` near 0 in two of three searches (GA, TPE) and confirmed as the
  strongest, most consistent factor by **two independent screening designs**
  (PB round 2 and DSD both put `bgr` as the sole SME/DSD-significant factor).
- The local grid -- built specifically around the factors with the most
  cross-method agreement -- could not beat TPE's trial 89 anywhere in a
  27-point neighbourhood, which is the strongest available evidence that trial
  89 sits at (or statistically indistinguishable from) a local optimum, not
  merely a lucky adaptive-search draw.

---

## 4. Is this a satisfactory, justifiable result?

### 4.1 The honest joint statement

Quoting `stage2b.md`'s Stage 3b conclusion directly, because it is the most
precise available phrasing and should not be paraphrased into something
stronger or weaker:

> **Tuning produced a real, statistically significant improvement on the
> cross-validation surface it was tuned against, and that improvement did not
> reproduce at resolvable magnitude on held-out test data. Both halves are
> true and both belong in the write-up.**

Concretely:

| surface | quantity | value | resolvable? |
|---|---|---|---|
| 5-fold `J` (tuning surface), paired within fold | delta_search | +0.0341, t(4)=3.04, p=0.038, 5/5 folds | **yes, significant** |
| 5-fold `J`, paired within fold | delta_total (vs. baseline recipe) | +0.0353, t(4)=3.72, p=0.021, 5/5 folds | **yes, significant** |
| held-out test (229 images), single comparison | delta test mAP50-95 | +0.0067 | no -- inside 0.032 noise floor |
| held-out test, single comparison | delta test mAP50 | -0.0123 | no -- inside 0.032 noise floor |

Both are real findings about different things. The paired k-fold result is the
statistically powered comparison (5 paired deltas, partition variance
differenced out); the test-split result is the only comparison on data no part
of tuning ever touched, but a single 229-image split has a 0.032 noise floor
and cannot resolve an effect this size on its own. Neither result cancels the
other; they answer different questions ("did the search improve the objective
it was optimizing" vs. "does that improvement generalize to unseen data at a
magnitude this one split can detect").

### 4.2 Why the test-split result doesn't simply confirm or refute the paired result

The fold surface and the test split are not independent measurements of the
same population effect in the way two test splits would be. The 5 folds were
used to *select* the factor list (both screens) and the winning values (TPE).
The test split was opened exactly once, on one configuration. So the paired
k-fold number is the best-powered estimate of the effect *on the surface
search actually optimized*, while the test number is a single, low-power,
but leakage-free check. `stage2b.md`'s own leakage note (§"A leakage note that
must reach the paper") already flags this and predeclares the correct reading:
a null on data biased toward tuning is a strong negative; a positive on that
data is provisional until the untouched split weighs in. That is exactly what
happened -- weak provisional positive (mAP50-95 direction agrees, +0.0067),
undercut by one metric moving the other way (mAP50, -0.0123) inside a split too
small to arbitrate either.

### 4.3 Why this is a defensible result to publish, not a shortfall

`todo.md`'s literature check (2026-09-08) already established the calibration
that makes this a citable outcome rather than an embarrassment:

- Probst, Boulesteix & Bischl's large-scale tunability study found that for
  many algorithms "one should not expect considerable gains from
  hyperparameter tuning on average."
- The one directly comparable recent YOLO-HPO paper (Gill & Rajendran 2026,
  *Sci. Rep.* 16:16117) reports 13.5-21% mAP gains, but on datasets 5-7x this
  project's size, with **zero variance reporting anywhere in the paper** --
  every number is a single run, no repeated seeds, no significance testing.
  Its own SGD arm (the fair comparison to this project's optimizer family)
  moves +0.6% to +2.4% mAP with negative recall on both datasets, reported
  without comment -- almost certainly noise by this project's own
  noise-floor standard, just not measured as such.
- The few-shot detection literature states plainly that with "few hundred
  training images, hyperparameter gains tend to be within the noise variance
  of the problem."

This project measured its own noise floor (0.032 test-split sd, 0.0088
fold-mean sd) before making any tuning claim, ran two independent screening
designs, three independent adaptive searches, one independent local design, a
seed-independent replication, and a held-out verification -- and reports a
result exactly consistent with what the calibration literature predicts for a
977-image dataset. **That is the more rigorous treatment, not a weaker one.**
Most published YOLO-HPO work cannot even ask whether its reported gain would
survive this project's own tests, because it never measured the quantities
needed to ask.

---

## 5. What else could still be done, ranked by expected value

1. **Nothing, in the search family. Write up §4's joint statement as the
   result.** Four independent methods (GA, TPE, Ray/ASHA, local grid) and two
   screening designs (PB, DSD) all agree there is no more exploitable
   structure in this hyperparameter space at this dataset size. The marginal
   value of a fifth search method (BOHB, irace, another RSM iteration) is
   effectively zero -- not because the infrastructure is missing, but because
   every method that varies *how points are chosen* has now been tried and
   none finds anything a plain grid didn't already find in the neighbourhood
   that matters.
2. **Repeated k-fold with multiple partition seeds** (`todo.md`'s literature
   check, recommendation #4; still open). Re-running `kfold_split.py` with a
   different `--seed` and averaging `J` over both partitions would shrink the
   *partition-specific* component of the 0.0088 fold-mean noise floor, which
   is the one noise source nothing so far has attacked directly (search
   budget attacks sampling noise; this attacks partition noise). Cheap
   relative to another search: N extra partitions cost N x one evaluation,
   not N x a full search. Worth doing only if a tighter confidence interval
   on delta_search is specifically needed for the paper; it will not change
   the qualitative verdict.
3. **Racing / sequential statistical testing (irace, SQRS)** -- relevant only
   if more search budget were going to be spent regardless. Given item 1,
   there is no more search planned to make cheaper.
4. **Response Surface Methodology** -- superseded by §2c's local grid, which
   tested the same hypothesis (does the neighbourhood around trial 89 hide a
   better point) more cheaply and found nothing.
5. **BOHB / other multi-fidelity search** -- not warranted. The effect being
   searched for is already below what any sampler recovers at this budget
   (`tuning.md` §5); a smarter fidelity schedule does not change the size of
   the effect, only the cost of finding it.
6. **Population-Based Training** -- explicitly evaluated and rejected in
   `todo.md`'s literature check: documented risk of premature convergence via
   greedy schedule mutation, the same failure mode already observed in this
   project's GA and Ray/ASHA runs, for a method with less statistical control
   than the alternatives above.
7. **More or better-labeled training data.** The one lever plausibly larger
   than anything above. `result/model_selection.md` §1 already observed that
   "capacity does not buy accuracy here... consistent with the 977-image
   training set being the binding constraint, not model capacity" -- the same
   logic applies to hyperparameters. This is outside a tuning campaign's
   scope, but it is the honest answer to "what would actually move the
   number" if that is the real goal rather than exhausting the search
   question.
8. **Stage 4, Orin Nano re-benchmark** -- not an accuracy lever, but the one
   concretely unfinished item in the whole pipeline. Orin NX and Pi 5 are
   fully re-benchmarked under a fixed protocol (`bench/result/result.md`);
   the Orin Nano sweep is withdrawn (unrecorded clocks, backwards
   Nano-vs-NX speed ordering) and needs a re-run: `sudo nvpmodel -m 0 &&
   sudo jetson_clocks`, then `cd bench && python bench.py --require-power-mode
   MAXN`.

---

## 6. Recommendation

**Close the hyperparameter-search question.** Report §4's joint statement as
the tuning result: a statistically significant, replicated gain on the
cross-validation surface (+0.0341 mAP50-95, p=0.038, 5/5 folds), which does
not reach a resolvable magnitude on the untouched 229-image test split
(+0.0067 mAP50-95, -0.0123 mAP50, both inside the 0.032 noise floor). Frame it,
per `stage2b.md`, as what careful multi-method tuning on a 977-image dataset
honestly produces -- consistent with the tunability and few-shot-detection
literature, and more rigorously characterized than the comparable published
YOLO-HPO work that reports larger gains with no variance control.

**If a bigger number is genuinely required**, it will not come from a fifth
search method. It will come from more training data, a different accuracy
ceiling via a larger model (already characterized and rejected on
latency/GFLOPs grounds in `result/model_selection.md`, revisit only if the
Stage 4 latency budget changes), or accepting the deployment-latency story
(Orin NX clears real-time by 3-13x) as the stronger part of this project's
overall result.

**The one open action item outside the tuning question**: re-run the Orin
Nano deployment benchmark under the fixed protocol (§5 item 8) so all three
target boards can sit in one trustworthy table.

**If the goal is a real accuracy gain rather than closing out the search
question**, see `tune/beyond_tuning.md` -- a literature review of what
actually moves accuracy on datasets this size, checked against this dataset's
own measured bounding-box sizes and per-class error pattern (not generic
advice). It rules two popular-sounding techniques out with evidence (SAHI, a
P2 head -- this dataset's objects are not small by the definition those
methods target) and ranks what remains: native/higher-resolution training and
aerial-domain pretraining are untried, unsearched levers that no hyperparameter
method in this document was ever in a position to find.
