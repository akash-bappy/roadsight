# Hyperparameter search, and why it is not beating random sampling

**Finding: neither search converged.** On both completed and in-progress runs the
Ultralytics genetic tuner performs no better than a random reordering of its own
trials, and worse than plain random sampling of the same budget. No searched gene
shows an effect distinguishable from chance **within the tuner's search cloud**,
and the best-minus-mean gain sits at or below this project's own evaluation noise
floor. That qualifier was added 2026-09-05: complete factorial screens over the
FULL ranges do resolve six factors, which is a different measurement and not a
contradiction -- see [§2.3](#23-no-gene-has-a-detectable-effect).

> **This is not a claim that the tuned checkpoint is bad.** Trial 27 of the
> yolo26n search does transfer positively to test
> ([§2.4](#24-does-the-winner-survive-verification)). The claim is narrower and
> harder: that outcome is what best-of-N random sampling delivers, the genetic
> machinery contributed nothing to it, and the remaining budget will not improve
> it. Nothing here requires re-running anything that has already been run.

Source of record, snapshot taken 2026-08-25:

- `run/tune/RoadSight-tune-yolo26n-100/fine-tune-20260822-165605-100/tune_results.ndjson`
  (100 trials, complete)
- `run/tune/RoadSight-tune-yolo11s/main/tune_results.ndjson` (49 trials at the
  time of analysis; the search was live and is still running)
- `result/kfold_tuning_paired.json`, `result/tuning_gain.md`
- per-trial `results.csv` under each `train-N/`

All figures below are re-derivable from those files with the snippets in
[§7](#7-reproducing).

---

## 1. What was searched

| | yolo26n | yolo11s |
|---|---|---|
| Budget | 100 trials, complete | 300 requested, 49 analysed, live |
| Genes | 22 | 25 |
| Epochs per trial | 100, `patience: 20` | 100, `patience: 100` |
| Epochs actually run | median 91.5, 31/100 reached 100 | 100 for every trial |
| Optimizer | MuSGD (YOLO26 recipe) | AdamW |

Both use `seed: 0` and `deterministic: true`, so re-running a configuration
reproduces its fitness exactly. Trial-to-trial variance is therefore a real
hyperparameter effect, not run-to-run noise. That matters for what follows: the
problem is not that the measurements are unrepeatable, it is that the effect
being searched for is small relative to how much the *choice of evaluation split*
moves the number.

The search space, the fixed arguments and the reasoning behind each are in
`tune/tune.yaml`, whose own "READ BEFORE TRUSTING A RESULT" note already
suspected the conclusion this document reaches. The mechanism is BLX-alpha
crossover over the top 9 parents with log-normal multiplicative mutation at
probability 0.5 and sigma decaying 0.2 to 0.1 across 300 iterations.

---

## 2. Is the search working?

### 2.1 The genetic operators contribute nothing

If the search carries no information, the *order* in which the observed fitness
values appeared is exchangeable: the real best-so-far curve should look like a
random reordering of the same multiset. Comparing the area under the real
best-so-far curve against 20,000 shuffles of its own values:

| Run | Trials | p | Best found at trial | Mean, 1st half to 2nd half |
|---|---|---|---|---|
| yolo26n | 100 | 0.503 | 27 | +0.0047 |
| yolo11s | 49 | 0.988 | 47 | -0.0010 |

p near 0 would mean the tuner found good configurations earlier than chance
would. p = 0.50 is the null hypothesis, exactly. The yolo11s second half is
*worse* on average than its first, which a converging search cannot do.

yolo11s at p = 0.99 is the same null read from the other tail, and it needs
saying plainly because trial 47 set a new best (0.45477) and looks like progress.
Arriving at the best of 49 values on the 47th draw places the best-so-far curve
*below* almost every reordering of those same values: the search improved later
than chance would have had it improve. A converging search cannot do that either.
An occasional late maximum is exactly what best-of-N sampling produces, and
[§2.2](#22-it-is-behind-plain-random-sampling) confirms this one is still short
of the best-of-N expectation. The margin is +0.0104 over the previous best,
0.95x the trial-to-trial sd of 0.0109, and below both the `FOLD_STD` of 0.0196
and the `NOISE_FLOOR` of 0.032 in `tuning_gain.py`.

The population is not concentrating either. Comparing each gene's spread in the
second half of the run against the first, the median ratio is **1.04** for
yolo26n (9 of 22 genes narrowed) and **0.93** for yolo11s (14 of 25). After 100
trials the yolo26n population is as dispersed as it started. The yolo11s tail
tells the same story from the extremes: the last ten trials hold ranks 1 and 2
of all 49 *and* rank 49, the worst trial of the entire run.

### 2.2 It is behind plain random sampling

Best-of-N random sampling is the baseline any search must beat [6]. For N draws
from a distribution with standard deviation sigma, the expected maximum sits a
predictable distance above the mean. Simulated over 20,000 replicates:

| N | Expected max, random | Observed, genetic tuner |
|---|---|---|
| 49 | 2.24 sd | **2.02 sd** (yolo11s) |
| 100 | 2.51 sd | **2.17 sd** (yolo26n) |
| 300 | 2.88 sd | not reached |

Both searches land below where drawing the same number of configurations at
random would have landed. Neither shortfall is individually significant — the
5th-to-95th percentile range of the random baseline at N = 49 is 1.56 to 3.06 sd,
which contains the observed 2.02 — so the claim this table supports is that the
tuner is *indistinguishable from* random sampling, not that it is reliably worse
than it. That is still a failure for a method whose entire purpose is to beat
that baseline. It is a coherent one rather than a paradox: a
genetic algorithm concentrates its draws near the current best, so when the
fitness surface carries no exploitable structure, that concentration is pure lost
exploration.

### 2.3 No gene has a detectable effect

> **Update 2026-09-06 -- scope correction, not a retraction.** Two complete
> 64-run Plackett-Burman screens on yolo26n+MuSGD resolve factors this section
> could not. The second (`lr0` restricted to [1e-3, 1e-2], after the first showed
> 45% of its rows never trained) is the one to cite: **six** active factors --
> `bgr` -0.093, `momentum` -0.057, `flipud` -0.053, `translate` -0.049,
> `degrees` -0.048, `mosaic` +0.046. See `pb_screening.md` §7 and §9.
>
> Note `lr0` is NOT among them, having fallen below resolution once its range no
> longer spanned a training cliff -- while a direct sweep measures a 0.09 gap for
> it across that same range at the design centre. §9.4 explains why both are
> true: a PB main effect averages over corners and is aliased with two-factor
> interactions. It is a caution against reading any single number here as "the
> effect of" a hyperparameter.
>
> That does not contradict this section, and the two must not be quoted as if it
> did. This section measures **rank correlation across the genetic tuner's own
> trials** -- points drawn by mutation around a good seed, all clustered in one
> small region. A factor with a real effect can be flat there and still move J
> across its full range. The PB screen measures exactly the latter: a difference
> of means between a factor's extremes, over an orthogonal design that visits
> corners no local search reaches.
>
> The correct joint statement is: **no gene's effect is resolvable from within
> the genetic tuner's search cloud at 100-300 trials, and five are resolvable
> from a 64-run factorial design over the full ranges.** The first is a fact
> about the search; the second is a fact about the hyperparameters. Do not cite
> this section as evidence that the hyperparameters do not matter -- that is the
> reading the screen refutes.
>
> One caveat travels with the screen's list: curvature is significant in BOTH
> screens, and fixing the collapse made it wider, not narrower (+0.1416, t=121 ->
> +0.1931, t=342). Collapse was `lr0`; curvature is not, and no range change
> fixes it -- it is intrinsic to putting 24 factors at their extremes at once.
> The six factors are real; the linear response surface they were estimated
> under is not.

Spearman rank correlation of each gene against fitness, against the band a purely
random gene would fall inside 95% of the time:

| Run | Live genes | Outside the 95% chance band | Expected by chance |
|---|---|---|---|
| yolo26n | 22 | 1 (`scale`, rho +0.198) | 1.1 |
| yolo11s | 25 | 1 (`hsv_v`, rho -0.294) | 1.2 |

That is precisely the false-positive rate. Strongest remaining candidates, all
inside the band: `hsv_s` +0.171, `degrees` +0.145, `hsv_v` -0.134, `box` -0.134
(yolo26n); `fliplr` -0.216, `scale` +0.214, `warmup_momentum` -0.205, `cls`
+0.175 (yolo11s). `scale` appearing positive in both is the only hint of
consistency in the whole dataset, and it is not significant in either.

The identity of the yolo11s outlier is itself informative. At 45 trials it was
`warmup_momentum` at rho -0.325; four trials later that has decayed to -0.205,
inside the band, and `hsv_v` has taken its place. A gene with a real effect does
not change places with another over four additional observations. A false
positive does exactly this.

25 genes at 100 to 300 trials cannot resolve effects of this size. This is the
sample-efficiency argument in Bergstra & Bengio [6] arriving from the other
direction: not that random search is surprisingly good, but that the dimension is
too high for the budget either way.

### 2.4 Does the winner survive verification?

Yes, weakly. `result/tuning_gain.md` isolates the searched parameters from the
`cos_lr` schedule change that also differs between the arms, and the `Delta
search` column is positive in all eight split-by-head cells, +0.0142 to +0.0304
on mAP50-95.

The tighter paired test is the one to read. `result/kfold_tuning_paired.json`
runs tuned against untuned hyperparameters on identical folds:

| Metric | Paired deltas across 5 folds | Mean | t(4) | Folds won |
|---|---|---|---|---|
| mAP50-95 | +0.0262, -0.0021, +0.0181, **+0.1040**, -0.0016 | +0.0289 | 1.48 | 3/5 |
| mAP50 | +0.0174, +0.0017, +0.0298, +0.0949, +0.0169 | +0.0321 | 1.97 | 5/5 |

Neither reaches significance, and the mAP50-95 mean is carried by one fold
contributing +0.104 against a sd of 0.044. mAP50 winning 5/5 is the more
persuasive half of the evidence.

For scale: best minus mean within the search is +0.024 (yolo26n), against this
project's own `FOLD_STD` of 0.0196 and `NOISE_FLOOR` of 0.032
(`tuning_gain.py`). The entire quantity being optimised is smaller than the
spread introduced by which images land in which split.

---

## 3. Where the budget goes

Long stretches of both searches buy nothing. yolo26n found its best at trial 27
and spent 73 more trials without improving on it. yolo11s improved at trials 1,
9, 20 and then not again until 47 — a 26-trial gap, roughly 7.5 hours of GPU
time, for +0.0104, which
[§2.1](#21-the-genetic-operators-contribute-nothing) places below the fold
standard deviation. Measured on the run itself, 49 trials took 51,226 s, or 17.4
minutes each, so the 300-trial budget in `tune/tune.yaml` is about **87 hours**.

Trial 47 is the reason to state the arithmetic rather than assert saturation: a
search with no exploitable structure will keep producing occasional new maxima
for as long as it is left running, each one costing more than the last and none
of them evidence that the next stretch will pay. The question a late best raises
is not whether to continue but whether 7.5 hours per sub-noise increment is the
best use of the remaining ~73 hours, and [§4](#4-the-objective-and-what-the-literature-prefers)
argues it is not.

Early stopping is not recovering that time. yolo26n ran `patience: 20` and still
averaged 91.5 of 100 epochs, because most trials keep improving until near the
end. yolo11s runs `patience: 100`, so early stopping never fires and every trial
costs the full 100 epochs by construction.

### Could a pruner recover it?

This is the load-bearing question for [§5](#5-would-optuna-or-ray-tune-help),
because low-fidelity pruning is where those frameworks normally win. Measured on
the 46 yolo11s trials that ran full length, the score at epoch E against the
trial's final fitness:

| Epoch | rho vs final | Good trials surviving a median cut at E |
|---|---|---|
| 10 | 0.196 | 57% |
| 20 | 0.161 | 57% |
| 30 | 0.344 | 65% |
| 50 | 0.507 | 70% |
| 70 | 0.668 | 78% |
| 80 | 0.763 | 74% |

The ranking does not stabilise until roughly epoch 50 to 70, which is exactly
where pruning stops saving anything. Cutting the worse half at epoch 20 buys
1.67x more trials per hour and kills 43% of the eventually-good ones; at epoch 50
it buys 1.33x and kills 30%. On this workload successive halving [8] and
Hyperband [9] are close to a wash.

The cause is visible in the numbers above: the spread between configurations
(sd 0.010) is small next to the epoch-to-epoch fluctuation within a single run,
so an early checkpoint is mostly reporting where a trial happens to be in its own
oscillation.

---

## 4. The objective, and what the literature prefers

Ultralytics defines fitness for detection as box mAP50-95 alone, and the Tuner
reads it back as the value stored in `best.pt`, that is, **the maximum over 100
noisy epochs**, scored on a 210-image validation split. `tune/tune.py` already
says of this that it "is not the number to report".

Two things are wrong with it, and they compound. The maximum of a noisy sequence
is upward-biased by construction, so every trial's fitness includes a favourable
error term. And the split is fixed and small, so the search optimises against
that split's idiosyncrasies as much as against the hyperparameters.

**An epoch-averaged objective is the obvious patch, and it is not what the
literature supports.** Averaging the last N epochs would remove the max bias, but
it does nothing about the split, which is the larger of the two problems here:
val to test is worth about 0.033 mAP50-95 on this dataset (`tuning_gain.py`),
more than the entire gain being searched for.

What the field does prescribe is resampling and averaging across data splits.
Bischl et al. [1] describe the standard treatment directly: hyperparameter
configurations are evaluated through a resampling procedure such as
cross-validation, so the noisy objective is evaluated several times and averaged,
and for small datasets they recommend repeating CV over multiple random
partitions specifically to average out that variability. Cawley & Talbot [2]
establish why it matters: a model-selection criterion with non-negligible
variance is over-fitted by the selection process itself, which both degrades the
selected model and biases the score subsequently reported for it, with nested
resampling as the remedy. Bouthillier et al. [3] show the same effect from the
benchmarking side, that variance from data sampling and initialisation is large
enough to drive conclusions unless multiple trials are used.

For this project that points at infrastructure that already exists:
`kfold_split.py` and the five site-grouped folds under `data/folds/`. A
fold-averaged objective would attack the dominant noise term directly.

**The cost is real and should be stated rather than waved past.** A k-fold
objective multiplies per-trial cost by the number of folds, so at a fixed wall
clock a 5-fold objective buys roughly one fifth the trials. Given §2.3, fewer
trials over a much smaller space against a much quieter objective is likely the
better trade, but that is a budget decision, not a conclusion this analysis can
make on its own. Two folds rather than five is the obvious compromise.

---

## 5. Would Optuna or Ray Tune help?

Both are already installed (optuna 4.6.0, ray 2.53.0), so this is not a
dependency question.

**Ranked by what would actually move the result:**

1. **The objective's noise** ([§4](#4-the-objective-and-what-the-literature-prefers)).
   Largest single factor, and framework-independent in principle. In practice it
   is the one thing the Ultralytics `Tuner` cannot express: fitness is read from
   the checkpoint, so a fold-averaged or otherwise custom objective requires
   either monkeypatching it or writing the trial loop yourself.
2. **The size of the space** ([§2.3](#23-no-gene-has-a-detectable-effect)). 25
   genes with no resolvable effects. A screening phase, or simply committing to
   the six or eight parameters with a mechanistic reason to matter, does more for
   the search than any sampler.
3. **The sampler.** Last, and the smallest. TPE or CMA-ES would beat BLX-alpha
   with log-normal mutation, but no sampler recovers structure that §2.3 shows is
   not resolvable at this budget.

**If a framework is swapped, use Optuna [4], not Ray Tune [7].** Ray Tune's
central advantage is scheduling trials across many workers, and this project has
one RTX 2080 Ti, so that advantage does not apply. Optuna's advantages are the
ones that match the problems found here: the objective is an ordinary function
you write, which is the only clean way to express a fold-averaged objective;
studies persist to a database so a search is resumable and analysable after the
fact; and parameter-importance analysis is built in, which turns §2.3 from a
one-off script into a standing check.

**What switching will not do** is rescue the current setup. Given the measured
absence of gene-level signal and the gain sitting below the fold standard
deviation, a change of optimiser alone should be expected to produce another
result indistinguishable from best-of-N random. Frame any move to Optuna as
buying the ability to fix the objective and shrink the space, not as buying a
better search algorithm.

---

## 6. What this means for the paper

The tuning claim rests on the `Delta search` column of `result/tuning_gain.md`.
Nothing in this analysis contradicts that column, and §2.4 supports it weakly:
positive in all eight cells, 5/5 folds on mAP50, 3/5 and t(4) = 1.48 on
mAP50-95.

What §2 does bound is how the claim can be *phrased*. Specifically, it does not
support describing the search as having converged, having identified important
hyperparameters, or having required its full trial budget. A defensible framing
is that a fixed-budget search over the Ultralytics detection space produced a
configuration that improves on the published recipe by an amount comparable to
the fold-to-fold standard deviation, verified by a paired k-fold comparison.

`sec/5_results.tex` has not been reviewed against this and is not modified here.

---

## 7. Reproducing

Every number above comes from files already on disk. Nothing retrains.

The yolo26n figures are final; that run is complete. **Every yolo11s figure is a
snapshot at trial 49** and will move as the search continues — the numbers here
replace an earlier trial-45 snapshot, and §2.1's p, §2.2's sd and §2.3's outlier
identity all changed between the two. Re-run the snippets below rather than
quoting the tables if the trial count on disk has advanced. The conclusions did
not change between the snapshots; the digits did.

```python
# Search trajectory, permutation test, per-gene correlation (§2.1-2.3)
#   inputs: */tune_results.ndjson
# For each run: read fitness per trial; compare the area under the best-so-far
# curve against 20,000 shuffles of the same values; Spearman each gene against
# fitness and compare |rho| to 1.96/sqrt(n-1).

# Random-best-of-N baseline (§2.2)
#   max of N standard normals, 20,000 replicates, for N in (49, 100, 300).

# Pruning predictability (§3)
#   inputs: train-N/results.csv, the 46 yolo11s trials with 100 rows.
#   For E in (10..80): Spearman max(curve[:E]) against max(curve), and the
#   fraction of above-median trials still in the top half when ranked at E.
#   Anchor check: for all 46 trials max(curve) equals the fitness recorded in
#   tune_results.ndjson, which confirms the trial-directory to iteration mapping.

# Paired k-fold verdict (§2.4)
#   input: result/kfold_tuning_paired.json, per_fold[].{mAP50,mAP50-95}.delta
#   one-sample t on the five paired deltas.
```

---

## 8. References

Verified against Crossref, 2026-08-25.

[1] Bischl, B., Binder, M., Lang, M., Pielok, T., Richter, J., Coors, S.,
Thomas, J., Ullmann, T., Becker, M., Boulesteix, A.-L., Deng, D., & Lindauer, M.
(2023). Hyperparameter optimization: Foundations, algorithms, best practices, and
open challenges. *WIREs Data Mining and Knowledge Discovery*, 13(2), e1484.
doi:10.1002/widm.1484
<https://doi.org/10.1002/widm.1484>
*The source for §4's claim about resampled objectives, including the
small-data recommendation to repeat CV over multiple partitions.*

[4] Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A
Next-generation Hyperparameter Optimization Framework. *Proceedings of the 25th
ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*,
2623-2631. doi:10.1145/3292500.3330701
<https://doi.org/10.1145/3292500.3330701>

Verified against DataCite, 2026-08-25. Preprints, no journal DOI.

[7] Liaw, R., Liang, E., Nishihara, R., Moritz, P., Gonzalez, J. E., & Stoica, I.
(2018). Tune: A Research Platform for Distributed Model Selection and Training.
arXiv:1807.05118. doi:10.48550/arXiv.1807.05118
<https://arxiv.org/abs/1807.05118>

[8] Li, L., Jamieson, K., Rostamizadeh, A., Gonina, E., Ben-tzur, J., Hardt, M.,
Recht, B., & Talwalkar, A. (2018). A System for Massively Parallel Hyperparameter
Tuning. arXiv:1810.05934. doi:10.48550/arXiv.1810.05934
<https://arxiv.org/abs/1810.05934>
*Introduces ASHA. Published at MLSys 2020, which mints no DOI.*

[9] Li, L., Jamieson, K., DeSalvo, G., Rostamizadeh, A., & Talwalkar, A. (2016).
Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization.
arXiv:1603.06560. doi:10.48550/arXiv.1603.06560
<https://arxiv.org/abs/1603.06560>

No DOI minted by the publisher; cited by publisher URL, matching how
`tune/tune.yaml` handles Bergstra & Bengio.

[2] Cawley, G. C., & Talbot, N. L. C. (2010). On Over-fitting in Model Selection
and Subsequent Selection Bias in Performance Evaluation. *Journal of Machine
Learning Research*, 11, 2079-2107.
<https://www.jmlr.org/papers/v11/cawley10a.html>
*The source for §4's claim that a high-variance selection criterion is
over-fitted by the selection process and biases the score reported afterwards.*

[3] Bouthillier, X., Delaunay, P., Bronzi, M., Trofimov, A., Nichyporuk, B.,
Szeto, J., Mohammadi Sepahvand, N., Raff, E., Madan, K., Voleti, V., Ebrahimi
Kahou, S., Michalski, V., Arbel, T., Pal, C., Varoquaux, G., & Vincent, P.
(2021). Accounting for Variance in Machine Learning Benchmarks. *Proceedings of
Machine Learning and Systems*, 3.
<https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html>

[6] Bergstra, J., & Bengio, Y. (2012). Random Search for Hyper-Parameter
Optimization. *Journal of Machine Learning Research*, 13, 281-305.
<https://jmlr.org/papers/v13/bergstra12a.html>
*Already cited in `tune/tune.yaml` as reference [6]; the numbering here is kept
consistent with it.*

The BLX-alpha and log-normal mutation references for the tuner's own mechanism
are in `tune/tune.yaml`, entries [1] and [2] of that file, and are not repeated
here.

---

## 9. The 2026-09-07 screened round: the search DOES beat random here

This document's title and §2.2 say the search does not beat random sampling.
That was measured on the **genetic tuner over 25 unscreened genes**. A TPE search
over the 7 factors the Plackett-Burman screen kept (`pb_screening.md` §9) gives
the opposite answer, and the comparison is worth stating precisely rather than
letting the two coexist as a contradiction.

Study `RoadSight-optuna-yolo26n-musgd-screened`, 101 trials (63 complete, 38
pruned), 355 fold-trains against 505 unpruned, 14 h on two RTX 6000 Ada.

### 9.1 Best-so-far trajectory

    trial   0   J=0.38394
    trial   6   J=0.40157
    trial  12   J=0.40706
    trial  29   J=0.40879   <- best of the random startup (trials 0-31)
    trial  37   J=0.41698   <- first TPE gain, +0.0082
    trial  77   J=0.41787   <- +0.0009 over 40 trials, i.e. below pure error
    trial  89   J=0.42349   <- +0.0056, real, nine trials from the budget ceiling

The flat stretch from 37 to 77 looked like convergence and was read that way at
the time; trial 89 refuted it. Recorded because it is the exact shape of evidence
that tempts a premature "the search has converged" claim -- 40 trials of noise
followed by a real gain.

### 9.2 Against random, at a matched budget

`sampler.n_startup_trials: 32` means trials 0-31 are random sampling, so this
study contains its own random baseline. Comparing best-of-N at equal N, drawing
the TPE arm down to the random arm's size (20 completions, 20,000 resamples):

    random     best-of-20                       0.40879
    TPE        mean best-of-20                  0.41970
    P(TPE best-of-20 > random best-of-20)        1.000

A +0.011 advantage against a pure-error sd of 0.00110. **On a screened 7-factor
space, TPE beats random sampling of the same budget.** §2.2's finding stands for
what it measured; it does not generalise to a screened space, and the difference
between 25 unscreened genes and 7 screened ones is the most likely reason.

Caveat kept in view: TPE's completions are not independent of the random ones --
they were proposed using them -- so resampling the TPE pool as if exchangeable
slightly flatters it. The margin is ten times pure error, so the direction is not
in doubt, but the exact probability should not be quoted as a p-value.

### 9.3 Two screen predictions, tested

`tune.yaml`'s `optuna.include` block recorded two falsifiable expectations before
this search ran. Both were met:

  * **`bgr` -> ~0.** The screen made it the strongest factor and negative
    (-0.09279, the only one significant at SME), and the recorded decision was to
    SEARCH it rather than fix it at 0, on the grounds that a PB main effect is
    aliased with two-factor interactions. TPE drove it to **0.00088**. The screen
    was right and the caution cost one search dimension, which is the correct
    trade to have made.
  * **`lr0` kept against its own screen verdict.** Screen 2 put it below
    resolution (-0.031 vs ME 0.036); it was retained because `lr0_cliff.py`
    measured a 0.09 gap across [1e-3, 1e-2] at the design centre. The best trial
    uses **lr0 = 0.009995**. Dropping it would have discarded the parameter the
    winner leans on hardest.

### 9.4 Best configuration, and one thing to check before trusting it

    trial 89   J = 0.42349   (fold sd 0.03045)
      lr0        0.009995
      bgr        0.000877
      momentum   0.895005
      flipud     0.105160
      translate  0.150779
      degrees    19.8849
      mosaic     0.222886

**`lr0` sits at 0.999 of its upper bound.** todo.md §2b's own guardrail says to
"treat a factor sitting on a range boundary as a flat direction, not a result",
and that applies here. Two readings are possible and this study cannot separate
them: the optimum may lie above 0.01, or the objective may simply be flat across
the top of the range. Evidence for the second: `lr0_cliff.py` measured only
+0.014 from 3.16e-3 to 1e-2, and the top five trials use 0.0050-0.0100 rather
than piling up at the ceiling. Evidence for the first: nothing above 0.01 has
been measured at all, and Ultralytics' own auto-MuSGD choice is exactly 0.01.

This is cheap to settle -- a few `lr0_cliff.py` points above 1e-2 -- and should
be settled before the upper bound is treated as adequate.

---

## 10. The 2026-09-09 local grid: a fourth method, same answer

`todo.md`'s Literature-check section (2026-09-08) ranked a fourth global
black-box search as the lowest-value use of further budget and recommended
instead "local RSM around trial 89's neighbourhood... on the ~3 factors that
replicate across searches." This section is that recommendation, run as a
fixed exhaustive grid rather than a quadratic RSM design (same rationale:
three adaptive methods already covered the global space and found nothing past
noise; the open question is whether the *local* neighbourhood hides something
they under-sampled -- §2.1's population-dispersion finding and §9's own GA
note about premature convergence both say an adaptive method can miss that by
construction).

**Design.** 27 points, 3 factors x 3 levels: `bgr`, `momentum`, `translate` --
the three of the seven screened factors with the most convergent evidence
across GA/TPE/Ray in §9's cross-method table (`translate` is the only factor
agreeing in sign everywhere; `momentum` is fANOVA's #2 factor; `bgr` is the
screen's sole SME survivor and the one GA's early convergence never re-sampled
away from 0). The other four screened factors (`lr0`, `flipud`, `degrees`,
`mosaic`) held at trial 89's exact values, and the middle level of each grid
factor IS trial 89's value -- so the centre cell of the cube reproduces trial
89 exactly, by construction. Same 5-fold, mean-of-last-10-epochs objective as
the TPE search; same seed (0), same determinism. Full method and result table:
`tune/result/tune-gridsearch/README.md`.

**Result.** The centre cell scored **0.42349** -- bit-identical to trial 89's
recorded value, which is the sanity check this design was built to provide
(deterministic training reproduces a repeated configuration exactly, per §1),
and confirms the grid script's training pipeline matches `tune_optuna.py`'s.
It is also the best of all 27 cells. The runner-up (0.42304) differs by
-0.00045, an order of magnitude under the 0.0088 fold-mean noise floor, and
every cell's own fold-to-fold sd (0.02-0.04) exceeds the entire spread between
cells (0.405-0.423).

**Reading.** A fixed grid cannot suffer the concentration failure §2.1 and
§9's GA note document for adaptive search -- every corner of this cube is
measured once regardless of where a sampler would have looked. That it still
finds nothing past noise is independent confirmation, not a repeat of the same
measurement: GA, TPE and Ray/ASHA are all adaptive and share that one failure
mode; this does not. Combined with §9's cross-method agreement, the honest
statement is that trial 89 is not distinguishable from the optimum any of the
four methods tried here can locate at this project's noise floor, at least
along these three axes -- the grid does not speak to `lr0`, `flipud`,
`degrees`, `mosaic` or their interactions with the three it varies.
