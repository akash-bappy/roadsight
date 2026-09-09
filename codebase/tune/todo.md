# TODO: baseline -> model selection -> tuning -> benchmarking

**Objective.** Select, tune and verify a detector for the RoadSight edge
deployment (Jetson Orin class), with every decision traceable to a recorded rule
and a measurement taken on the hardware the claim is about.

Status (2026-09-09, addendum after FINAL): **Local grid search around trial 89,
27 points over `bgr`/`momentum`/`translate` (the three factors with the most
convergent evidence across GA/TPE/Ray, tuning.md §2a-post), the rest of the
seven screened factors held at trial 89's values.** This is the Literature
check's recommendation #3 below, executed as a fixed exhaustive grid rather
than a quadratic RSM design -- same evidence base, and immune to the
sampler-concentration failure mode GA/TPE/Ray all share, which a fourth
adaptive search would not have been. Centre cell (= trial 89 exactly)
reproduced **0.42349** bit-identical to the recorded value, confirming the
harness; it is also the BEST of all 27 cells, with the runner-up 0.00045
below it -- an order of magnitude under the 0.0088 fold-mean noise floor.
**A fourth independent method, and the first non-adaptive one, agrees with the
FINAL verdict below: nothing found past noise.** Full writeup:
`tuning.md` §10, `tune/result/tune-gridsearch/README.md`. Does not change the
FINAL result -- no test-split evaluation was run on any grid point, since none
cleared the bar (todo.md Stage 3) that would justify spending one.

Status (2026-09-08, FINAL): **Stage 3 replication and verify COMPLETE. NO
ACCURACY GAIN DEMONSTRATED.** Test mAP50-95 +0.0067, test mAP50 -0.0123, both
inside the 0.032 noise floor, after two PB screens, three independent stage-2b
searches, 5-finalist replication at an independent seed (no collapse, unlike
last round), and one held-out-test verification. This is the honest terminal
result -- see `stage2b.md`'s closing section for why it is a legitimate,
citable negative result given this project's own literature review, not a
pipeline failure. One test remains with real power to resolve an effect this
size: paired k-fold (below).

Status (2026-09-07): **stage 2b in progress; see `stage2b.md` for the running log.**
Run 1, Optuna TPE, 101 trials on the 7 screened factors: best J 0.42349 (trial 89),
mean 0.39202. TPE independently drove `bgr` to ~0 and `lr0` to its ceiling, which
is where the screen said they should go -- a real cross-method agreement. `lr0` on
the boundary is NOT a clipped optimum: `result/lr0-upper/` sweeps above 1e-2 at
that config and J falls away.
**GAIN DEMONSTRATED (2026-09-07), with a caveat on its size.** Three control arms
measured on the same folds: delta_search (TPE - recipe-default) = **+0.0385**,
t(4)=8.03, **5/5 folds**; delta_total (TPE - baseline recipe) = **+0.0212**,
t(4)=4.86, 5/5. Both above the 0.0088 floor; last round managed 3/5 and t=1.48.
BUT trial 89 was selected on these same folds, so the magnitude is an UPPER BOUND
inflated by winner's curse (best-minus-mean in the search is +0.031). The sign is
secure; the size needs an independent seed or test. Also: delta_recipe = -0.0174,
i.e. the MuSGD/batch-32 tuning recipe is WORSE than the baseline recipe. See
`stage2b.md`. Run 2, the Ultralytics genetic
tuner over the same 7 factors, COMPLETE 2026-09-08 (100/100 iter, 8.26 h). Same
permutation test tuning.md §2.1 used, reapplied here: p = 0.20 -- indistinguishable
from a random reordering of its own trials, EVEN on this reduced 7-factor space
with the dead lr0 region fixed. The same test on TPE's 101 trials gives p = 1.0
(order matters -- real directed search). Verdict: GA's earlier negative result
was not caused by dimensionality or the lr0 range; it reproduces.

Run 3, Ray Tune (ASHA + Optuna), COMPLETE 2026-09-08 (100/100 iter, 1h20m on 2
GPUs -- ~6x faster than the GA). ASHA's promotion is sound (mean epoch-10 score
rises monotonically with the rung a trial reached). The search itself is not:
the one fair apples-to-apples test across ASHA's variable training budgets
(epoch-10 score, all 100 trials) gives p = 0.73 and a best-of-100 BELOW the
random-sampling band -- no evidence of directed search on this proxy. On the
metric GA and Ray share exactly (single-run val mAP50-95), GA's exhaustive
full-budget search (0.41694) beat Ray's ASHA-pruned one (0.39802) despite 6x the
wall time -- a budget-allocation result, not evidence GA's search is sound (it
already isn't, per Run 2).

**Proceed with TPE (trial 89).** Full statistics for all three runs in
`stage2b.md`.

All three searches disagreed on the winning configuration, which prompted a
post-mortem on whether the screen's active set was sound -- see **§2a-post**
below. Short version: the screen's execution was correct, but its ME-level active
set had ~3.15 expected false positives among 6 declared active, only `bgr`
cleared SME, and the screen ranked `lr0` INACTIVE when a uniform random sample of
the same space shows it is the dominant factor (rho +0.740, low-vs-high half
difference +0.0563). `lr0` survived into stage 2b only because `tune.yaml`'s
DECISION 2 overrode the screen on sweep evidence.

Status (2026-09-06): **re-screen COMPLETE** (`pb-screening-yolo26n-musgd-lr0fix`,
68/68 rows, no failures). Collapse 45% -> 3%; the 32 `lr0=+1` control rows
reproduced BIT-IDENTICALLY, so the two screens form a paired experiment on one
range bound. New active set at ME:
`[bgr, momentum, flipud, translate, degrees, mosaic]`; at SME just `[bgr]`.
`lr0` fell BELOW RESOLUTION once its range stopped spanning the cliff -- but do
not drop it from stage 2b, see `pb_screening.md` §9.4 (its sweep effect at
sensible settings is 0.09, larger than this screen's ME; the screen's main effect
averages over corners and is aliased with interactions).
**Curvature did NOT improve -- it widened** (+0.1416 -> +0.1931, t=342). Collapse
was `lr0`; curvature is not, and no single range fixes it (§9.5).

**Stage 2b is configured and ready to launch.** The four §2b decisions are made
and recorded in `tune.yaml` beside the values they set:
  * `include: [lr0, bgr, momentum, flipud, translate, degrees, mosaic]` -- the
    ME active set, plus `lr0` kept deliberately against its own verdict (§9.4).
  * `bgr` SEARCHED, not fixed at 0, despite being the strongest factor: a PB
    main effect is aliased with two-factor interactions, so the sign is not
    clean enough to hard-code. This revises the first post-screen recommendation.
  * `optuna.study: RoadSight-optuna-yolo26n-musgd-screened` -- mandatory rename,
    the search space changed.
  * `trials: 100` (was 250). The 250 was budgeted for 24 genes; screening cut it
    to 7. Bergstra & Bengio's rule of 59 puts 100 trials in the top ~3% of the
    space, common Optuna practice is 30-50, and this project has ALREADY bought
    trials 100->250 once and gained nothing (115 trials, best 0.42586, did not
    beat the earlier 100-trial 0.43041). The study resumes from its journal, so
    extending later is one launch; un-spending is impossible.

Cost at the measured 5.44 min/fold on two RTX 6000 Ada: ~13 h pruned, ~23 h
unpruned.

**STAGE 2b COMPLETE 2026-09-07.** 101 trials (63 complete, 38 pruned), 14 h.
Best **trial 89, J = 0.42349**: lr0 0.009995, bgr 0.000877, momentum 0.895,
flipud 0.105, translate 0.151, degrees 19.88, mosaic 0.223. At a matched budget
TPE beat its own random-startup baseline (+0.011 against a 0.0011 pure-error sd,
P=1.000) -- the OPPOSITE of tuning.md §2.2's finding for the genetic tuner on 25
unscreened genes; see tuning.md §9. Both pre-registered predictions held: `bgr`
was driven to ~0, and `lr0` -- kept against its own screen verdict -- is what the
winner leans on hardest.
**OPEN before stage 3: `lr0` sits at 0.999 of its upper bound**, which §2b's own
guardrail says to treat as a flat direction, not a result. Nothing above 1e-2 has
been measured. A few `lr0_cliff.py` points above the bound settle it cheaply.

**LAUNCHED 2026-09-06 14:45.** `codebase/tune/run_search_local.sh <worker> <gpu>`,
one per GPU. That script is the local stand-in for `roihu/tune_optuna.sbatch`'s
respawn loop: `optuna.worker.trials_per_process: 25` makes each process exit
after 25 trials to bound Ultralytics' module-level state growth, and without a
loop to restart it the search would stop at 25 and look finished. It honours
tune_optuna.py's exit contract -- 0 = recycled, 3 = EXIT_DONE (budget met),
anything else = a real failure, stop. Logs in `run/tune-optuna/logs/`.

Status (2026-09-05, later): **`lr0` floor raised and the screen was RE-RUN.**
A centre-point sweep (`lr0_cliff.py`, result/lr0-cliff) measured J against lr0 on
a half-decade grid: 1e-5 -> 0.001, 1e-4 -> 0.112, 1e-3 -> 0.303, 1e-2 -> 0.394,
monotonic throughout. `space.lr0` is now **[1e-3, 1e-2]**, chosen for what it
excludes rather than by bracketing an optimum, and matching the YOLO26 recipe's
yolo26n fine-tune value (0.0054) and Ultralytics' auto-MuSGD choice (0.01).
Re-screen running under `pb.name: pb-screening-yolo26n-musgd-lr0fix`; the rename
is mandatory because a range edit changes `levels` while leaving `coded`
identical (see `pb_screening.md` §8.4 -- `load_design` now refuses this outright
instead of silently training the old bounds). Details in §8.

Status (2026-09-05): **stage 2a screening is COMPLETE.** All 68 rows x 5 folds x
100 epochs, 923 min per worker on two RTX 6000 Ada cards, no failed rows; see
`pb_screening.md` §7. Active set at Lenth ME: `[lr0, momentum, bgr, mosaic,
flipud]`; at the stricter SME: `[lr0, momentum, bgr]`. **The ME-vs-SME choice is
an open recorded decision** -- §2b's "new study name" item is the next step.

Two caveats that must travel with that active set: curvature is significant
(centre 0.2326 vs factorial 0.0910, t = 121), so it is not a linear response
surface; and 45% of the factorial rows did not train, driven almost entirely by
`lr0`'s low level (84% collapse at 1e-5 vs 6% at 1e-2). Everything else below is
still unrun.

Status (2026-09-04): **restarted from zero.** All results under
`codebase/result/` and `codebase/tune/result/`, and all 15 GB of `codebase/run/`,
were deleted deliberately. Nothing below had been run at that point.

> **Recovering the previous round.** Tracked files: `git show
> pre-redo-snapshot-2026-09-04:<path>`. Full working state including uncommitted
> files: tag `pre-redo-full-state`. `codebase/run/` was gitignored and is **gone
> for good** -- every checkpoint, every `eval.json`, and the yolo26n k-fold runs.

## Why this is a restart and not a continuation

The previous round produced a defensible pipeline and an undefendable result
chain. Four things went wrong, and each is a guardrail below rather than a
paragraph to re-learn:

1. **The model under test was never justified.** `model_selection.md` selected
   yolo26n; `tune.yaml` tuned yolo11s, attributing the switch to a
   "validation-split deployment gate" that existed in two YAML comments and in no
   document, script or commit. ~27,567 BU were spent tuning a model whose
   selection could not be reconstructed.
2. **The edge target was never measured.** Latency came from an RTX 2080 Ti;
   the only Jetson figures were published Ultralytics benchmarks for the nano
   scale of a model that was not the one being tuned.
3. **The screening design was run incomplete and analysed anyway.** 4 of 64
   factorial rows never produced a score, so the balance PB depends on was gone.
   Its centre points were bit-identical (fixed seed + deterministic training), so
   the design's only pure-error estimate was exactly zero and the curvature test
   was undefined.
4. **The conclusion was inside the noise the whole time.** Every reported delta
   was smaller than the 0.032 single-split standard deviation. One 229-image
   split cannot resolve a 0.018 effect, and no amount of search budget changes
   that -- it is a property of the evaluation, not of the optimiser.

## Shared protocol

Unchanged from the previous round where it was sound.

- Data: 977 train / 420 val / 229 test images, 3 classes. Five site-grouped folds
  under `data/folds` (`python kfold/kfold_split.py -k 5 --seed 42 --weight 0.5`).
- Candidate score, for every tuning decision:

      J(theta) = (1/5) sum_{k=1..5} (1/10) sum_{e=92..101}
                 mAP50-95(theta; fold k, epoch e)

  The fold mean reduces site-to-site variance; the last-ten-epoch mean avoids
  selecting a lucky maximum off a noisy curve.
- **Three evaluation surfaces, three jobs. Do not mix them.**

  | surface | what it is | used for |
  |---|---|---|
  | `J` | 5-fold CV over folds cut from *train* | every tuning decision |
  | `val` (420 img) | **a selection statistic** -- `best.pt` is the argmax of val fitness | checkpoint selection, diagnostics |
  | `test` (229 img) | held out | the reported number, opened once per stage |

- Report **all four cells** (val/test x mAP50/mAP50-95) whenever comparing two
  configurations, and predeclare mAP50-95 on test as primary. Reading a tuned
  number from one cell against an untuned number from another is the specific
  error that produced last round's contradictions.
- Noise floor: **0.032** split-to-split sd; `FOLD_STD/sqrt(5)` = **0.0088** on J.
  Any delta below these is "not demonstrated", never "worse" or "better".
- Never quote a PB contrast or an Optuna study value as model accuracy.

## Stage 0 -- baseline sweep

**Question:** How accurate is each candidate architecture on this dataset, at a
fixed recipe, before any tuning?

    python train/train.py            # all four families
    python train/train.py yolo11     # one family
    python train/train.py --eval     # re-score existing checkpoints, no training

17 configurations: yolo26 n/s/m/l/x, yolo11 n/s/m/l/x, yolov8 n/s/m/l/x,
rtdetr l/x. 100 epochs, batch 16, pretrained, `eval_splits: [val, test]`.

- [ ] Sweep run; one `run/recipe/<model>/eval.json` per configuration, each
      carrying both splits and per-class metrics.
- [ ] `result/recipe_eval_table.csv` rebuilt from those JSONs via
      `result/model_zoo_table.py`.
- [ ] `result/table_baseline_results.md`.

**Ready:** `train/train.py` had a live defect -- it passed a `Path` as
`project=`, and never stripped Ultralytics' integration callbacks, so MLflow
attached itself and died 21 s in with `MlflowException: Invalid experiment name`,
while W&B's `on_train_end` closed the run the script had opened for itself.
Fixed 2026-09-04: `_quiet_integrations()` + `_purge_trainer()` ported from
`tune_optuna.py`, `project=` cast to `str`.

**Cost:** 17 x one 100-epoch train. Locally feasible -- measure the first one and
multiply.

## Stage 1 -- model selection, for the board that binds

**Question:** Which configuration maximises accuracy subject to a latency budget
measured *on the target board*?

**Predeclare the rule before looking at any number**, and write it into
`result/model_selection.md` as a dated decision:

> maximise **test** mAP50-95 subject to measured **Orin TensorRT FP16** latency
> at 640 px <= *B* ms, tie-broken by parameter count.

- [ ] Rule recorded, with `B` and the target board named, **before** ranking.
- [ ] `bench/bench.py` run **on the Jetson** for a shortlist, TensorRT FP16 and
      INT8, reporting inference and postprocess **separately** -- that split is
      the whole NMS vs NMS-free story, and postprocess is CPU-bound on ARM in a
      way it is not on a desktop GPU.
- [ ] Selection written down with its losing alternatives and *why* they lost.
      **This is the deliverable last round did not have.** If a constraint
      outside accuracy and latency decides it -- export toolchain, JetPack or
      TensorRT support, licensing -- that constraint is the finding and belongs
      here in full.
- [ ] `tune/tune.yaml train.model` set from this document, citing it by name.

Workstation latency does not substitute for on-device measurement and must not
be quoted as an edge number. Published vendor benchmarks are not measurements of
this system; if quoted at all, label them as vendor figures.

**Cost:** no training. Benchmarking only.

## Stage 2 -- tuning

**Question:** Which hyperparameters materially move J, and what values maximise
it, for the model stage 1 selected?

Scale is a decision to record **before starting**, not a number to drift into.
Last round ran a 68-run screen plus 265 trials x 5 folds and its winner did not
survive a change of seed. Budget accordingly.

### 2a. Screening (optional -- justify running it at all)

- [ ] Decide and record whether to screen. With 25 candidate factors a
      Plackett-Burman screen is defensible; with a pre-trimmed set it is not
      worth 340 fold-trains.
- [x] If screening: **the design must complete.** A missing row destroys the
      balance every contrast depends on. Do not analyse a partial design except
      to monitor progress, and never emit an active set from one.
      `--pb-analyse` now enforces the second half: it labels unestimable and
      aliased contrasts as such instead of as "below resolution", and stamps
      `active_factors.yaml` PROVISIONAL when the completed rows cannot attribute
      an effect, so an empty `include:` cannot read as "screened, found inert".
- [x] If screening: **the row DISPATCH ORDER is part of the design, not
      scheduling.** Ascending index order aliases with this design's Kronecker
      structure and saturates at 31 of 63 separable contrasts however many rows
      are run; `i % n_tasks` collapses the same way for n_tasks a multiple of 8.
      Rows are now dealt along a stored `run_order` whose prefixes are near
      full-rank (63/63 by row 12). See `pb_screening.md` §2, and note §3 there:
      the four-row pattern that prompted this is NOT evidence about any factor,
      and no range in `tune.yaml` was narrowed on it.
- [x] If screening: **vary the seed across centre-point replicates**, or drop the
      centre points and state that there is no pure-error estimate. Identical
      seeds on deterministic training give a spread of exactly zero, an undefined
      curvature test, and a false sense of replication.
- [x] Check the centre mean against the factorial mean before trusting any
      contrast. Last round: centre 0.4245 vs factorial 0.1653. A gap that size
      means the two-level corners are outside the region where the model trains
      at all, and a linear main-effects model fitted there describes nothing.
      **This round: centre 0.2326 vs factorial 0.0910, t = 121 -- the same
      failure, at about half the magnitude.** Diagnosed rather than left
      standing: `pb_collapse_check.py` attributes it to `lr0`, whose low level
      (1e-5) fails to train in 100 epochs for 84% of rows. Orthogonality means
      this does not bias the other contrasts, but it inflates Lenth's PSE and
      makes every main effect an average over a region that is 45% dead.
      **Before stage 2b: raise `lr0`'s lower bound.** That is the one range
      change this screen licenses -- see `pb_screening.md` §7.4, which also
      records that the pre-screen guess to cap `mosaic`/`mixup`/`cutmix` is
      refuted (`mosaic` is active and positive).

### 2a-post. What the screen's active set was actually worth (2026-09-08)

Written after all three stage-2b searches finished and disagreed with each other
on the winning configuration. The question asked was: is that disagreement
expected, or was the screening wrong? Analysis over all 301 measured trials
(TPE 101, GA 100, Ray 100) plus the screen's own statistics.

**The screen's EXECUTION was sound.** Orthogonal, balanced, complete, 63/63
contrasts estimable, and 32/32 control rows reproduced bit-identically against
the previous screen (`pb_screening.md` §9.1). Nothing arithmetic is wrong. The
problems below are about what a two-level screen can and cannot tell you.

**1. The active set was statistically thin, and this was visible at the time.**

    ME = 0.03629   SME = 0.06815   PSE = 0.01745   m = 63 contrasts, alpha 0.05
    -> expected FALSE POSITIVES at ME: 3.15
    -> factors declared active at ME: 6

Six declared active against ~3 expected by chance. Only `bgr` cleared SME
(|eff|/ME = 2.56). The other five sat at 1.26-1.57 x ME -- `momentum` 1.57,
`flipud` 1.46, `translate` 1.36, `degrees` 1.33, `mosaic` 1.26. Roughly half the
ME-level set was always likely to be noise, and that is close to what replication
across three independent searches showed.

**2. Corner-averaged main effects do not transfer to the region a search lives
in.** The curvature test already said the first-order model does not fit
(centre 0.3821 vs factorial 0.1890, t = 342). A PB main effect is a difference
of means over the design's CORNERS, and is aliased with two-factor interactions.
The searches operate near the optimum, not at the corners. Spearman rho of each
factor against outcome, within each search:

    factor      screen eff  active     TPE(J)    GA(val)   Ray(ep10)
    lr0           -0.03102     --      +0.499*   +0.170    +0.235*
    bgr           -0.09279     SME     -0.394*   +0.068    +0.011
    momentum      -0.05710     ME      +0.367*   +0.497*   +0.118
    flipud        -0.05291     ME      -0.395*   +0.254*   -0.292*
    translate     -0.04920     ME      -0.426*   -0.228*   -0.371*
    degrees       -0.04836     ME      -0.137    -0.004    -0.545*
    mosaic        +0.04578     ME      -0.312*   -0.185    +0.399*
    (* exceeds the 95% chance band for that n)

Only `translate` agrees in sign with the screen across all three searches.
`momentum` flips sign and is significantly POSITIVE in two of three. `mosaic` is
significantly negative in TPE and significantly positive in Ray. `bgr` -- the one
factor that cleared SME -- replicates only in TPE and is ~zero in the other two.

**3. THE CONCRETE MISS: the screen ranked `lr0` 7th and called it inactive
(-0.03102, 0.85 x ME). On a uniform random sample of the same space and the same
objective it is the single dominant factor.** TPE's first 32 trials are pure
random (`sampler.n_startup_trials: 32`), so they are an unbiased sample of the
space on the 5-fold J surface -- the fairest possible comparison to the screen:

    lr0        rho = +0.740*   <- screen said -0.031, inactive
    momentum   rho = +0.474*   <- screen said -0.057, NEGATIVE
    bgr        rho = -0.355*   <- screen agrees
    flipud/translate/degrees/mosaic: not significant at n=32

    lr0 < 3.16e-3 (n=16): mean J 0.3331
    lr0 >= 3.16e-3 (n=16): mean J 0.3894      difference +0.0563
    excluding the 3 collapsed trials: Pearson r = +0.469 (not an outlier artifact)

That +0.0563 is larger than four of the six effects the screen DID declare
active. The mechanism is the one `pb_screening.md` §9.4 documented for this exact
factor: averaged over corners (where mosaic, degrees, bgr etc. are at extremes)
high `lr0` is not helpful; near sane settings it is the strongest lever there is.

**Consequence, and the reason this matters rather than being academic:** had the
screen's ME list been followed mechanically, `lr0` would have been DROPPED from
stage 2b. It was kept only by DECISION 2 in `tune.yaml`, which overrode the
screen on the strength of the `lr0_cliff.py` sweep. That override preserved the
most important factor in the search.

**4. The screen was under-acted-upon.** Narrowing `lr0`'s range on the screen's
evidence worked -- collapse fell 45% -> 3% and the whole design became estimable.
The same logic was never applied to the other factors the screen flagged as
harmful at their high extremes. The searches were handed the full original
ranges and duly spent budget in regions the screen had already shown were bad:

    fraction of trials sampled in the half of the range the SCREEN says is worse
    factor      TPE    GA    Ray
    bgr         23%    0%    36%
    momentum    75%   93%    84%
    flipud      31%    0%    15%
    translate   31%    0%    26%
    degrees     47%    0%     7%
    mosaic      74%    1%    20%

(GA's near-zero exploration is premature convergence, not virtue -- it found its
best at iteration 8 and never left that neighbourhood; see `stage2b.md` Run 2.)

### Guardrails this produces

- [ ] **Do not treat a PB active set as a ranking of importance near the
      optimum.** It ranks factors by corner-averaged effect. Where the curvature
      test is significant -- as it was here, t = 342 -- that ranking is known not
      to describe the optimum's neighbourhood. State this wherever the active set
      is quoted in the paper.
- [ ] **Report the expected false-positive count next to any ME-level active
      set.** 6 active against 3.15 expected is a materially different claim from
      "6 factors matter", and only `bgr` survived the simultaneous margin.
- [ ] **A factor below ME is not a factor with no effect.** `lr0` at 0.85 x ME
      was the strongest factor in the space. Before dropping a screened-out
      factor, check it with a direct one-factor sweep -- that is what caught this.
- [ ] **After screening, NARROW the ranges of factors whose extremes were shown
      harmful, not just the one that collapsed training.** Only `lr0` got this
      treatment. `bgr`, `degrees`, `flipud`, `translate` did not, and the searches
      spent 0-47% of their budget in those flagged-bad regions.
- [x] **Prefer a small uniform random sample for judging factor importance near
      the optimum.** 32 random trials on the real objective identified `lr0` and
      `momentum` correctly where a 68-run designed screen did not, because they
      sample the region the model is actually trained in.
- [x] **DSD re-screen: BUILT and LAUNCHED 2026-09-08.** `dsd_screen.py`, 52
      runs (48 factorial + 4 centre) over all 24 factors, ~11.7h wall on 2
      GPUs. Construction independently re-verified (not trusted on the
      package's own validation claim): main effects orthogonal to all 276
      2FIs, exact zero dot products across 6072 checks. A real bug was found
      and fixed before launch -- the first run-order construction let a
      centre point split 2 of 24 foldover pairs, and the naive 2-GPU dispatch
      split every pair across workers; both fixed by dealing whole
      pair-or-centre BLOCKS rather than individual rows, re-verified at zero
      split pairs either way. Ranges cross-checked against Ultralytics'
      vendor defaults and its small-dataset guide before launch -- no changes
      made; every deviation from vendor defaults already had evidence behind
      it. Full writeup: `pb_screening.md` §12.
      **RESULT (2026-09-09): complete, 52/52 rows, ~11.5h. NO hidden factor
      found.** active(ME)=[bgr, translate], active(SME)=[bgr] -- and all 17
      factors the PB screen never resolved come back flat (|t| < 1.1, most
      < 0.8), against a design specifically built to be unbiased by the
      second-order effects that hid `lr0`. `bgr` is the sole SME survivor in
      BOTH screens and `translate` is active in both: two independent designs
      (2-level PB, 3-level DSD) agreeing on the strongest signal.
      The dominant finding is a **lack-of-fit F = 4725 (p=4.4e-06)** alongside
      curvature t=329 -- main-effects screening cannot describe this surface,
      confirmed now from two independent design families. A bug was caught in
      the first analysis pass (tested coefficients against pure error rather
      than residual error, 69x too small, flagged 22 of 24 factors
      "significant"); fixed, and recorded in §12.6 because it is the same
      mistake `stage2b.md` warns about in writing.
      (Superseded plan, kept for the record: Morris/Elementary-Effects
      screening was the runner-up option -- its per-factor sigma statistic
      would also have flagged `lr0` directly -- but needs more runs for
      comparable power, r*(k+1) with r=4 giving only 100 at k=24.)

### 2b. Search

- [x] New study name; never resume a journal across a change of space or model.
      `optuna.study: RoadSight-optuna-yolo26n-musgd-screened`, set alongside
      `include: [lr0, bgr, momentum, flipud, translate, degrees, mosaic]` in the
      same edit. Three decisions recorded in tune.yaml's `include` block: ME over
      SME; `lr0` kept despite being below resolution in screen 2 (§9.4); `bgr`
      searched rather than fixed at 0, because a PB main effect is aliased with
      two-factor interactions and the sign is not clean enough to hard-code.
- [ ] Trial budget fixed in `tune.yaml` and **not raised mid-flight**. If it is
      raised, that is a recorded decision and the write-up reports the true
      total, not the planned one.
      **THIS IS THE ONE OPEN BLOCKER: `optuna.n_trials` is still null.** Cost on
      the two local cards is ~28 min per trial (5 folds x 100 epochs), two trials
      in parallel, so ~14 min/trial wall: 100 trials ~23 h, 150 ~35 h, 300 ~70 h.
      `sampler.n_startup_trials` is 32, so below ~64 trials TPE barely engages and
      the run is mostly random search. Recommendation: **100**. The search is now
      7-dimensional rather than 25, and last round's evidence says budget is not
      the binding constraint -- 265 trials produced a winner that did not survive
      a seed change, because every delta sat inside the 0.0088 noise floor on J.
      More trials do not fix a noise-limited comparison.
- [x] Trial budget: TPE ran **101** trials (Run 1); the GA is set to **100**
      iterations (Run 2). Report those true numbers, not a planned figure.
- [ ] **Measure the DEFAULT configuration on 5-fold J** (~28 min). Without this
      control neither search can be said to have improved anything -- `best minus
      mean` within a search is the winner's-curse spread, not a gain. See
      `stage2b.md` "Still unmeasured".
- [ ] Pruned trials retained in all exported tables.
- [x] fANOVA importances exported (2026-09-08, `pb_screening.md` §11.1, zero
      extra GPU cost -- ran on the 63 COMPLETE trials already in the study):
      `lr0 0.2657, momentum 0.2400, translate 0.2043, mosaic 0.1402,
      flipud 0.0735, bgr 0.0685, degrees 0.0079`. Independently confirms
      §2a-post: `lr0` ranks FIRST here after the screen ranked it inactive.
      Treat a factor sitting on a range boundary as a flat direction, not a
      result.

**Cost:** the dominant term. Size it against the GPU actually available.

## Literature check: is there a smarter method, and what should this project
## actually expect from tuning? (2026-09-08)

Written after three stage-2b searches (TPE, GA, Ray+ASHA) all disagreed with each
other and with the screen. Before running a fourth search, checked what the
methods literature says about tuning under exactly this project's constraints:
977 training images, effect sizes (delta_search ~0.03-0.04, upper bound) close to
the measurement noise (0.0088 fold-mean, 0.032 single-split test).

### Calibration first: what does the field actually deliver here?

- **Probst, Boulesteix & Bischl, "Tunability: Importance of Hyperparameters of
  Machine Learning Algorithms"** (large benchmark, 38 datasets): for many
  algorithms "one should not expect considerable gains from hyperparameter
  tuning on average" -- tunability varies widely by algorithm and dataset, and
  some algorithms (random forests) barely move off their defaults.
- **A directly comparable recent paper: Gill & Rajendran (2026), "Hyperparameter
  optimization of YOLO using differential evolution, multi-fidelity
  optimization, and Bayesian optimization," Scientific Reports 16:16117,
  doi:10.1038/s41598-026-47827-6.** Reports large gains from a DE-then-BO
  two-stage search (+13.5% to +20.96% mAP50-95) -- but on VisDrone2019 (6,471
  training images) and their Realm dataset (5,342 training images), 5-7x this
  project's 977. Read the paper directly (PMC13199439): **it reports zero
  variance, no repeated seeds, no confidence intervals, no significance
  testing anywhere** -- every number is a single run. Its own SGD results
  (Realm: mAP +0.6%, VisDrone: +2.4%, recall NEGATIVE on both) are within what
  this project would call noise, reported without comment.
- **Few-shot detection literature** (search summary, arxiv few-shot detection
  survey material): "performance fluctuations from hyperparameter tuning were
  generally less than 2%... compared to variances caused by different sampling
  seeds, such fluctuations are not significant" -- and explicitly, "with few
  hundred training images, hyperparameter gains tend to be within the noise
  variance of the problem."

**Reading:** this project's own finding -- effect sizes of the same order as the
noise floor, on 977 images -- is not a sign of anything done wrong. It is what
the small-dataset literature predicts, and the honest, noise-quantified version
of a comparison the published YOLO-HPO literature is not making. That is a
citable methodological contribution in its own right: most published YOLO HPO
work does not report variance, so its gains cannot be told apart from selection
noise, especially on small datasets.

### The specific gap in the pipeline so far: no method here controls for winner's curse

**Nested cross-validation** (`machinelearningmastery.com`/general ML methodology
literature): "when the same cross-validation procedure and dataset are used to
both tune AND select a model, it is likely to lead to an optimistically biased
evaluation... the magnitude of this bias is largest in small-sample,
high-dimensional settings where the search space is rich relative to the data."
That is exactly `delta_search = +0.0385` in `stage2b.md` -- trial 89 was picked
as the max of 101 trials scored on the SAME 5 folds the comparison then used.
The fix nested CV describes is precisely what `todo.md`'s Stage 3 replication
step already exists to do (retrain the winner at an independent seed) -- this is
confirmation the project already has the right next step queued, not a new one.

### Methods that specifically target THIS project's failure modes

1. **Racing / sequential statistical testing (irace, F-race, and specifically
   Buczak, Groll et al., "Using Sequential Statistical Tests for Efficient
   Hyperparameter Tuning," AStA Adv. Stat. Anal. 2024, arXiv:2112.12438; their
   SQRS = Sequential Random/Quasi-Random Search).** Built for exactly this
   project's evaluation protocol: resampling folds one at a time (this project
   already does 5-fold), running a sequential test after each fold to DISCARD a
   configuration once it is statistically dominated, instead of always
   completing all 5 folds. Controls Type I/II error explicitly, so it does not
   silently reintroduce false positives the way an unprincipled early-stop
   would. This is the most directly applicable literature match: no new
   infrastructure needed, just a per-fold stopping rule layered on the existing
   `fold_datasets`/`train_one` loop, and it would have let the 45%-collapsed
   region in the FIRST screen (before `lr0` was fixed) be abandoned after 1-2
   folds instead of paying for all 5 on every dead row.

2. **Response Surface Methodology (RSM), the textbook second phase after a PB
   screen** (Lujan-Moreno, Howard et al., "Design of Experiments and Response
   Surface Methodology to Tune Machine Learning Hyperparameters, with a Random
   Forest Case-Study," ESWA 2018; also Pannakkong et al. 2022, Math. Probs.
   Eng., ANN/SVM/DBN case study). The classical DOE pipeline is SCREEN (this
   project did this, twice) then RSM -- a small quadratic design (Central
   Composite or Box-Behnken) fit LOCALLY around the promising region -- not a
   third global black-box search. This project went screening -> TPE/GA/Ray
   instead of screening -> RSM. Given the screen's own curvature test is
   overwhelming (t=342, `pb_screening.md` §9.5) -- the textbook trigger for
   moving to RSM -- a local quadratic design around trial 89's neighbourhood on
   the ~3 factors that replicate across searches (see `todo.md` §2a-post:
   `translate` agrees in sign everywhere; `bgr`, `momentum` partially) would
   directly model the interaction structure a fourth global search cannot.

3. **BOHB, if another multi-fidelity search is wanted** (Falkner, Klein &
   Hutter, "BOHB: Robust and Efficient Hyperparameter Optimization at Scale,"
   ICML 2018; confirmed via multiple surveys retrieved). BOHB fits an
   INDEPENDENT surrogate model PER FIDELITY LEVEL and only uses the
   highest-fidelity model once enough data exists there. This is the specific,
   named fix for the failure diagnosed in `stage2b.md` Run 3: plain
   `search_alg=optuna` under ASHA feeds one TPE model a mix of 10-, 30-, 90- and
   100-epoch reported values as if they were comparable, and that run's
   permutation test (p=0.73, no evidence of directed search) is consistent with
   exactly that kind of corrupted signal. Lower priority than 1-2 given the
   effect sizes already measured are close to noise regardless of sampler.

4. **Repeated k-fold with multiple partition seeds**, not more search
   iterations, if the real bottleneck is measurement noise (general small-sample
   CV literature, consistent with nested-CV sources above). Averaging J over
   several independent 5-fold partitions (different `kfold_split.py --seed`)
   shrinks the PARTITION-specific component of variance that a single 5-fold
   split cannot -- directly attacks the 0.0088 floor itself rather than
   searching harder against it. Cheap relative to another 100-trial search: N
   extra folds cost N x the per-fold time, not N x a full search.

5. **Population-Based Training (PBT)** was surveyed and is NOT recommended here.
   It reuses partly-trained weights and mutates hyperparameters greedily during
   training, which is a good fit for schedule-like hyperparameters (learning
   rate decay) but has a documented failure mode of prematurely collapsing
   toward whatever looks good early (e.g. greedily decaying `lr0` for an
   immediate metric bump) -- the same class of risk ASHA's grace_period already
   demonstrated on this project's augmentation-heavy 7-factor space (Run 3,
   `stage2b.md`), for a method with less principled statistical control than
   option 1.

### Recommendation, in priority order

1. **Replicate trial 89 at an independent seed** (already queued in Stage 3
   below) -- this is the single highest-value action and the literature
   confirms it addresses a real, named bias, not a formality.
2. **If pursuing further search budget, use racing/sequential testing (item 1
   above) rather than a fourth global black-box search.** It is compatible with
   the existing fold loop and directly saves budget on the kind of collapsed
   region the first screen hit.
3. **If pursuing a better optimum specifically, do local RSM around trial 89
   rather than another wide search** -- the curvature test already proved a
   global first-order/black-box search is fighting a landscape it cannot see.
   **DONE 2026-09-09** as a fixed 27-point grid rather than a quadratic design
   (same rationale); found nothing past noise -- see the addendum status entry
   above and `tuning.md` §10.
4. **Run one repeated-k-fold partition** (a second `kfold_split.py --seed`) on
   the current leaders to shrink partition variance before making a final
   accuracy claim, cheaper than more search iterations.
5. **State the noise-floor finding as a result, not an apology.** It is
   consistent with the tunability literature and is a more rigorous treatment
   than the comparable published YOLO-HPO work, which reports large gains with
   no variance control on datasets several times this size.

## Stage 3 -- replication and final evaluation

**Question:** Does the winner survive a change of seed, and what does it score on
the untouched test split?

- [x] Top-k finalists re-run at an independent seed (2026-09-08, seed 1 vs
      search seed 0). NO finalist collapsed: deltas ranged -0.00097 to +0.00660,
      all near the noise floor -- unlike last round's leader, which fell 0.0103.
- [x] Selection by the predeclared aggregate over both seeds: trial 89 selected
      (mean_J 0.42361), but its gap to runner-up trial 37 (0.00333) is INSIDE
      89's own pooled sd (0.02541) -- reported as a statistically indistinguishable
      top pair, not a clean single winner, per the predeclared rule.
- [x] `--verify` on trial 89, retrained on the full train split, val and test
      scored once:
          test mAP50:     0.7793 -> 0.7669  (-0.0123)
          test mAP50-95:  0.4330 -> 0.4397  (+0.0067)
      Both |delta| < 0.032 noise floor. **NO ACCURACY GAIN DEMONSTRATED** -- the
      terminal result of this tuning campaign. Full writeup, per-class table,
      and why this is a legitimate result rather than a failure:
      `stage2b.md` "Stage 3 -- replication and verify".
- [x] **Control arm.** Done via `arm_eval.py` (not `tune/control.yaml`, which
      was never populated this round) in the same session as the searches:
      `delta_recipe = -0.0174`, `delta_search = +0.0385` (upper bound, on the
      5-fold J surface -- see `stage2b.md` "Controls measured"). NOTE this
      decomposes J, not the test-split delta verified above; the two are
      consistent in direction but J's effect size did not survive to test.
- [x] **DONE 2026-09-09. Paired k-fold, tuned vs untuned on identical folds,
      differenced within fold.** Run at seed 1 (neither arm selected on it);
      the tuned arm's fold scores came from Stage 3 replication, the two
      control arms were re-run at seed 1 for this test.
          delta_search  +0.03410  t(4)=3.04  p=0.038  5/5 folds  SIGNIFICANT
          delta_total   +0.03528  t(4)=3.72  p=0.021  5/5 folds  SIGNIFICANT
      First significant tuning gain this project has produced (previous round:
      t=1.48, 3/5, not significant). Winner's curse was modest -- delta_search
      shrank only 12% moving off the selection seed.
      **BUT this is the surface tuning was performed on**, and the held-out
      test split still shows +0.0067 mAP50-95 inside the 0.032 noise floor.
      Both facts belong in the write-up together. Caveat on delta_total: the
      baseline-recipe control swings 0.0139 between seeds, larger than the
      noise floor, so its p-value is optimistic; delta_search is the more
      trustworthy number. Full analysis: `stage2b.md` "Stage 3b".
      (Original framing kept for the record:) Paired
      k-fold, tuned vs untuned on identical folds, differenced within fold.
      Still the one item on this list with real statistical power for an
      effect this size -- five paired deltas and a t-statistic instead of one
      difference between two 229-image numbers, the design that gave the
      previous round's yolo26n claim what little signal it had (tuning.md
      §2.4, t=1.48). Needs `kfold_train.py`/`kfold_tuning_paired.py`
      repointed at `selected.yaml` and the yolo26n head -- see
      `LOCAL_HANDOFF.md`'s adaptation notes. ~half a day. Revisit once the DSD
      re-screen (below) either surfaces a new factor worth re-searching or
      comes back clean -- either outcome changes what config this test should
      even be run on.
- [x] `verify.json` completed 2026-09-08 with environment versions (torch
      2.13.0+cu130, ultralytics 8.4.131, CUDA 13.0), checkpoint sha256, and
      per-class test metrics -- filled in after the fact since the checkpoint
      was still on disk, no retraining needed.

## Stage 4 -- deployment benchmarking

- [ ] `bench/bench.py` on the target board for the final checkpoint: FP32 / FP16
      / INT8, latency and throughput, with the quantisation accuracy delta
      measured rather than assumed.
- [ ] Accuracy re-scored **after** export/quantisation. INT8 accuracy is not the
      PyTorch accuracy.

## Deliverables, by directory

Each `result/` subdirectory carries a README stating objective, configuration,
result, artifacts and caveats. A stage without one is not finished.

| Path | Holds |
|---|---|
| `result/recipe_eval_table.csv` | stage 0, all 17 configurations, both splits |
| `result/model_selection.md` | stage 1 rule, on-device measurements, decision + rejected alternatives |
| `tune/result/<screen>/` | stage 2a design, effects, active set, README |
| `tune/result/<study>/` | stage 2b trials, importances, study summary, README |
| `tune/result/final/` | stage 3 selected config, replication, control, paired k-fold, `verify.json`, README |
| `bench/result/` | stage 4 on-device latency and quantised accuracy |

## Budget

The Roihu allocation is effectively spent: **~2,870 BU of 31,000 remain**, and
the previous round's stages 1-2 alone cost ~20,000. **This round cannot repeat
that shape on that allocation.** Either it runs on local hardware at a reduced
search size, or it needs a new allocation requested against the plan above.

Measure before committing: `python tune/tune_optuna.py --smoke` reports real
seconds per epoch for the GPU in use. One 100-epoch fold-train was 19.9 BU
(5.96 min) on a GH200 at batch 32 and 15.2 min on an RTX 2080 Ti at batch 16.

| Stage | Unit | Count | Note |
|---|---|---:|---|
| 0. Baseline sweep | 100-epoch train | 17 | locally feasible |
| 1. Model selection | benchmark only | -- | no training |
| 2. Tuning | fold-train | **decide and record** | the dominant term |
| 3. Replication + verify + control + paired k-fold | fold-train | 25 + 1 + 1 + 10 | |
| 4. Deployment benchmark | benchmark only | -- | on-device |
