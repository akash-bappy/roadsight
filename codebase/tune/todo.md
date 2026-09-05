# TODO: baseline -> model selection -> tuning -> benchmarking

**Objective.** Select, tune and verify a detector for the RoadSight edge
deployment (Jetson Orin class), with every decision traceable to a recorded rule
and a measurement taken on the hardware the claim is about.

Status (2026-09-05, later): **`lr0` floor raised and the screen is RE-RUNNING.**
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

### 2b. Search

- [ ] New study name; never resume a journal across a change of space or model.
- [ ] Trial budget fixed in `tune.yaml` and **not raised mid-flight**. If it is
      raised, that is a recorded decision and the write-up reports the true
      total, not the planned one.
- [ ] Pruned trials retained in all exported tables.
- [ ] fANOVA importances exported. Treat a factor sitting on a range boundary as
      a flat direction, not a result.

**Cost:** the dominant term. Size it against the GPU actually available.

## Stage 3 -- replication and final evaluation

**Question:** Does the winner survive a change of seed, and what does it score on
the untouched test split?

- [ ] Top-k finalists re-run at an independent seed. Report the search-to-
      replicate drop per finalist -- last round's leader fell 0.0103, more than
      the 0.0088 noise floor, which is the winner's curse and worth reporting.
- [ ] Selection by the predeclared aggregate over both seeds, not the best single
      run. If the finalist spread is inside the pooled sd, **say so** rather than
      presenting the leader as a winner.
- [ ] `--verify` on the SELECTED config, retrained on the full train split, then
      val and test scored once.
- [ ] **Control arm.** `tune/control.yaml` -- the tuned recipe with none of the
      searched values -- decomposing the total into `delta_recipe` and
      `delta_search`. Without it a tuned-vs-baseline delta is uninterpretable,
      because the two arms differ in fixed recipe arguments as well as searched
      ones. Run it in the same session as `--verify`, not months later.
- [ ] **Paired k-fold**, tuned vs untuned on identical folds, differenced within
      fold. This is the only comparison here with the power to resolve an effect
      the size of the one being claimed: five paired deltas and a t-statistic
      instead of one difference between two 229-image numbers.
- [ ] `verify.json` records hyperparameters, seed, **environment versions**,
      **checkpoint path and hash**, val/test metrics, and **per-class metrics**
      (the baseline table has per-class columns; a final table cannot be
      like-for-like without them).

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
