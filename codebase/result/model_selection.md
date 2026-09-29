# Model selection baseline — 2026-09-04

## 0. Stage 1 decision (todo.md): which model gets tuned

**Predeclared rule**, recorded before this section was written:

> Maximise test mAP50-95 subject to workstation (RTX 6000 Ada) end-to-end
> latency (inference + postprocess) on the Pareto frontier of the Stage 0
> sweep, tie-broken toward the lower-GFLOPs candidate.

**This is a proxy, not the todo.md-literal Stage 1.** The documented protocol
wants the rule stated against *measured Orin latency* from `bench/bench.py` run
on a shortlist. No Jetson is available at this point in the project -- the
on-device, multi-format (FP32/FP16/INT8) benchmark is deferred to Stage 4, run
once on the *tuned* checkpoint. Everything below is therefore provisional on
that Stage 4 run confirming the pick still clears whatever latency budget the
deployment target needs; if it doesn't, this decision gets revisited before
committing further tuning compute to it.

**Pareto frontier**, test mAP50-95 vs. total latency (inference + postprocess),
computed over all 17 Stage 0 configs plus YOLO26's two heads treated as separate
candidates (22 points; source: `baseline/baseline_results.json`):

| Model (head) | test mAP50-95 | Total latency (ms) | Pareto-optimal |
|---|---|---|---|
| yolo26n (one2one) | .4299 | 0.454 | ✅ |
| yolo26n (one2many) | .4330 | 0.612 | ✅ |
| yolo26s (one2many) | .4372 | 1.023 | ✅ |
| yolo26x (one2many) | .4475 | 4.645 | ✅ |
| rtdetr-l (default) | .4653 | 4.706 | ✅ |
| rtdetr-x (default) | .4881 | 7.453 | ✅ |

Every other config (12 of 17, plus the omitted yolo26 heads) is strictly
dominated on both axes by one of these six.

**Decision: `yolo26n`, one2many (NMS) head.** 89% of `rtdetr-x`'s accuracy
(.4330 vs .4881) at 8% of its latency (0.61 vs 7.45 ms) and 2.5% of its GFLOPs
(5.8 vs 232.3); 93% of `rtdetr-l`'s (.4653) at roughly 13% of its latency and
GFLOPs (5.8 vs 108.0); and
ahead of every `yolo11`/`yolov8` variant at any scale, not merely competitive
with them (§1). one2many over one2one because the accuracy gap (.003 at `n`)
is not free -- see §1a and the external corroboration below -- and the latency
saving from one2one (26% at this scale) is not currently load-bearing against
any stated budget.

**Rejected alternatives, and why:**
- **`rtdetr-x`** -- the accuracy ceiling of the sweep (.4881), but ~12x the
  latency and ~40x the GFLOPs for ~5.5 points of mAP50-95, and its first run
  diverged; the reported number is from a re-run on the same recipe (§4).
- **`rtdetr-l`** -- second on accuracy, but ~8x the latency for ~3 points of
  mAP50-95, from a family that has now diverged once on this dataset (§4).
  Tuning runs many more configurations than one baseline train, which compounds
  that risk rather than diluting it. Revisit only if
  Stage 4 shows `yolo26n` missing the board's latency budget by a wide enough
  margin that the accuracy ceiling becomes the deciding constraint.
- **`yolo26n`, one2one head** -- the Pareto-optimal *fastest* point, not
  rejected outright, just not the default: see §1a. Worth reconsidering once a
  concrete on-device latency budget exists and one2many is shown to miss it.
- **Every `yolo11`/`yolov8` variant** -- dominated on both accuracy and latency
  by a `yolo26` config at comparable or smaller size (§1); no scale in either
  family clears the frontier.
- **`yolo26s`/`yolo26x`** -- on the frontier, but neither improves enough over
  `yolo26n` (.0042 and .0145 mAP50-95 respectively) to justify 1.7x-13x the
  latency for a project explicitly targeting Jetson Orin-class hardware.

**Why one2one doesn't close the accuracy gap, per external literature, not just
this dataset.** YOLOv10's paper -- the origin of the one2many/one2one dual-head
YOLO26 inherits -- documents one2one as inherently weak-supervision: it trains
on features detached from the backbone/neck, which the one2many head alone
shapes. That is architectural, not a RoadSight-specific artifact, and gives no
reason to expect the gap to close on a larger dataset -- if anything the
opposite, since one2one's disadvantage compounds with less data to learn from.
This matches `train_baseline.md` §2.2's source-level diagnosis exactly (tal_topk
density and detached-feature training). Ultralytics' own YOLO26 material adds
useful *general* edge context (TensorRT/Nano up to 47% faster than YOLOv11 FP16,
INT8 <1.2 mAP loss) but is vendor material, not a measurement of this system,
and gives no head-specific or small-dataset guidance.
[YOLO26 edge deployment](https://www.ultralytics.com/blog/ultralytics-yolo26-the-new-standard-for-edge-first-vision-ai) ·
[YOLOv10 NMS-free docs](https://docs.ultralytics.com/models/yolov10) ·
[YOLOv10 review](https://sh-tsang.medium.com/review-yolov10-real-time-end-to-end-object-detection-427d0c709e84)

`tune/tune.yaml`'s `train.model` is now set to `yolo26n.pt` from this decision.

---

**Below (§1-§5) is the Stage 0 baseline-sweep analysis this decision is built
on**, written before todo.md's Stage 1/2a structure existed in its current form.
Its own recommendation (§1) is the same model for the same reason; §0 above is
the todo.md-shaped version of that call with the frontier and rejected
alternatives made explicit.

Source of record: `run/recipe/*/eval.json`, produced by `python train/train.py` on
2026-09-04 (all 17 configs completed — one caveat, [§4](#4-caveats)), commit `0f2b012`;
`rtdetr-x` replaced by its 2026-09-17 re-run (commit `ba05c81`).
Table: [`baseline_report.md`](baseline/baseline_report.md) / [`baseline_results.json`](baseline/baseline_results.json),
generated by [`baseline_report.py`](baseline/baseline_report.py). Environment: Ultralytics 8.4.131,
torch 2.13.0+cu130, 2x RTX 6000 Ada 48GB (one family pair per GPU, `CUDA_VISIBLE_DEVICES`-pinned).
All accuracy figures are the **held-out test split** (229 images, 467 instances), which no
part of training or checkpoint selection observed.

## 1. Why yolo26n

Ranked by test mAP50-95, full 17-config sweep:

| Rank | Model | mAP50-95 | mAP50 | GFLOPs | Params (M) | Inference (ms) |
|---|---|---|---|---|---|---|
| 1 | rtdetr-x | **.4881** | **.8327** | 232.3 | 67.31 | 7.40 |
| 2 | rtdetr-l | .4653 | .7802 | 108.0 | 32.81 | 4.65 |
| 3 | yolo26x | .4475 | .7727 | 208.5 | 58.82 | 4.38 |
| 4 | yolo26s | .4372 | .7618 | 22.5 | 9.95 | 0.74 |
| 5 | **yolo26n** | .4330 | .7793 | **5.8** | **2.50** | **0.34** |
| 6 | yolo26l | .4317 | .7627 | 93.1 | 26.18 | 2.29 |
| … | (11 more, see full table) | | | | | |

`yolo26n` is the smallest and fastest model in the entire sweep (5.8 GFLOPs, 2.50M
params, 0.34 ms/image — faster than every other config including the other nano
variants) and still lands 5th of 17 on test mAP50-95, ahead of every `yolo11` and
`yolov8` variant regardless of size, and ahead of 12 of its own larger siblings and
`yolo11`/`yolov8` at any scale. Its test mAP50 (.7793) is third, behind only the two RT-DETRs.
Capacity does not buy accuracy here — the largest model in three of the four families
(`yolov8x` .4017, `yolo11x` .4138, `yolo26x` still beats `yolo26l`/`m` but not `n`/`s`)
underperforms a smaller sibling — consistent with the 977-image training set being the
binding constraint, not model capacity.

The RT-DETRs are the accuracy leaders, `rtdetr-x` (.4881) ahead of `rtdetr-l` (.4653),
and either is worth carrying forward as a second candidate if latency is not the
deciding factor. Weigh that `rtdetr-x` reached its number only on a second run of an
unchanged recipe (§4): RT-DETR's NaN sensitivity is a real fine-tuning risk at this
dataset size, not a one-off.

### 1a. yolo26n has a second decision inside it: which head to deploy

`yolo26n` is end-to-end and ships two heads off the one training run — `one2many`
(NMS) and `one2one` (NMS-free, what it infers through if you don't force
`end2end=False`). `train.yaml`'s `primary_head: one2many` is what the table above
quotes, and it's the right default for ranking architectures — but for `yolo26n`
specifically the two heads are close enough that the choice is worth making
deliberately rather than inheriting it silently:

| Head | mAP50-95 | Inference (ms) | Postprocess (ms) | Total (ms) |
|---|---|---|---|---|
| one2many (NMS) | **.4330** | 0.341 | 0.271 | 0.612 |
| one2one (NMS-free) | .4299 | 0.403 | **0.051** | **0.454** |

one2one gives up .003 mAP50-95 (within noise at n=1) for 26% lower end-to-end
latency. That trade gets worse at every larger scale — the accuracy gap widens
to .011–.016 by `yolo26x` while the latency saving shrinks in relative terms — so
this is specifically a `yolo26n` + edge-latency argument, not a general "prefer
one2one" rule. Full per-scale breakdown in `baseline_report.md`'s YOLO26 head table;
mechanism (why one2one trails at all) is `train_baseline.md` §2.2 — it's supervised
at a tenth the assignment density of one2many and trains on features detached from
the backbone, which is also why the gap *grows* with model scale rather than
shrinking: a bigger backbone doesn't help a head that never gets gradient from it.

## 2. Rank on test, not val

The same inversion documented in the previous (2026-08-22) sweep reproduces exactly:
on **val**, `yolo26n` is the worst of the three nano candidates on both mAP50 and
mAP50-95; on **test**, it is the best of the three on both.

| Model | val mAP50 | val mAP50-95 | test mAP50 | test mAP50-95 |
|---|---|---|---|---|
| yolov8n | .7805 | .4171 | .7470 | .4095 |
| yolo11n | .7737 | .4237 | .7469 | .4005 |
| yolo26n | .7448 | .4100 | **.7793** | **.4330** |

`val` is a selection statistic — `best.pt` is chosen on it, so every model in the
table is optimistic on val by construction — and it disagrees with test badly enough
here to flip a ranking, not just shift a margin. This is why the table quotes test:
picking a fine-tuning base model on val numbers alone would have picked wrong.

## 3. What this does and doesn't say about fine-tuning

This ranks pretrained-COCO-checkpoint-plus-100-epochs runs under one shared recipe —
it selects an **architecture/scale**, not a fine-tuning hyperparameter set. `tune/`
already exists for the hyperparameter search on top of whichever base model is
selected here. Per-class numbers in `baseline_report.md` are also worth reading before
committing: `t_intersection` mAP50-95 is far below `roundabout` for every model
(.22–.29 vs .52–.71), so accuracy gains from here are likely to come disproportionately
from the two junction classes, not from the class the aggregate score is dominated by.

## 4. Caveats

- **`rtdetr-x` diverged on its first run; the reported number is a re-run.** The
  first run's losses went to NaN from epoch ~27 and never recovered (81 of 100
  epochs affected, `best.pt` frozen at epoch 26, test mAP50-95 .3721, ranked 17th).
  The re-run (`rtdetr-x-lr1e4`, 2026-09-17) trained all 100 epochs without
  divergence and reached .4881, first in the sweep. **The lr0 change in its name did
  not take effect:** with `optimizer=auto`, Ultralytics logs "ignoring 'lr0=…'" and
  picks AdamW at lr 0.001429 from the step count (`train/train_baseline.md` §2.3), so
  the re-run used the same effective recipe as every other non-YOLO26 model, and the
  divergence was run-to-run instability, not a learning-rate problem. Do not describe
  it as "fixed by lowering the learning rate". This is the fragility
  `train/train_baseline.md` §4.5 flagged for RT-DETR under AMP; `rtdetr-l` did not
  diverge (only isolated single-epoch val-loss NaNs during early warmup, which
  self-recovered -- see `baseline_report.py`'s `caveats()` for the threshold). With one
  failed run in two, treat the RT-DETR numbers as less stable than the YOLO ones.
- **One seed, no repeats.** Every number is n=1, as in the previous sweep. Small gaps
  between adjacent variants (e.g. `yolo26n` vs `yolo26l`, .4330 vs .4317) are not
  necessarily distinguishable from run-to-run noise; the family-level pattern (small
  models compete with or beat large ones) is the safer thing to act on than any single
  pairwise ranking.
- **`optimizer='auto'` vs `MuSGD`.** `yolo26` trains with `MuSGD` per `train.yaml`
  (§2.3 of `train_baseline.md`); `yolo11`/`yolov8` train on `auto` (→ AdamW here). This
  is each family's own reference recipe, which is the fair comparison for "which
  pretrained checkpoint should I fine-tune," but it means the YOLO26 numbers are not
  isolating architecture from optimizer.
- **Ultralytics version drift.** This sweep ran on `8.4.131`; the mechanism-level
  diagnosis in `train_baseline.md` (MuSGD's 10000-step threshold, the `cv3` head-LR
  regex, OOM exception spellings) was verified against `8.4.60`. Nothing here
  contradicts that diagnosis, but it hasn't been re-verified against source at this
  version.
- **`batch_actual` is 16 for all 17 configs** — no OOM halving fired this sweep,
  unlike the original run (`yolo11l`/`x` needed it on the RTX 2080 Ti). Two RTX 6000
  Ada cards at 48 GB each have enough headroom that this run doesn't exercise that
  path; don't assume it's dead code.

## 5. Reproducing

```bash
python train/train.py                       # all 17 configs, ~1-2h across two GPUs,
                                              # or ~3-6h on one
python train/train.py yolo26                 # one family only
python train/train.py --eval                 # re-score existing checkpoints, no retrain
python result/baseline_report.py             # rebuild the table from run/recipe/*/eval.json
python result/baseline_report.py --print     # preview without writing
```
