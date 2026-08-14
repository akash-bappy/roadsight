# Baseline training protocol, and why YOLO11 beats YOLO26 here

What `codebase/train.py` runs, and a diagnosis of the YOLO11 / YOLO26 gap traced to
Ultralytics source. Written to be the source for the paper's experimental-setup and
results sections.

**No result tables in this document.** The sweep is being re-run under the corrected
script, so every number here would go stale. What is recorded instead is the *mechanism*,
the *method* by which each claim was established, and the *procedure* to regenerate the
numbers. Where a finding is quantitative, the measurement recipe is given so it can be
re-derived rather than trusted.

Diagnosis verified **2026-08-14** on `ultralytics 8.4.60`, `torch 2.8.0+cu128`, single
**RTX 2080 Ti (11 GB)**, against dataset version 7 (974 train / 218 valid / 224 test
images; 2011 / 430 / 427 instances).

---

## 1. Protocol

One run per (family, variant), 3 families × 5 variants = 15 runs. Everything not listed
is an Ultralytics default and is deliberately left there — this sweep exists to rank
architectures under one fixed recipe, and the hyperparameter search is a separate stage
(`tune.yaml`).

| Setting | Value | Note |
|---|---|---|
| Families | `yolo26`, `yolo11`, `yolov8`, `rtdetr` | |
| Variants | `n`, `s`, `m`, `l`, `x` | **RT-DETR ships only `l` and `x`** — 17 runs, not 20 |
| Epochs | 100 | |
| Patience | 20 | early stop on fitness |
| Batch | 16 | reduced automatically on CUDA OOM, see §4.2 |
| Image size | 640 | but see §4.5 — RT-DETR does not honour this by default |
| `close_mosaic` | 10 | mosaic off for the last 10 epochs |
| Mosaic | 1.0, except **0.0 for RT-DETR** | forced, see §4.5 |
| Optimizer | `auto`, except `MuSGD` for YOLO26 | see §2.3 |
| AMP | on | default |
| Nominal batch `nbs` | 64 | ⇒ gradient accumulation ×4 |
| Seed | 0 | default; **not** deterministic mode |
| Pretrained | COCO weights per variant | |

Validation is the `valid` split at `conf=0.001`, `iou=0.7`, `max_det=300`. Reported
metrics are Ultralytics' post-training re-validation of `best.pt`, not the last epoch.

**Report the batch size alongside any result.** Batch is not guaranteed to be 16 — two
independent mechanisms can lower it mid-sweep (§4.2), and batch interacts with the
`nbs=64` accumulation. `train.py` records the batch that actually trained as
`batch_actual` in the W&B config and summary; the run *name* only records what was
requested.

## 2. Why YOLO11 outperforms YOLO26

### 2.1 The deficit is recall, not localization

Precision is competitive or better for YOLO26 across the sweep; recall is where it
loses. Localization quality is *identical* between the families.

**How to verify:** compute the ratio mAP50-95 / mAP50 per model. This isolates how
tightly boxes sit once found, independent of how many are found. In the 2026-08-13 sweep
it was flat across both families and all variants, spanning 0.500–0.520 with no
separation between YOLO11 and YOLO26.

This rules out the most obvious architectural suspect. YOLO26 sets `reg_max: 1`
(`cfg/models/26/yolo26.yaml`), disabling Distribution Focal Loss — `BboxLoss` takes
`dfl_loss = None` and `use_dfl = False`, which is why `train/dfl_loss` logs ≈ 0.008 for
YOLO26 against ≈ 1.1–2.4 for YOLO11. **Removing DFL costs nothing measurable here.** The
gap is in *finding* junctions, not in drawing boxes around them.

### 2.2 The NMS-free one2one head is under-supervised at this dataset size

This is the dominant explanation.

YOLO26 is end-to-end (`end2end: True`). At inference it predicts **only** from its
one2one branch — `Detect.forward` in `nn/modules/head.py`:

```python
preds = self.forward_head(x, **self.one2many)
if self.end2end:
    x_detach = [xi.detach() for xi in x]           # gradient stops here
    one2one = self.forward_head(x_detach, **self.one2one)
    preds = {"one2many": preds, "one2one": one2one}
...
y = self._inference(preds["one2one"] if self.end2end else preds)
```

Two consequences, both amplified by a small dataset:

1. **`E2EDetectLoss` trains the two branches at different assignment densities** —
   `one2many` at `tal_topk=10`, `one2one` at `tal_topk=1`. The branch YOLO26 actually
   infers from receives roughly one tenth the positive anchors per epoch.
2. **The one2one branch runs on detached features**, so its loss never updates the
   backbone or neck. It is a thin head learning on a representation shaped entirely by
   the other branch.

RoadSight has **2011 training instances**, so the one2one head sees ~2011 positive
anchors per epoch. COCO, where this design is validated, has ~860 k. That is the
mismatch, and it is a property of the dataset, not of the implementation.

**How to measure it.** `Detect.end2end` has a setter, so the same trained weights can be
scored through either head with no retraining — see the snippet in §6. Run both modes
back to back on one machine. In the 2026-08-13 sweep, switching to `one2many + NMS`
recovered mAP50 and recall on every variant except `x`, with the effect largest at
`n` and shrinking as capacity grew — the signature of an under-supervised head rather
than a defective one. The `one2one` column reproduced the original sweep to ±0.0005,
which is the check that validates the procedure.

**It is a trade, not a defect.** The same measurement gives postprocessing cost, where
the NMS-free path is several times cheaper and, unlike NMS, flat in model size. If the
paper's contribution is an edge-deployable junction detector, this is a result to report,
not to optimize away.

> Do not quote `speed/postprocess_ms` from a W&B export for this comparison. Those values
> come from separate runs under different thermal and loading conditions and are not
> mutually comparable — the 2026-08-13 export has `yolo11n` slower than `yolo11m`, which
> is backwards. Only back-to-back measurement on one machine is quotable.

### 2.3 `optimizer='auto'` can never select MuSGD on a dataset this size

YOLO26 is designed around the MuSGD optimizer. The 2026-08-13 sweep did not use it, and
could not have. From every run log in that sweep:

```
optimizer: 'optimizer=auto' found, ignoring 'lr0=0.01' and 'momentum=0.937' ...
optimizer: AdamW(lr=0.001429, momentum=0.9) with parameter groups ...
```

`BaseTrainer.build_optimizer` selects on a step count:

```python
name, lr, momentum = ("MuSGD", 0.01, 0.9) if iterations > 10000 else ("AdamW", lr_fit, 0.9)
```

and that count is **optimizer steps after gradient accumulation**, not forward passes:

```python
iterations = math.ceil(len(dataset) / max(batch_size, nbs)) * epochs
           = math.ceil(974 / max(16, 64)) * 100
           = 1600
```

1600 against a threshold of 10000. Reaching MuSGD would require **> 6400 training
images** at 100 epochs, or **625 epochs** at the current 974 — neither is in scope. On
RoadSight, `auto` is structurally incapable of selecting the optimizer YOLO26 was
designed for, and **no batch-size choice changes this**, because `max(batch, nbs)` pins
the divisor at 64 for any batch ≤ 64.

Naming MuSGD explicitly also activates a head learning-rate boost that `auto` skips.
`build_optimizer` matches `r"(?=.*23)(?=.*cv3)"` and gives those parameters `lr * 3`;
verified against `yolo26n.pt`, that regex selects **84 parameters — 42 in `cv3` and 42
in `one2one_cv3`**, i.e. both classification heads including the starved one2one branch
of §2.2. The recipe correction and the diagnosed weakness point at the same tensors.

This is a **configuration correction, not hyperparameter tuning**: it restores the
optimizer the architecture ships with, rather than searching for a better one.

### 2.4 Ruled out

Recorded so the paper does not have to re-litigate them.

| Hypothesis | Verdict | How it was tested |
|---|---|---|
| DFL removal hurts box quality | **No** | mAP50-95 / mAP50 ratio flat across both families (§2.1) |
| YOLO26 needs more capacity | **No** | the largest model in the sweep was beaten by the smallest |
| Early stopping truncated YOLO26 | **No** | `yolo26s` peaked at epoch 29 and ran to 49; `yolo26l` ran the full 100. They plateaued, they were not cut off |
| `close_mosaic` would recover it | **No** — it *hurts* here | on `yolo11n`, mean mAP50-95 over epochs 91–100 fell below epochs 80–90, and its best epoch was 89, immediately before mosaic turned off |

**Capacity does not help either family**, and this is the finding most worth stating
plainly: in the 2026-08-13 sweep the smallest model (2.59 M parameters) was the best
model, and the largest (58.8 M, 23× bigger) was worse. With 2011 training instances this
is the expected regime, and it is convenient — the paper's deployable model is also its
most accurate one. Re-check it after the re-run rather than assuming it holds.

The `close_mosaic` result also deserves a line. Turning mosaic off late is standard
practice and assumed beneficial; here it is measurably negative. The plausible reason is
that RoadSight's objects are large (median box area 3.1 % of frame, p90 15.1 %) and
mosaic's downscaling is doing useful work throughout.

## 3. Per-class structure

Aggregate mAP hides that one class is essentially solved and two are not. Across every
model in the 2026-08-13 sweep, `roundabout` sat near ceiling on mAP50 while
`t_intersection` and `x_intersection` sat far below it.

`roundabout` is at ceiling despite being the **rarest** class (265 of 2011 train
instances, 13 %), so this is not a class-imbalance effect — roundabouts are visually
distinctive from above, while T- and X-junctions differ only in the presence of a fourth
arm, exactly the distinction a 640 px downscale erodes. **Headline mAP differences
between models are dominated by the two junction classes**, so per-class AP must be
reported; `train.py` logs it per epoch and as an end-of-run table.

## 4. Corrections applied to `train.py`

### 4.1 MuSGD for YOLO26

```python
OPTIMIZER = {'yolo26': 'MuSGD'}   # v8/v11 predate MuSGD and stay on 'auto'
```

Rationale in §2.3. Measured on `yolo26n` over 100 epochs against the AdamW baseline, and
**the result needs careful wording**:

- **mAP50-95 was flat** (within ±0.001). The area under the precision–recall curve is
  unchanged — the detector is not finding more junctions.
- **Precision, recall and F1 improved substantially** at the reported operating point.

Ultralytics reports P/R/F1 at the max-F1 confidence, so this pattern means the
correction is fixing **confidence calibration, not detection quality**. A deployed
detector runs at one fixed threshold, so F1 at the best operating point is the number
that describes it in service, and by that measure the correction is worth having — it
brought `yolo26n` close to `yolo11n`. By mAP50-95, the metric the sweep ranks on, it
changed nothing and the family gap was untouched.

**Both statements are true. Report both, and do not let the F1 gain be read as closing
the gap.** The §2.2 architectural finding remains the dominant explanation.

Secondary observation: the MuSGD run used all 100 epochs where the AdamW baseline
early-stopped at 70, so patience never triggered. Whether more epochs extend the trend is
untested.

### 4.2 CUDA OOM failsafe — two layers, and why the outer one is needed

Ultralytics **already** halves the batch on OOM, inside `_do_train`. It is guarded:

```python
if epoch > self.start_epoch or self._oom_retries >= 3 or RANK != -1:
    raise  # only auto-reduce during first epoch on single GPU, max 3 retries
```

First epoch, single GPU, three tries. `yolo11l` at batch 16 fell outside it on the first
condition: it *survived* epoch 1, then died in `backward()` on **epoch 2**, needing
another 34 MiB of a 10.56 GiB budget, and the guard re-raised.

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 34.00 MiB.
GPU 0 has a total capacity of 10.56 GiB of which 60.19 MiB is free.
```

`train()` therefore wraps the whole run and retries at half batch, down to
`MIN_BATCH = 4`. It covers the epoch-2-and-later gap and only that gap — when the inner
layer fires, the outer one never sees an exception.

**Detecting OOM is harder than it looks, and RT-DETR proved it.** Once the allocator is
starved, the failure surfaces from whichever library allocated next, under that library's
own exception type and a message that never contains the words "out of memory". Exhausting
`rtdetr-l` produced:

```
RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`
```

An `_is_oom()` that tests `isinstance(e, torch.OutOfMemoryError) or 'out of memory' in str(e)`
returns **False** for that and re-raises a memory error as fatal. Ultralytics' inner layer
has the same shape of gap — it recognises `CUDNN_STATUS_INTERNAL_ERROR` and
`unable to find an engine`, but not the cuBLAS spelling. `_is_oom()` now matches all four
signatures plus the typed exception; torch 2.8 also raises `torch.AcceleratorError` for
some of these, which the string test catches.

Both layers were confirmed on hardware:

- `yolo11x` at batch 16 OOM'd during **epoch 1**. The inner layer caught it, dropped to
  8, and training completed. The outer layer recorded a single attempt and never fired.
- `yolo11l` at batch 16 with validation disabled completed without OOM at all, which
  says the failure is marginal and the validator's memory is part of what tips it over.
  Any reproduction of the original failure must keep `val=True`.
- `rtdetr-l` at batch 16 OOM'd in epoch 1, the inner layer dropped it to 8, and training
  completed at 640 px with `mosaic=0.0` (§4.5).

A non-OOM exception propagates on the first attempt rather than being retried, and the
`__main__` loop continues to the next model on any failure, so one broken variant cannot
cost an overnight sweep of 15 runs.

Note that `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` was already set and did not
prevent the original failure; the shortfall is real, not fragmentation.

**Provenance consequence — this one matters for the paper.** The inner layer rewrites
`self.args.batch` in place and restarts the epoch loop *without* changing the W&B run
name, and `_log_config` has already run by then. A run named `…-training-16` may
therefore have trained at batch 8. `_log_finals` now records `trainer.batch_size` as
`batch_actual` in both the run config and summary. **Read `batch_actual`, not the run
name, when tabulating results.**

### 4.3 Four families in one sweep

```python
FAMILIES = {
    'yolo26': ('yolo26{v}', ['n', 's', 'm', 'l', 'x'], YOLO),
    'yolo11': ('yolo11{v}', ['n', 's', 'm', 'l', 'x'], YOLO),
    'yolov8': ('yolov8{v}', ['n', 's', 'm', 'l', 'x'], YOLO),
    'rtdetr': ('rtdetr-{v}', ['l', 'x'], RTDETR),
}
```

17 runs. Each entry carries a stem template, the variants that ship pretrained, and the
wrapper class, because RT-DETR breaks all three assumptions the YOLO families share: it
hyphenates its stem (`rtdetr-l.pt`), it ships only `l`/`x`, and it needs `RTDETRTrainer`.
**`YOLO('rtdetr-l.pt')` loads the weights but hands them `DetectionTrainer`** — it does not
error, it silently trains a DETR with the wrong loss. W&B `group` is the family, so curves
overlay per variant.

### 4.4 The §2.2 ablation is now logged automatically

`_log_one2many()` re-validates each finished end-to-end model through its one2many head
and logs `final/one2many/*`. It is a no-op on v8/v11 (verified: `end2end` is `False` for
`yolo11n.pt`, `True` for `yolo26n.pt`), and it restores `end2end = True` afterwards so
nothing downstream sees a mutated model. The NMS-free cost is therefore reproduced on
every future sweep rather than being a one-off measurement.

### 4.5 RT-DETR trains at 1280 px unless you stop it

**This is the finding to check before quoting any RT-DETR number.** Ultralytics'
`RTDETRDataset.build_transforms` builds its pipeline with `stretch=True`:

```python
transforms = v8_transforms(self, self.imgsz, hyp, stretch=True)
```

and in `v8_transforms` that flag removes the resize back to `imgsz`:

```python
mosaic = Mosaic(dataset, imgsz=imgsz, p=hyp.mosaic)      # emits a 2 x imgsz canvas
affine = RandomPerspective(..., size=(imgsz, imgsz) if not stretch else None)
```

With `stretch=True` the mosaic's **2 × imgsz canvas is never scaled back down**, so
`imgsz=640` trains at **1280 × 1280** — four times the pixels. The YOLO families, which
pass `stretch=False`, train at 640. Consequences, all measured on the 11 GB card:

| Configuration | Reported `Size` | Outcome |
|---|---|---|
| `rtdetr-l`, mosaic default | 1280 | OOM at batch 16, 8, 4 **and 2** |
| `rtdetr-l`, `mosaic=0.0` | 640 | trains; 6.65 GB peak at batch 8 |

So `OVERRIDES['rtdetr'] = {'mosaic': 0.0}`. Three reasons, in order of importance:

1. **Comparability.** A 1280 px RT-DETR against 640 px YOLO is not a controlled
   comparison, and resolution would be a bigger effect than architecture.
2. **Feasibility.** It does not fit on this GPU at any batch size otherwise.
3. **`close_mosaic` would change the training resolution 10 epochs from the end**,
   dropping 1280 → 640 in a single step. That is pathological regardless of memory.

**The cost is real and must be stated:** RT-DETR is now the only family trained without
mosaic, so the sweep controls resolution at the price of an augmentation asymmetry. There
is no setting that controls both — that is a property of the upstream implementation, not
a choice made here. Say so in the paper rather than presenting RT-DETR as recipe-identical.

Two further notes. The `RTDETRTrainer` docstring warns that **AMP "can lead to NaN outputs
and may produce errors during bipartite graph matching"** and that `deterministic=True` is
unsupported because `F.grid_sample` has no deterministic kernel; neither appears in the
public docs. AMP is left on for consistency and produced no NaN over the runs to date, but
it is the first thing to suspect if an RT-DETR run diverges. And `max_det` caps returned
predictions but does not raise the decoder's query count — irrelevant here at ~2 objects
per image, but it would bite on dense scenes.

## 5. Known limitations

1. **Single seed, no repeats.** Every number is n=1. Small gaps between adjacent variants
   are inside run-to-run noise for a 218-image validation set and must not be
   interpreted. Establish the noise floor before quoting any difference; only the
   family-level gap was safely above it in the 2026-08-13 sweep.
2. **Validation split, not test.** Sweep numbers are `valid`, used for model selection.
   The test split must be scored once, at the end, for the chosen model only.
3. **`yolo11l` and `yolo11x` had no baseline** in the 2026-08-13 sweep. They will train
   at a reduced batch, which is a confound — see the `batch_actual` note in §4.2.
4. **The MuSGD correction is one variant, and it does not close the gap.** §2.3 is argued
   from source and measured on `yolo26n` only. It has not been swept across s/m/l/x. Do
   not extrapolate the F1 improvement to other variants, or to mAP.
5. **`optimizer='auto'` is itself a confound in the 2026-08-13 sweep.** YOLO11 and YOLO26
   both ran on AdamW, which is fair between them, but it is not either architecture's
   reference recipe. State the optimizer explicitly in the paper.
6. **Findings in §2 were established on the 2026-08-13 sweep.** The mechanisms are read
   from source and will hold, but the magnitudes must be re-derived from the re-run.

## 6. Reproducing

```bash
# Full sweep: 3 families x 5 variants, with OOM backoff
python codebase/train.py

# The §2.2 end-to-end ablation on an already-trained YOLO26 checkpoint
python - <<'PY'
from ultralytics import YOLO
m = YOLO('codebase/run/baseline/yolo26n/yolo26n/weights/best.pt')
for e2e in (True, False):
    m.model.model[-1].end2end = e2e          # one2one (as shipped) vs one2many + NMS
    r = m.val(data='codebase/data/data.yaml', split='val', device=0)
    print(e2e, r.box.map50, r.box.map, r.box.mp, r.box.mr, r.speed['postprocess'])
PY

# The §2.1 localization check, from any results.csv
python -c "
import pandas as pd, sys
d = pd.read_csv(sys.argv[1]); d.columns = [c.strip() for c in d.columns]
i = d['metrics/mAP50-95(B)'].idxmax()
print('mAP50-95/mAP50 =', d['metrics/mAP50-95(B)'][i] / d['metrics/mAP50(B)'][i])
" codebase/run/baseline/yolo26n/yolo26n/results.csv
```

To restrict the sweep, edit `FAMILIES` / `VARIANTS` at the top of `train.py`.

## 7. References

| # | Reference | Tier |
|---|---|---|
| 1 | Wang, A., Chen, H., Liu, L., Chen, K., Lin, Z., Han, J., & Ding, G. (2024). YOLOv10: Real-Time End-to-End Object Detection. *NeurIPS 2024*. arXiv:2405.14458 | Peer-reviewed |
| 2 | Feng, C., Zhong, Y., Gao, Y., Scott, M. R., & Huang, W. (2021). TOOD: Task-aligned One-stage Object Detection. *ICCV 2021*. | Peer-reviewed |
| 3 | Li, X., Wang, W., Wu, L., Chen, S., Hu, X., Li, J., Tang, J., & Yang, J. (2020). Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection. *NeurIPS 2020*. | Peer-reviewed |
| 4 | Khanam, R., & Hussain, M. (2024). YOLOv11: An Overview of the Key Architectural Enhancements. arXiv:2410.17725 | **Preprint** |
| 5 | Ultralytics. YOLO26 model documentation. https://docs.ultralytics.com/models/yolo26 | **Vendor documentation — not peer-reviewed** |
| 6 | Jordan, K., et al. (2024). Muon: an optimizer for the hidden layers of neural networks. | **Blog/preprint — verify before citing** |

**How each is used.** [1] is the origin of the dual one2many / one2one assignment and the
detached one2one head that §2.2 measures; it is the correct citation for the NMS-free
mechanism, since YOLO26 inherits rather than introduces it. [2] is the task-aligned
assigner whose `topk` parameter is the density difference in §2.2. [3] is DFL, which §2.1
shows YOLO26's `reg_max: 1` removes at no measured cost here. [4] describes the YOLO11
architecture. [5] is the only source for YOLO26's design intent, including MuSGD — there
is no peer-reviewed YOLO26 paper, so §2.3's claim about the intended optimizer rests on
vendor documentation plus the Ultralytics source, and should be worded as such. [6]
underlies MuSGD's Muon component; **confirm the exact citation before it goes in a
bibliography.**

> Every mechanism in §2 is verifiable from `ultralytics 8.4.60` source. If the Ultralytics
> version changes, re-check §2.3 and §4.2 first — the 10000-step threshold, the `cv3`
> regex, and the first-epoch-only OOM guard are implementation details, not documented
> API.
