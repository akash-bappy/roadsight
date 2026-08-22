# Model selection for edge deployment — YOLO26n

**Decision: `yolo26n`, evaluated through the one2many (NMS) head.**
Alternative if only Jetson-class hardware is targeted and accuracy is prioritised: `yolo11s`.

> **Reading the numbers here against Weights & Biases.** W&B reports **best-epoch
> metrics on the `val` split through the NMS-free one2one head**, because that is what
> Ultralytics validates during training. This document reports the **`test` split through
> the NMS head**. Both are correct measurements of different things and are not
> interchangeable. For `yolo26n` the four combinations are .7560 / .7714 / .7780 / .7993
> mAP<sub>50</sub> (val-o2o, val-o2m, test-o2o, test-o2m); the W&B figure is the first,
> this document quotes the last. Verified by re-validating the checkpoint directly.

Source of record: `run/recipe/*/eval.json`, produced by `python train.py` on 2026-08-22
(all 17 runs completed; one caveat in [§7](#7-run-integrity)). All accuracy figures are the
**held-out test split** (229 images, 467 instances), which no part of training or
checkpoint selection observed. Latency is measured on an RTX 2080 Ti at a uniform
evaluation batch of 16.

---

## 1. The result in one table

All seventeen configurations, ranked by test mAP<sub>50:95</sub>. `e2e` is inference **plus**
postprocessing, because the three families occupy three different postprocessing regimes
and inference time alone is not comparable across them.

| model | head | mAP<sub>50</sub> | mAP<sub>50:95</sub> | P | R | GFLOPs | e2e (ms) |
|---|---|---|---|---|---|---|---|
| rtdetr-l | set pred. | .7843 | **.4565** | .814 | .760 | 108.0 | 13.08 |
| **yolo26n** | **NMS** | **.7993** | **.4523** | **.829** | **.764** | **5.8** | **1.68** |
| yolo26l | NMS | .7848 | .4520 | .837 | .762 | 93.1 | 8.10 |
| yolo26m | NMS | .7691 | .4463 | .822 | .743 | 74.7 | 6.44 |
| yolo11s | NMS | .7694 | .4453 | .850 | .701 | 21.6 | 2.80 |
| rtdetr-x | set pred. | .7619 | .4442 | .821 | .729 | 232.3 | 21.42 |
| yolo26s | NMS | .7751 | .4420 | .817 | .742 | 22.5 | 2.94 |
| yolo26x | NMS | .7426 | .4419 | .890 | .722 | 208.5 | 15.51 |
| yolo11m | NMS | .7568 | .4394 | .804 | .729 | 68.2 | 6.59 |
| yolov8s | NMS | .7519 | .4362 | .858 | .689 | 28.6 | 2.89 |
| yolov8l | NMS | .7507 | .4332 | .804 | .711 | 165.4 | 9.29 |
| yolov8m | NMS | .7666 | .4297 | .808 | .718 | 79.1 | 5.98 |
| yolov8n | NMS | .7549 | .4238 | .818 | .683 | 8.2 | 1.78 |
| yolo11x | NMS | .7375 | .4225 | .818 | .683 | 195.5 | 15.68 |
| yolo11l | NMS | .7452 | .4156 | .801 | .718 | 87.3 | 8.22 |
| yolov8x | NMS | .7314 | .4081 | .769 | .718 | 258.1 | 13.67 |
| yolo11n | NMS | .7307 | .4033 | .745 | .696 | 6.4 | 1.79 |

**On this split `yolo26n` has the highest mAP<sub>50</sub> of all seventeen
configurations**, and is 0.0042 mAP<sub>50:95</sub> behind the leader while using **18.7×
fewer FLOPs, 13.1× fewer parameters, and 7.8× less time**.

**That accuracy ranking is not trustworthy, and the efficiency ratio is.** Across the 17
runs the validation→test change in mAP<sub>50</sub> has standard deviation **0.032** and
range 0.109; 14 of 17 models move by two or more rank positions, and the val top-3
(yolo11x, rtdetr-l, yolo11l) shares only one member with the test top-3 (yolo26n, yolo26l,
rtdetr-l). `yolo26n` specifically gains +0.0345 mAP<sub>50:95</sub> from val to test, so
part of its test-split lead is split luck. Every accuracy comparison below is therefore
made on the **pooled** (val+test)/2 figure, and the case for `yolo26n` rests on the
18.7× arithmetic ratio, which no plausible noise band touches.

## 2. Pareto analysis

Selecting on accuracy alone would be the wrong criterion for a model that has to run on a
Raspberry Pi 5 or a Jetson Orin Nano; the binding constraint there is latency under a
fixed power and memory budget. Treating this as a two-objective problem (minimise e2e
latency, maximise mAP<sub>50:95</sub>) leaves **only two non-dominated configurations out
of seventeen**:

| | e2e (ms) | mAP<sub>50:95</sub> | mAP<sub>50</sub> | GFLOPs | params |
|---|---|---|---|---|---|
| **yolo26n** | 1.68 | .4523 | .7993 | 5.78 | 2.50 M |
| rtdetr-l | 13.08 | .4565 | .7843 | 108.00 | 32.81 M |

Fifteen of seventeen are dominated — some other configuration is both faster and more
accurate. The entire decision is therefore between these two, and it reduces to a single
question: **is +0.0042 mAP<sub>50:95</sub> worth 11.4 ms and 102 GFLOPs?**

For an edge deployment it plainly is not, and the trade is worse than that number
suggests, because RT-DETR-l does not win the exchange cleanly:

| test metric | yolo26n | rtdetr-l | winner |
|---|---|---|---|
| mAP<sub>50</sub> | **.7993** | .7843 | yolo26n **+.0150** |
| mAP<sub>50:95</sub> | .4523 | **.4565** | rtdetr-l +.0042 |
| Precision | **.829** | .814 | yolo26n |
| Recall | **.764** | .760 | yolo26n |
| roundabout mAP<sub>50</sub> | .995 | .995 | tie |
| t_intersection mAP<sub>50</sub> | **.652** | .604 | yolo26n **+.048** |
| x_intersection mAP<sub>50</sub> | .750 | **.754** | rtdetr-l +.004 |

RT-DETR-l's advantage is confined to mAP<sub>50:95</sub> — i.e. to localisation tightness at
high IoU thresholds — while `yolo26n` is ahead on detection rate, on both precision and
recall, and on the harder of the two junction classes. This reverses the earlier
defaults-recipe finding, where RT-DETR-l led on both junction classes.

## 3. Why the NMS head

`yolo26n` is reported through its **one2many** head (`end2end=False`), not the NMS-free
one2one head it ships with. YOLO26 trains both — a one-to-many branch for recall and a
one-to-one branch for NMS-free inference — which is the dual-assignment scheme introduced
by YOLOv10 [1]. `Detect.end2end` has a setter, so both are reachable from a single
training run.

Measured on this checkpoint:

| head | mAP<sub>50</sub> | mAP<sub>50:95</sub> | P | R | inference | postprocess | **e2e** |
|---|---|---|---|---|---|---|---|
| one2one (NMS-free) | .7780 | .4289 | .814 | .740 | 1.79 ms | 0.11 ms | 1.90 ms |
| **one2many (NMS)** | **.7993** | **.4523** | **.829** | **.764** | 1.09 ms | 0.59 ms | **1.68 ms** |

The NMS head is better on **every accuracy metric** for this checkpoint (+.0213
mAP<sub>50</sub>, +.0234 mAP<sub>50:95</sub>). Across all five YOLO26 scales and both
splits it wins **10 of 10 comparisons on mAP<sub>50</sub>** (+0.002 to +0.021) and **9 of
10 on mAP<sub>50:95</sub>** (up to +0.023; the exception is yolo26m on val at −0.0027).
So it is a consistent property of this dataset, not a single lucky checkpoint. It is also
acknowledged upstream as a deliberate accuracy/speed trade rather than a defect.

**The latency cost of NMS is not resolvable at this operating point, in either
direction.** NMS-free inference moves the top-300 selection *inside* the forward pass, so
the one2one head's cost appears as inference rather than postprocessing. Two independent
measurements of the same checkpoint disagreed on the sign: one gave one2one 1.90 ms vs
one2many 1.68 ms, the other one2one 1.31 ms vs one2many 1.54 ms. The difference is
**within measurement noise on a workstation GPU**, so the accuracy difference decides.
Do not repeat the earlier claim that the NMS head is faster — it does not replicate. NMS
is data-dependent and CPU-bound, so it is expected to matter *more* on an ARM target;
that is a question for the on-device benchmark, not for this table.

## 3b. Restricting to n / s / m, ranked on both splits

The l and x scales are excluded: they cost 4–40× the arithmetic of the nano scale and,
as §4 shows, are never their family's most accurate. Ranking the nine remaining
configurations on pooled mAP<sub>50:95</sub>:

| rank | model | pooled | val | test | GFLOPs | e2e (ms) |
|---|---|---|---|---|---|---|
| 1 | yolo11s | **.4425** | .4396 | .4453 | 21.6 | 2.81 |
| 2 | yolo26s | .4353 | .4286 | .4420 | 22.5 | 3.02 |
| 3 | **yolo26n** | .4351 | .4178 | .4523 | **5.8** | **1.54** |
| 4 | yolo11m | .4318 | .4241 | .4394 | 68.2 | 6.46 |
| 5 | yolov8m | .4258 | .4220 | .4297 | 79.1 | 5.88 |
| 6 | yolo26m | .4256 | .4048 | .4463 | 74.7 | 6.39 |
| 7 | yolov8s | .4246 | .4129 | .4362 | 28.6 | 2.84 |
| 8 | yolov8n | .4224 | .4210 | .4238 | 8.2 | 1.63 |
| 9 | yolo11n | .4114 | .4194 | .4033 | 6.4 | 1.65 |

Two configurations are non-dominated: **yolo11s** (most accurate) and **yolo26n**
(fastest). Everything else is beaten by one of them on both axes.

`yolo26n` **matches `yolo26s` to within 0.0002 pooled mAP<sub>50:95</sub> on a quarter of
the arithmetic**, and trails `yolo11s` by 0.0074 at 3.7× fewer GFLOPs and 55% of the
latency. Since 0.0074 is a quarter of the 0.032 split-to-split standard deviation, the
accuracy difference between them is not resolvable from this data; the efficiency
difference is.

## 3c. Can the target boards actually run it?

Published Ultralytics device benchmarks for **YOLO26n**, TensorRT, 640 px:

| device | FP32 | FP16 | INT8 | FP16 FPS |
|---|---|---|---|---|
| Orin Nano Super | 7.53 ms | 4.57 ms | 3.80 ms | ~219 |
| Orin NX 16 GB | 7.01 ms | 4.13 ms | 3.49 ms | ~242 |
| AGX Orin 64 GB | 4.18 ms | 2.62 ms | 2.30 ms | ~382 |

Even FP32 on the slowest Orin is ~4× inside the 33 ms budget of a 30 FPS pipeline, so
**real-time on Jetson is comfortable and not the binding constraint** — the residual
budget could absorb `yolo11s` or a larger input size.

**The Raspberry Pi 5 cannot.** The fastest published format there for YOLO26n is NCNN at
**67.0 ms ≈ 15 FPS**, and the same source states larger scales are impractical on that
board. Real-time at 640×640 is therefore **not attainable on a Pi 5 with any variant
considered here**; a Pi deployment needs reduced input resolution or a relaxed frame-rate
target. This is the strongest argument for the smallest model: on the board where the
budget actually binds, only the nano scale is even close.

**Caveat:** published Jetson tables cover **only the nano scale** — there are no YOLO26s
or YOLO26m rows for any device. The s/m on-device latencies are unmeasured, which is
precisely what `bench.py` is for. Do not quote scaled estimates as measurements.

## 4. Why not a larger model

Accuracy does not increase monotonically with capacity on this dataset. Within YOLO26 the
**nano variant is the most accurate of all five scales on both metrics** — mAP<sub>50</sub>
.7993 against .7751/.7691/.7848/.7426 for s/m/l/x, and mAP<sub>50:95</sub> .4523 against
.4420/.4463/.4520/.4419. Across the whole sweep the extra-large variant is **never its
family's most accurate** — .4081 vs .4362 best (YOLOv8), .4225 vs .4453 (YOLO11), .4419 vs
.4523 (YOLO26), .4442 vs .4565 (RT-DETR). With 977 training images this is the expected
regime: large detectors have enough capacity to fit the training split and the selection
split, and the survey literature on limited-data training identifies exactly this
variance-driven overfitting as the failure mode augmentation is meant to counter [2].

For deployment this is a fortunate alignment — the accuracy-optimal choice is also the
cheapest — but it should be read as a statement about **this dataset's size**, not about
the architectures in general.

## 5. Training recipe

Both changes from Ultralytics' defaults are dataset-motivated and were applied **uniformly
to all four families**, so the comparison remains controlled:

- **`mosaic: 0.5`** (from 1.0). Ultralytics' YOLO26 training-recipe guide directs that for
  custom datasets under 1,000 images augmentation strength be reduced to `mosaic=0.5`,
  `mixup=0.0`, `copy_paste=0.0`. RoadSight's train split is 977 images. Mosaic composes
  four images into one training sample, which increases context diversity and effective
  batch statistics [3]; at full strength on a small, visually homogeneous aerial corpus it
  appears to over-perturb.
- **`close_mosaic: 0`** (from 10). Measured negative here: in the defaults arm `yolo26s`
  averaged .4110 mAP<sub>50:95</sub> over epochs 81–90 against .4027 over 91–100, with its
  best epoch at 89 — immediately before mosaic switches off at 91. This **disagrees with
  the published YOLO26 recipe**, which uses `close_mosaic=10` at every scale, and is
  reported as a RoadSight finding rather than a correction to upstream.

**The recipe is uniform in setting but not in effect**, and this must be stated rather than
buried. Mean change in test mAP<sub>50:95</sub> against the defaults arm:

| family | mean Δ mAP<sub>50:95</sub> |
|---|---|
| yolo26 | **+0.0079** |
| yolov8 | −0.0093 |
| yolo11 | −0.0088 |
| rtdetr-l | −0.0013 |
| rtdetr-x | +0.0847 † |

Reducing augmentation helped YOLO26 and mildly hurt YOLOv8/YOLO11.

† `rtdetr-x` is not evidence for the recipe. `mosaic` is pinned at 0.0 for RT-DETR in both
arms, so the only shared change it received was `close_mosaic`, which is already a no-op
without mosaic. Its +0.0847 is run-to-run variance on a configuration whose checkpoint
selection was broken in this arm (§7) and which scored worst of all seventeen in the
previous one. Read it as noise, not effect. A differential response
to a uniformly applied setting is a legitimate finding — the alternative, tuning
augmentation per family, would have made the comparison uncontrolled — but a reader is
entitled to know that the recipe favoured the winner. An honest framing of the headline is
therefore: *under a small-dataset augmentation recipe applied uniformly, YOLO26n leads*.

Two further asymmetries carry over and belong in the paper:

- **RT-DETR trains without mosaic at all.** `RTDETRDataset.build_transforms` calls
  `v8_transforms(stretch=True)`, leaving `RandomPerspective(size=None)`, so the 2×-imgsz
  mosaic canvas is never scaled back and training silently runs at 1280 — four times the
  pixels, and OOM on an 11 GB card at every batch down to 2. `mosaic=0.0` is required to
  make it trainable. No setting fixes one without the other.
- **RT-DETR never letterboxes.** `RTDETRDataset.load_image` hardcodes `rect_mode=False`
  and its validation `build_transforms` has the LetterBox line commented out, so images are
  anisotropically resized to square. All 1416 images are 960×640, so from one `imgsz=640`
  RT-DETR sees object area 0.667 against 0.444 for the YOLO families — **1.5× the object
  pixels, at train and val**. This works in RT-DETR's favour, so it does not threaten the
  conclusion; it strengthens it.

## 6. Deployment path

`yolo26n` at 2.50 M parameters and 5.78 GFLOPs is the smallest configuration evaluated,
which matters beyond raw speed: it determines whether the model fits the memory and
thermal envelope of the target board at all. The chosen head also shapes the export
toolchain, since NMS must be expressed as a graph operation or plugin for TensorRT, NCNN,
TFLite, or OpenVINO. Deployment-side work — INT8/FP16 quantization [4], and per-format
benchmarking on Orin Nano and Raspberry Pi 5 [5] — is handled by `bench.py` and reported
separately. **The workstation latencies in this document do not substitute for on-device
measurement** and should not be quoted as edge numbers.

## 7. Run integrity

All seventeen runs completed 100 epochs. One needs a caveat:

**`rtdetr-x` had a broken validation pass, not a broken model.** From epoch 3 onward its
`results.csv` records `nan` for `val/giou_loss`, `val/cls_loss`, and `val/l1_loss`, and
0.0 for precision, recall, mAP<sub>50</sub>, and mAP<sub>50:95</sub> — for 97 consecutive
epochs. Its *training* losses fell normally throughout (`train/giou_loss` 1.158 → 0.328,
`train/cls_loss` 3.182 → 0.380), and re-scoring the saved checkpoint on the test split
gives **.7619 / .4442**, a perfectly reasonable result. So the optimisation was healthy
and only the in-training validation was corrupted.

The consequence is confined but real: Ultralytics selects `best.pt` by argmax of
validation fitness, and with fitness identically zero from epoch 3 that selection was
effectively arbitrary — `verify.json` records `best_epoch: 27`. **`rtdetr-x`'s checkpoint
is therefore not comparable to the other sixteen**, which were selected normally. Its row
is reported for completeness and excluded from any claim that depends on checkpoint
quality. It is dominated on the Pareto front either way, so it does not affect the
decision. Do not describe this run as a divergence or as poor RT-DETR-x performance.

## 8. Threats to validity

1. **n = 1.** Every number is a single training run. Re-scoring the previous sweep's
   checkpoints on both splits gave a validation→test change with standard deviation
   **0.027 mAP<sub>50</sub>** across 17 models, and `rtdetr-x` moved +0.0847
   mAP<sub>50:95</sub> between arms on a change that should have been a no-op for it (§5),
   which is an independent indication that run-to-run spread here is large. Both margins that decide this document —
   yolo26n's +.0150 mAP<sub>50</sub> lead and RT-DETR-l's +.0042 mAP<sub>50:95</sub> lead —
   are **inside that spread**. The Pareto argument does not depend on them (the FLOP and
   latency ratios are 18.7× and 7.8×), but no accuracy *ranking* between these two is
   established by this data. Repeated seeds or k-fold cross-validation are required before
   claiming one is more accurate than the other.
2. **The recipe favoured the winner**, quantified in §5.
3. **Latency is workstation-side**, at batch 16 on an RTX 2080 Ti. Relative ordering may
   not transfer to ARM, and is least reliable for the NMS-based configurations, whose
   postprocessing is CPU-bound and scales with detection count.
4. **`best.pt` is selected on validation mAP<sub>50:95</sub>**, so validation figures are a
   selection statistic; only the test figures quoted here are held out.

---

## 9. Device benchmark sources

Ultralytics device guides, fetched 2026-08-22:
<https://docs.ultralytics.com/guides/nvidia-jetson> and
<https://docs.ultralytics.com/guides/raspberry-pi>. Vendor documentation, not
peer-reviewed; cited for measured device latencies only. Jetson figures are TensorRT at
640 px (AGX Thor JetPack 7.2 / TensorRT 11.0; AGX Orin 64GB TensorRT 11.0; Orin Nano Super
JetPack 6.1; Orin NX 16GB JetPack 6.0). Pi 5 figures are FP32 at 640 px.

## References

Independently verified against the publisher or arXiv record on 2026-08-22; the URL listed
is the one checked.

[1] A. Wang, H. Chen, L. Liu, K. Chen, Z. Lin, J. Han, and G. Ding. "YOLOv10: Real-Time
End-to-End Object Detection." *Advances in Neural Information Processing Systems 37
(NeurIPS 2024)*, Main Conference Track. doi:10.52202/079017-3429.
<https://proceedings.neurips.cc/paper_files/paper/2024/hash/c34ddd05eb089991f06f3c5dc36836e0-Abstract-Conference.html>
— *Introduces consistent dual assignments (one-to-many for recall, one-to-one for NMS-free
inference), the scheme YOLO26's two heads implement.*

[2] C. Shorten and T. M. Khoshgoftaar. "A survey on Image Data Augmentation for Deep
Learning." *Journal of Big Data*, vol. 6, article 60, 2019.
doi:10.1186/s40537-019-0197-0. <https://link.springer.com/article/10.1186/s40537-019-0197-0>
— *Peer-reviewed survey of augmentation as the data-space response to limited training
data and high-variance overfitting.*

[3] A. Bochkovskiy, C.-Y. Wang, and H.-Y. M. Liao. "YOLOv4: Optimal Speed and Accuracy of
Object Detection." arXiv:2004.10934, 2020. <https://arxiv.org/abs/2004.10934>
— *Origin of mosaic augmentation. Note: arXiv preprint, not peer-reviewed; cited only for
the definition of the augmentation.*

[4] B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, and D. Kalenichenko.
"Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only
Inference." *CVPR 2018*. — *Already in `paper/main.bib` as
`jacob2017quantizationtrainingneuralnetworks`; not re-verified here.*

[5] E. Jeong, J. Kim, and S. Ha. "TensorRT-Based Framework and Optimization Methodology for
Deep Learning Inference on Jetson Boards." *ACM Transactions on Embedded Computing
Systems*, 2022. doi:10.1145/3508391. — *Already in `paper/main.bib` as `10.1145/3508391`;
not re-verified here.*

[6] Y. Zhao, W. Lv, S. Xu, J. Wei, G. Wang, Q. Dang, Y. Liu, and J. Chen. "DETRs Beat YOLOs
on Real-Time Object Detection." *CVPR 2024*, pp. 16965–16974.
doi:10.1109/CVPR52733.2024.01605. — *Already in `paper/main.bib` as `zhao2024rtdetr`; not
re-verified here.*

**Not cited, and why.** Two claims in this document rest on our own measurements alone and
should be presented as such rather than dressed in a citation: (a) that reduced mosaic
strength benefits YOLO26 specifically on sub-1000-image datasets, and (b) that the NMS and
NMS-free heads are latency-equivalent at this operating point. A literature search for
supporting work on NMS cost measured on embedded hardware, and on hyperparameter transfer
across model scale, did not complete and should be repeated before submission.
