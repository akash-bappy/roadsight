# Frontier Model Selection for Fine-Tuning

**Decision date:** 2026-09-05  
**Decision:** Fine-tune **YOLO26n with the one-to-many (NMS) head** (`yolo26n.pt`, `end2end: false`) as the single RoadSight frontier model. Retain its one-to-one, NMS-free head as a post-tuning deployment fallback, rather than allocating the fine-tuning budget to a second architecture.

## Decision in one sentence

For this real-time edge use case, YOLO26n (NMS) is the strongest fine-tuning candidate because it is on the measured accuracy--latency Pareto frontier, achieves 0.4330 test mAP50--95 at 0.612 ms total workstation latency, and is only 0.0323 mAP50--95 behind the best-scoring RT-DETR-L while requiring 7.69x less measured latency, 18.7x fewer GFLOPs, and 13.1x fewer parameters.

This is a **selection for fine-tuning**, not a claim that the displayed workstation latency is the final on-device latency. The corresponding TensorRT engines must still be built and measured on the intended edge device.

## RoadSight evidence

All figures below are from the same held-out RoadSight test sweep in [the aggregated benchmark results](baseline_results.json). “Total latency” is the measured workstation end-to-end latency (inference plus postprocess), so it is useful for ranking the candidates consistently but is not a substitute for a target-device benchmark.

| Measured Pareto model | Head | mAP50--95 | Total latency (ms) | GFLOPs | Parameters (M) | Trade-off relative to YOLO26n (NMS) |
|---|---:|---:|---:|---:|---:|---|
| YOLO26n | NMS-free (one-to-one) | 0.4299 | 0.454 | 5.78 | 2.50 | 0.0031 lower AP; 26% lower latency |
| **YOLO26n** | **NMS (one-to-many)** | **0.4330** | **0.612** | **5.78** | **2.50** | **Recommended fine-tuning point** |
| YOLO26s | NMS (one-to-many) | 0.4372 | 1.023 | 22.51 | 9.95 | +0.0042 AP; 1.67x latency; 3.89x GFLOPs |
| YOLO26x | NMS (one-to-many) | 0.4475 | 4.645 | 208.54 | 58.82 | +0.0145 AP; 7.59x latency; 36.08x GFLOPs |
| RT-DETR-L | Default | 0.4653 | 4.706 | 108.00 | 32.81 | +0.0323 AP; 7.69x latency; 18.69x GFLOPs |

The table contains every non-dominated point from the completed sweep: no listed model is both slower and less accurate than another listed point. The full selection calculation and the complete candidate table are in [the local selection record](../model_selection.md).

### Why YOLO26n (NMS) is the best use of one fine-tuning budget

- It is the smallest accuracy-oriented point on the measured frontier. At 2.50 M parameters and 5.78 GFLOPs, it leaves the most headroom for an edge runtime, camera pipeline, thermal limit, and future input-resolution changes.
- It preserves 93.1% of RT-DETR-L's mAP50--95 score (0.4330 versus 0.4653), while the absolute gap is 0.0323. Whether that gap matters should be established after tuning, using class-wise and safety-critical error analysis—not assumed from aggregate AP alone.
- Moving to YOLO26s buys only 0.0042 mAP50--95 before tuning, but increases measured latency by 67% and compute by 289%. Moving to YOLO26x or RT-DETR-L consumes roughly 7.6--7.7x the measured latency. Those are poor first bets when only one model can be fine-tuned.
- The NMS head is the accuracy-oriented YOLO26 configuration. Ultralytics documents the one-to-many head as the choice when accuracy is the priority, while the one-to-one head trades a small amount of AP for simpler, faster end-to-end deployment ([YOLO26 documentation](https://github.com/ultralytics/ultralytics/blob/main/docs/en/models/yolo26.md); [end-to-end detection guide](https://docs.ultralytics.com/guides/end2end-detection/)). The project data show the same direction: NMS gains 0.0031 mAP50--95 over NMS-free on YOLO26n.

## NMS versus NMS-free: use both heads, but tune one model

Fine-tuning YOLO26n does not require committing to only one inference head. The proposed order is:

1. Fine-tune `yolo26n.pt` with the one-to-many/NMS configuration as the primary accuracy objective (`end2end: false` in the current tuning configuration).
2. At the final checkpoint, evaluate both YOLO26n heads under the same data split, confidence thresholds, export format, and target runtime.
3. Deploy the NMS head if it meets the real-time budget. If post-processing or export constraints cause it to miss that budget, deploy the NMS-free head if its small AP loss is acceptable.

This preserves the accuracy-first learning signal while keeping the lower-latency NMS-free route available. The design is consistent with the published NMS-free rationale: removing NMS simplifies the end-to-end path and can reduce latency, but it creates an accuracy/deployment compatibility trade-off ([YOLOv10 paper](https://arxiv.org/abs/2405.14458); [Ultralytics end-to-end guide](https://docs.ultralytics.com/guides/end2end-detection/)).

## Required validation before calling it an edge winner

The model ranking is credible as a **workstation-measured frontier**, but it is not yet a target-board frontier. TensorRT performance and supported end-to-end behavior depend on the Jetson model, JetPack/TensorRT version, precision, input shape, and export path. Ultralytics specifically advises building and validating TensorRT engines on each target device; serialized engines are device-specific ([Jetson deployment guide](https://docs.ultralytics.com/guides/nvidia-jetson/)).

Before release, run a matched on-device comparison with the final YOLO26n checkpoint:

| Gate | Required comparison | Decision use |
|---|---|---|
| Accuracy | YOLO26n NMS and NMS-free, same final weights and validation protocol | Confirm that the NMS gain remains meaningful after tuning. |
| Latency | Native target-device TensorRT engines, same precision, resolution, batch size, warm-up, and percentile statistic | Select the head that meets the actual frame-time budget. |
| Reliability | Per-class AP, recall, false negatives, and difficult lighting/occlusion slices | Ensure the aggregate AP choice does not mask a safety-critical failure mode. |
| Operability | Memory, sustained thermals/power, engine build success, and fallback behavior | Confirm that the selected configuration can run continuously on the intended device. |

The existing Orin Nano/NX TensorRT results show that an optimized YOLO26n checkpoint can exceed 100 FPS in the recorded setup, but they benchmark one tuned model rather than all of the finalists. They support feasibility, not a cross-model edge ranking ([Orin Nano result](../../bench/result/orin-nano.md); [Orin NX result](../../bench/result/orin-nx.md)).

## Conditions that would change this decision

| Observation after validation | Revised choice |
|---|---|
| YOLO26n NMS misses the on-device frame-time budget but NMS-free meets it with acceptable class-wise errors | Deploy the YOLO26n NMS-free head; keep the same tuned architecture. |
| YOLO26n fails a pre-specified accuracy or recall requirement and YOLO26s meets it within the device budget | Promote YOLO26s as the next controlled fine-tuning candidate. |
| The application prioritizes maximum AP over power/latency, and RT-DETR-L meets the target-device budget | Reconsider RT-DETR-L after an on-device benchmark; it is the accuracy ceiling in this sweep. |
| The NMS-free export path is unsupported or regresses on the selected runtime | Use the NMS head, which remains the recommended primary configuration. |

## Evaluation discipline

The current sweep used the held-out test scores to choose the architecture. To keep the fine-tuning claim defensible, choose hyperparameters, augmentations, epochs, and checkpoints with training/validation data (or cross-validation) only; use a locked, previously unseen final test set once for the final report. Repeated seeds and confidence intervals should be added for a publication-strength claim, because the current runs are single-seed measurements.

## Bottom line

Fine-tune **YOLO26n with NMS** first. It is the efficient accuracy-first frontier model for RoadSight today. Benchmark its **NMS-free sibling after fine-tuning** as the low-latency deployment alternative, and do not spend the initial fine-tuning budget on YOLO26s/YOLO26x/RT-DETR-L unless a pre-specified edge or accuracy gate invalidates this choice.
