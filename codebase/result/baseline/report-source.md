# Source Record: Frontier Model Fine-Tuning Decision

**Research completed:** 2026-09-05  
**Question:** Which completed-sweep model best balances accuracy and speed for a real-time edge application, such that one model can be selected for fine-tuning?

## Scope and method

The decision is based first on the RoadSight held-out benchmark results. I recalculated the non-dominated accuracy--total-latency frontier from the aggregated results, then checked the resulting YOLO26 head choice and edge-deployment assumptions against official vendor documentation and primary model papers. External sources explain the architecture/deployment trade-offs; they do not replace the RoadSight measurements.

Stopping criterion: the local frontier is unambiguous for a single compact accuracy-oriented fine-tuning candidate, and the key external claims (head trade-off, edge TensorRT constraints, NMS-free rationale) are supported by primary or official sources. Further reading would not change the recommendation without new target-device measurements.

## Claim-to-source ledger

| Claim | Supporting source | Evidence type | Confidence / caveat |
|---|---|---|---|
| YOLO26n NMS is the recommended single model: 0.433013 mAP50--95, 0.612113 ms total latency, 5.78 GFLOPs, 2.50 M parameters. | [RoadSight aggregated benchmark](baseline_results.json) | Direct local measurement | High for this sweep; workstation measurement, one seed. |
| The measured non-dominated frontier is YOLO26n one-to-one, YOLO26n one-to-many, YOLO26s one-to-many, YOLO26x one-to-many, and RT-DETR-L. | [RoadSight selection record](../model_selection.md), recomputation from [aggregated benchmark](baseline_results.json) | Direct local analysis | High for the included metrics/candidates only. |
| YOLO26n NMS is 7.69x lower total latency than RT-DETR-L, at 0.032301 lower mAP50--95. | [RoadSight aggregated benchmark](baseline_results.json) | Arithmetic from local measurement | High arithmetic; no device-level generalization implied. |
| YOLO26 one-to-many/NMS is the accuracy-oriented head; one-to-one/NMS-free favors simpler, faster end-to-end inference. | [Ultralytics YOLO26 model documentation](https://github.com/ultralytics/ultralytics/blob/main/docs/en/models/yolo26.md), [Ultralytics end-to-end detection guide](https://docs.ultralytics.com/guides/end2end-detection/) | Official documentation | High for intended configuration behavior; exact RoadSight benefit is measured locally. |
| NMS-free detection can remove a latency bottleneck, with an accuracy/efficiency design trade-off. | [YOLOv10 paper](https://arxiv.org/abs/2405.14458), [YOLO26 paper](https://arxiv.org/abs/2606.03748) | Primary model papers | Medium-high; papers establish architectural rationale, not RoadSight performance. |
| TensorRT engines should be built and validated on the target Jetson; engines are device-specific. | [Ultralytics Jetson deployment guide](https://docs.ultralytics.com/guides/nvidia-jetson/) | Official deployment documentation | High; target runtime/version/precision still need recording. |
| The recorded tuned YOLO26n reaches approximately 104 FPS on Orin Nano and 100 FPS on Orin NX in the existing TensorRT benchmark setups. | [Orin Nano benchmark](../../bench/result/orin-nano.md), [Orin NX benchmark](../../bench/result/orin-nx.md) | Direct local measurement | Medium for feasibility; not a matched finalist comparison and not necessarily the final checkpoint/configuration. |

## Evidence gaps and required follow-up

| Decision question | Current evidence | Missing evidence | Needed next step |
|---|---|---|---|
| Which architecture deserves the one fine-tuning budget? | Complete workstation Pareto sweep | Repeated seeds / intervals | Fine-tune YOLO26n NMS; add repetitions if publication claim requires uncertainty estimates. |
| Which head should ship? | YOLO26n NMS/NMS-free workstation comparison | Same final tuned weights on the target board | Export both heads and benchmark matched TensorRT engines. |
| Does it satisfy real-time edge requirements? | Existing YOLO26n feasibility results on Orin | A pre-specified device/frame-time/power/memory target | Set the operational acceptance criteria and measure p50/p95 latency, memory, thermals, and power. |
| Does aggregate AP conceal important errors? | Overall and per-class results in the sweep | Safety-critical/slice error review after tuning | Inspect recall and false negatives by class, lighting, occlusion, and distance. |

## Reproducibility notes

- The local configuration already targets `yolo26n.pt` with the NMS path (`end2end: false`) in [`codebase/tune/tune.yaml`](../../tune/tune.yaml).
- Do not use the current test set to choose tuning hyperparameters or checkpoints. Use training/validation data for selection and reserve a locked final test evaluation.
- Record target hardware, OS/JetPack, TensorRT version, precision, input resolution, batch size, warm-up, timing statistic, and exported head in every deployment benchmark.
