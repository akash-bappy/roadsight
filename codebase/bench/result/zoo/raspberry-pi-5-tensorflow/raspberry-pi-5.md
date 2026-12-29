# Edge benchmark: Raspberry Pi 5 Model B Rev 1.0

- Date: 2026-12-29 14:24 UTC
- Model: `yolo26n-zoo.pt` (md5 ca20e553ef1b)
- Dataset: 229 images / 229 labels, sha256 77a1ac6415c4
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cpu
- Protocol: accuracy from one Ultralytics `benchmark()` validation pass; latency end-to-end (preprocess + inference + NMS) at batch 1 over 3 independent pass(es) of 64 in-memory frames after 50 warmup frames, at conf=0.25 (accuracy scored separately at conf=0.001)
- Power: INA3221 module rails sampled during each timed pass
- Clocks: pinned -- CPU 2400 MHz on 4 core(s) (already pinned before the sweep started)
- Board idle: 0.1% of all cores busy before the sweep, loadavg 0.16 (enforced, limit 10.0%). CPU-format rows carry `foreign_cpu_pct`, the CPU other processes took during their worst timed pass.
- Cooldown: board held under 41.6C (auto: idle 38.6C + 3.0C margin) before each pair and each pass, max 180s wait
- Stack: ultralytics 8.4.129 | torch 2.13.0 | onnxruntime 1.30.0 | cuda 13.0

## Board state

| field | before | after |
|---|---|---|
| clocks | pinned -- CPU 2400 MHz on 4 core(s) | pinned -- CPU 2400 MHz on 4 core(s) |
| cpu_governor | performance | performance |
| cpu_mhz | 2400 | 2400 |
| thermal | cpu-thermal 38.6C | cpu-thermal 53.5C |
| throttled | 0x80000 | 0x80000 |

## Deployment results

Latency is end to end at batch 1: preprocess + inference + NMS. `e2e_sd` is
the spread BETWEEN pass means -- two formats closer together than that are
not distinguishable by this run. `p90` follows the MLPerf single-stream
convention and is the worst pass's p90. `foreign_cpu_pct` is how much of
the board other processes took during the worst timed pass -- on a quiet
board it is near zero, and a CPU row measured beside real load is not
comparable to one that was not.

| Format | precision_requested | precision_applied | backend_device | Size (MB) | peak_rss_mb | metrics/mAP50(B) | metrics/mAP50-95(B) | nms_path | pre_ms | infer_ms | nms_ms | e2e_ms | e2e_sd | e2e_p90 | fps_e2e | power_w | mJ/frame | FPS/W | foreign_cpu_pct | n_passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TensorFlow SavedModel | FP32 | - | cpu | 23.6 | 1794.8 | 0.765 | 0.4222 | in-graph end2end NMS | 3.604 | 204.689 | 0.47 | 209.224 | 0.099 | 210.83 | 4.78 | - | - | - | - | 3 |
| TensorFlow GraphDef | FP32 | - | cpu | 9.4 | 1959.1 | 0.765 | 0.4222 | in-graph end2end NMS | 3.659 | 204.7 | 0.46 | 209.27 | 0.211 | 211.081 | 4.78 | - | - | - | - | 3 |

### Accuracy detail

A row's mAP is only comparable to another row with the SAME `nms_path`.
This checkpoint is an end2end model, so formats that can export the
in-graph NMS branch do, and formats that cannot fall back to the raw head
scored at conf=0.001 -- which keeps low-confidence boxes the in-graph NMS
discards, and scores roughly 0.022 mAP50-95 higher for that reason alone.

| Format | precision_requested | nms_path | output_shape | precision(B) | recall(B) | metrics/mAP50(B) | metrics/mAP50-95(B) | calibration_split |
|---|---|---|---|---|---|---|---|---|
| TensorFlow GraphDef | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.855 | 0.712 | 0.765 | 0.4222 | - |
| TensorFlow SavedModel | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.855 | 0.712 | 0.765 | 0.4222 | - |

### Ultralytics-reported inference time (for comparison)

The single-pass mean over the scored split that `benchmark()` returns, kept
so this table can be lined up against the older reports. It excludes
preprocessing and NMS and carries no dispersion; `e2e_ms` above is the
number to quote.

| Format | precision_requested | Inference time (ms/im) | FPS | e2e_ms | fps_e2e |
|---|---|---|---|---|---|
| TensorFlow GraphDef | FP32 | 206.56 | 4.84 | 209.27 | 4.78 |
| TensorFlow SavedModel | FP32 | 207.75 | 4.81 | 209.224 | 4.78 |
