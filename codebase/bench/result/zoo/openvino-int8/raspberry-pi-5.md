# Edge benchmark: Raspberry Pi 5 Model B Rev 1.0

- Date: 2026-12-29 16:09 UTC
- Model: `yolo26n-zoo.pt` (md5 ca20e553ef1b)
- Dataset: 229 images / 229 labels, sha256 77a1ac6415c4
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cpu
- Protocol: accuracy from one Ultralytics `benchmark()` validation pass; latency end-to-end (preprocess + inference + NMS) at batch 1 over 3 independent pass(es) of 64 in-memory frames after 50 warmup frames, at conf=0.25 (accuracy scored separately at conf=0.001)
- Power: INA3221 module rails sampled during each timed pass
- Clocks: pinned -- CPU 2400 MHz on 4 core(s) (applied governor performance, min = max frequency)
- Board idle: 0.2% of all cores busy before the sweep, loadavg 0.77 (enforced, limit 10.0%). CPU-format rows carry `foreign_cpu_pct`, the CPU other processes took during their worst timed pass.
- Cooldown: board held under 43.8C (auto: idle 40.8C + 3.0C margin) before each pair and each pass, max 180s wait
- Stack: ultralytics 8.4.129 | torch 2.13.0 | onnxruntime 1.30.0 | cuda 13.0

## Board state

| field | before | after |
|---|---|---|
| clocks | pinned -- CPU 2400 MHz on 4 core(s) | pinned -- CPU 2400 MHz on 4 core(s) |
| cpu_governor | performance | performance |
| cpu_mhz | 2400 | 2400 |
| thermal | cpu-thermal 40.8C | cpu-thermal 62.8C |
| throttled | 0x0 | 0xe0000 |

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
| OpenVINO | INT8 | - | cpu | 3.2 | 1283.1 | 0.762 | 0.4198 | in-graph end2end NMS | 3.408 | 403.732 | 0.468 | 407.98 | 0.129 | 409.327 | 2.45 | - | - | - | 0.2 | 3 |

### Accuracy detail

A row's mAP is only comparable to another row with the SAME `nms_path`.
This checkpoint is an end2end model, so formats that can export the
in-graph NMS branch do, and formats that cannot fall back to the raw head
scored at conf=0.001 -- which keeps low-confidence boxes the in-graph NMS
discards, and scores roughly 0.022 mAP50-95 higher for that reason alone.

| Format | precision_requested | nms_path | output_shape | precision(B) | recall(B) | metrics/mAP50(B) | metrics/mAP50-95(B) | calibration_split |
|---|---|---|---|---|---|---|---|---|
| OpenVINO | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.831 | 0.731 | 0.762 | 0.4198 | train |

### Ultralytics-reported inference time (for comparison)

The single-pass mean over the scored split that `benchmark()` returns, kept
so this table can be lined up against the older reports. It excludes
preprocessing and NMS and carries no dispersion; `e2e_ms` above is the
number to quote.

| Format | precision_requested | Inference time (ms/im) | FPS | e2e_ms | fps_e2e |
|---|---|---|---|---|---|
| OpenVINO | INT8 | 421.42 | 2.37 | 407.98 | 2.45 |
