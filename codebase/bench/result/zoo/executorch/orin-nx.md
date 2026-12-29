# Edge benchmark: NVIDIA Jetson Orin NX Engineering Reference Developer Kit Super

- Date: 2026-12-29 16:04 UTC
- Model: `yolo26n-zoo.pt` (md5 ca20e553ef1b)
- Dataset: 229 images / 229 labels, sha256 77a1ac6415c4
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cuda:0
- Protocol: accuracy from one Ultralytics `benchmark()` validation pass; latency end-to-end (preprocess + inference + NMS) at batch 1 over 3 independent pass(es) of 64 in-memory frames after 50 warmup frames, at conf=0.25 (accuracy scored separately at conf=0.001)
- Power: INA3221 module rails sampled during each timed pass
- Clocks: pinned -- GPU 1173 of 1173 max; CPU 1984 MHz on 8 core(s); railgate off (already pinned before the sweep started)
- Board idle: 0.1% of all cores busy before the sweep, loadavg 1.14 (enforced, limit 10.0%). CPU-format rows carry `foreign_cpu_pct`, the CPU other processes took during their worst timed pass.
- Cooldown: board held under 56.7C (auto: idle 53.7C + 3.0C margin) before each pair and each pass, max 180s wait
- Stack: ultralytics 8.4.126 | torch 2.13.0+cu130 | tensorrt 10.16.2.10 | onnxruntime 1.30.0 | cuda 13.0

## Board state

| field | before | after |
|---|---|---|
| clocks | pinned -- GPU 1173 of 1173 max; CPU 1984 MHz on 8 core(s); railgate off | pinned -- GPU 1173 of 1173 max; CPU 1984 MHz on 8 core(s); railgate off |
| cpu_governor | schedutil | schedutil |
| cpu_mhz | 1984 | 1984 |
| gpu_governor | performance | performance |
| gpu_mhz | 1173 of 1173 max | 1173 of 1173 max |
| power_mode | NV Power Mode: MAXN_SUPER 0 | NV Power Mode: MAXN_SUPER 0 |
| thermal | cpu-thermal 53.7C; gpu-thermal 51.2C; cv0-thermal 49.8C; cv1-thermal 49.8C; cv2-thermal 45.8C; soc0-thermal 50.6C; soc1-thermal 48.3C; soc2-thermal 48.2C; tj-thermal 53.7C | cpu-thermal 55.8C; gpu-thermal 53.3C; cv0-thermal 51.7C; cv1-thermal 51.8C; cv2-thermal 47.8C; soc0-thermal 52.6C; soc1-thermal 50.3C; soc2-thermal 50.1C; tj-thermal 56.1C |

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
| ExecuTorch | FP32 | - | cpu | 9.3 | 1195.0 | 0.777 | 0.4393 | raw head + ultralytics NMS (end2end unsupported by format) | 4.487 | 46.557 | 1.566 | 53.109 | 0.119 | 53.781 | 18.83 | 14.687 | 771.5 | 1.282 | 1.4 | 3 |

### Accuracy detail

A row's mAP is only comparable to another row with the SAME `nms_path`.
This checkpoint is an end2end model, so formats that can export the
in-graph NMS branch do, and formats that cannot fall back to the raw head
scored at conf=0.001 -- which keeps low-confidence boxes the in-graph NMS
discards, and scores roughly 0.022 mAP50-95 higher for that reason alone.

| Format | precision_requested | nms_path | output_shape | precision(B) | recall(B) | metrics/mAP50(B) | metrics/mAP50-95(B) | calibration_split |
|---|---|---|---|---|---|---|---|---|
| ExecuTorch | FP32 | raw head + ultralytics NMS (end2end unsupported by format) | (1, 7, 8400) | 0.846 | 0.72 | 0.777 | 0.4393 | - |

### Ultralytics-reported inference time (for comparison)

The single-pass mean over the scored split that `benchmark()` returns, kept
so this table can be lined up against the older reports. It excludes
preprocessing and NMS and carries no dispersion; `e2e_ms` above is the
number to quote.

| Format | precision_requested | Inference time (ms/im) | FPS | e2e_ms | fps_e2e |
|---|---|---|---|---|---|
| ExecuTorch | FP32 | 46.21 | 21.64 | 53.109 | 18.83 |
