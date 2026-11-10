# Edge benchmark: NVIDIA Jetson Orin NX Engineering Reference Developer Kit Super

- Date: 2026-11-10 14:38 UTC
- Model: `rtdetr-l.pt` (md5 21bc85736574)
- Dataset: 229 images / 229 labels, sha256 77a1ac6415c4
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cuda:0
- Protocol: accuracy from one Ultralytics `benchmark()` validation pass; latency end-to-end (preprocess + inference + NMS) at batch 1 over 3 independent pass(es) of 64 in-memory frames after 50 warmup frames, at conf=0.25 (accuracy scored separately at conf=0.001)
- Power: INA3221 module rails sampled during each timed pass
- Clocks: pinned -- GPU 1173 of 1173 max; CPU 1984 MHz on 8 core(s); railgate off (already pinned before the sweep started)
- Board idle: 1.7% of all cores busy before the sweep, loadavg 1.21 (enforced, limit 10.0%). CPU-format rows carry `foreign_cpu_pct`, the CPU other processes took during their worst timed pass.
- Cooldown: board held under 59.0C (auto: idle 56.0C + 3.0C margin) before each pair and each pass, max 180s wait
- Stack: ultralytics 8.4.126 | torch 2.13.0+cu130 | tensorrt 10.16.2.10 | onnxruntime 1.30.0 | cuda 13.0

## Board state

| field | before | after |
|---|---|---|
| clocks | pinned -- GPU 1173 of 1173 max; CPU 1984 MHz on 8 core(s); railgate off | pinned -- GPU 1173 of 1173 max; CPU 1984 MHz on 8 core(s); railgate off |
| cpu_governor | schedutil | schedutil |
| cpu_mhz | 1984 | 1984 |
| gpu_governor | nvhost_podgov | nvhost_podgov |
| gpu_mhz | 1173 of 1173 max | 1173 of 1173 max |
| power_mode | NV Power Mode: MAXN_SUPER 0 | NV Power Mode: MAXN_SUPER 0 |
| thermal | cpu-thermal 55.8C; gpu-thermal 53.3C; cv0-thermal 52.1C; cv1-thermal 52.0C; cv2-thermal 48.0C; soc0-thermal 52.8C; soc1-thermal 50.6C; soc2-thermal 50.3C; tj-thermal 56.0C | cpu-thermal 59.1C; gpu-thermal 56.7C; cv0-thermal 54.8C; cv1-thermal 55.3C; cv2-thermal 51.1C; soc0-thermal 56.5C; soc1-thermal 54.0C; soc2-thermal 53.5C; tj-thermal 59.1C |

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
| TensorRT | FP16 | FP16 | cuda:0 | 64.4 | 5667.7 | 0.778 | 0.4649 | NMS-free (RT-DETR decoder) | 5.73 | 18.476 | 1.599 | 26.354 | 0.045 | 26.813 | 37.94 | 17.683 | 464.93 | 2.146 | 4.9 | 3 |
| TensorRT | INT8 | INT8 | cuda:0 | 52.7 | 5083.1 | 0.794 | 0.4622 | NMS-free (RT-DETR decoder) | 5.632 | 20.591 | 1.525 | 28.318 | 0.091 | 28.663 | 35.31 | 16.4 | 457.18 | 2.153 | 1.5 | 3 |
| TensorRT | FP32 | FP32 | cuda:0 | 124.7 | 5569.9 | 0.78 | 0.4653 | NMS-free (RT-DETR decoder) | 5.734 | 36.328 | 1.57 | 44.209 | 0.046 | 44.563 | 22.62 | 21.5 | 947.68 | 1.052 | 4.3 | 3 |
| PyTorch | FP32 | - | cuda:0 | 63.2 | 2141.0 | 0.78 | 0.4658 | NMS-free (RT-DETR decoder) | 5.627 | 104.556 | 1.256 | 112.044 | 0.099 | 112.977 | 8.93 | 21.024 | 2340.49 | 0.425 | 4.6 | 3 |

### Accuracy detail

A row's mAP is only comparable to another row with the SAME `nms_path`.
This checkpoint is an end2end model, so formats that can export the
in-graph NMS branch do, and formats that cannot fall back to the raw head
scored at conf=0.001 -- which keeps low-confidence boxes the in-graph NMS
discards, and scores roughly 0.022 mAP50-95 higher for that reason alone.

| Format | precision_requested | nms_path | output_shape | precision(B) | recall(B) | metrics/mAP50(B) | metrics/mAP50-95(B) | calibration_split |
|---|---|---|---|---|---|---|---|---|
| PyTorch | FP32 | NMS-free (RT-DETR decoder) | - | 0.801 | 0.729 | 0.78 | 0.4658 | - |
| TensorRT | FP32 | NMS-free (RT-DETR decoder) | (1, 300, 6) | 0.798 | 0.729 | 0.78 | 0.4653 | - |
| TensorRT | FP16 | NMS-free (RT-DETR decoder) | (1, 300, 6) | 0.799 | 0.728 | 0.778 | 0.4649 | - |
| TensorRT | INT8 | NMS-free (RT-DETR decoder) | (1, 300, 6) | 0.817 | 0.742 | 0.794 | 0.4622 | train |

### Ultralytics-reported inference time (for comparison)

The single-pass mean over the scored split that `benchmark()` returns, kept
so this table can be lined up against the older reports. It excludes
preprocessing and NMS and carries no dispersion; `e2e_ms` above is the
number to quote.

| Format | precision_requested | Inference time (ms/im) | FPS | e2e_ms | fps_e2e |
|---|---|---|---|---|---|
| PyTorch | FP32 | 103.48 | 9.66 | 112.044 | 8.93 |
| TensorRT | FP32 | 36.49 | 27.41 | 44.209 | 22.62 |
| TensorRT | FP16 | 18.59 | 53.8 | 26.354 | 37.94 |
| TensorRT | INT8 | 20.74 | 48.21 | 28.318 | 35.31 |
