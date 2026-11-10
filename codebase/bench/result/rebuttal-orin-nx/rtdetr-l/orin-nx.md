# Edge benchmark: NVIDIA Jetson Orin NX Engineering Reference Developer Kit Super

- Date: 2026-11-10 15:39 UTC
- Model: `rtdetr-l.pt` (md5 21bc85736574)
- Dataset: 229 images / 229 labels, sha256 77a1ac6415c4
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cuda:0
- Protocol: accuracy from one Ultralytics `benchmark()` validation pass; latency end-to-end (preprocess + inference + NMS) at batch 1 over 3 independent pass(es) of 64 in-memory frames after 50 warmup frames, at conf=0.25 (accuracy scored separately at conf=0.001)
- Power: INA3221 module rails sampled during each timed pass
- Clocks: pinned -- GPU 1173 of 1173 max; CPU 1984 MHz on 8 core(s); railgate off (already pinned before the sweep started)
- Board idle: 2.1% of all cores busy before the sweep, loadavg 1.18 (enforced, limit 10.0%). CPU-format rows carry `foreign_cpu_pct`, the CPU other processes took during their worst timed pass.
- Cooldown: board held under 60.5C (auto: idle 57.5C + 3.0C margin) before each pair and each pass, max 180s wait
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
| thermal | cpu-thermal 57.5C; gpu-thermal 55.1C; cv0-thermal 53.5C; cv1-thermal 53.8C; cv2-thermal 49.9C; soc0-thermal 54.6C; soc1-thermal 52.7C; soc2-thermal 52.1C; tj-thermal 57.5C | cpu-thermal 60.0C; gpu-thermal 58.2C; cv0-thermal 56.2C; cv1-thermal 56.7C; cv2-thermal 52.6C; soc0-thermal 58.0C; soc1-thermal 55.8C; soc2-thermal 54.9C; tj-thermal 60.0C |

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
| TensorRT | FP16 | FP16 | cuda:0 | 64.2 | 5715.5 | 0.778 | 0.4648 | NMS-free (RT-DETR decoder) | 5.623 | 17.118 | 1.472 | 24.724 | 0.009 | 24.991 | 40.45 | 20.57 | 503.72 | 1.966 | 2.3 | 3 |
| TensorRT | INT8 | INT8 | cuda:0 | 53.6 | 4819.7 | 0.78 | 0.4633 | NMS-free (RT-DETR decoder) | 5.631 | 19.433 | 1.593 | 27.256 | 0.098 | 27.769 | 36.69 | 17.184 | 458.05 | 2.135 | 3.3 | 3 |
| TensorRT | FP32 | FP32 | cuda:0 | 124.7 | 5572.4 | 0.78 | 0.4654 | NMS-free (RT-DETR decoder) | 5.605 | 34.444 | 1.487 | 42.061 | 0.082 | 42.611 | 23.77 | 21.428 | 887.92 | 1.11 | 3.2 | 3 |
| PyTorch | FP32 | - | cuda:0 | 63.2 | 2106.6 | 0.78 | 0.4658 | NMS-free (RT-DETR decoder) | 5.602 | 100.683 | 1.281 | 108.153 | 0.39 | 111.286 | 9.25 | 20.803 | 2239.91 | 0.444 | 4.5 | 3 |

### Accuracy detail

A row's mAP is only comparable to another row with the SAME `nms_path`.
This checkpoint is an end2end model, so formats that can export the
in-graph NMS branch do, and formats that cannot fall back to the raw head
scored at conf=0.001 -- which keeps low-confidence boxes the in-graph NMS
discards, and scores roughly 0.022 mAP50-95 higher for that reason alone.

| Format | precision_requested | nms_path | output_shape | precision(B) | recall(B) | metrics/mAP50(B) | metrics/mAP50-95(B) | calibration_split |
|---|---|---|---|---|---|---|---|---|
| PyTorch | FP32 | NMS-free (RT-DETR decoder) | - | 0.801 | 0.729 | 0.78 | 0.4658 | - |
| TensorRT | FP32 | NMS-free (RT-DETR decoder) | (1, 300, 6) | 0.798 | 0.729 | 0.78 | 0.4654 | - |
| TensorRT | FP16 | NMS-free (RT-DETR decoder) | (1, 300, 6) | 0.799 | 0.728 | 0.778 | 0.4648 | - |
| TensorRT | INT8 | NMS-free (RT-DETR decoder) | (1, 300, 6) | 0.818 | 0.718 | 0.78 | 0.4633 | train |

### Ultralytics-reported inference time (for comparison)

The single-pass mean over the scored split that `benchmark()` returns, kept
so this table can be lined up against the older reports. It excludes
preprocessing and NMS and carries no dispersion; `e2e_ms` above is the
number to quote.

| Format | precision_requested | Inference time (ms/im) | FPS | e2e_ms | fps_e2e |
|---|---|---|---|---|---|
| PyTorch | FP32 | 100.56 | 9.94 | 108.153 | 9.25 |
| TensorRT | FP32 | 34.73 | 28.79 | 42.061 | 23.77 |
| TensorRT | FP16 | 17.29 | 57.84 | 24.724 | 40.45 |
| TensorRT | INT8 | 19.58 | 51.07 | 27.256 | 36.69 |
