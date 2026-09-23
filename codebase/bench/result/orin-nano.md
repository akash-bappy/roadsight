# Edge benchmark: NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super

- Date: 2026-09-23 14:05 UTC
- Model: `best.pt` (md5 7dc03b7fa9b5)
- Dataset: 229 images / 229 labels, sha256 4ae892273aae
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cuda:0
- Protocol: accuracy from one Ultralytics `benchmark()` validation pass; latency end-to-end (preprocess + inference + NMS) at batch 1 over 3 independent pass(es) of 64 in-memory frames after 50 warmup frames, at conf=0.25 (accuracy scored separately at conf=0.001)
- Power: INA3221 module rails sampled during each timed pass
- Clocks: pinned -- GPU 1020 of 1020 max; CPU 1728 MHz on 6 core(s); railgate off (applied jetson_clocks)
- Board idle: 1.0% of all cores busy before the sweep, loadavg 0.47 (enforced, limit 10.0%). CPU-format rows carry `foreign_cpu_pct`, the CPU other processes took during their worst timed pass.
- Cooldown: board held under 54.0C (auto: idle 51.0C + 3.0C margin) before each pair and each pass, max 180s wait
- Stack: ultralytics 8.4.126 | torch 2.13.0 | tensorrt 10.16.2.10 | onnxruntime 1.30.0 | cuda 13.0

## Board state

| field | before | after |
|---|---|---|
| clocks | pinned -- GPU 1020 of 1020 max; CPU 1728 MHz on 6 core(s); railgate off | pinned -- GPU 1020 of 1020 max; CPU 1728 MHz on 6 core(s); railgate off |
| cpu_governor | schedutil | schedutil |
| cpu_mhz | 1728 | 1728 |
| gpu_governor | performance | performance |
| gpu_mhz | 1020 of 1020 max | 1020 of 1020 max |
| power_mode | NV Power Mode: MAXN_SUPER 2 | NV Power Mode: MAXN_SUPER 2 |
| thermal | cpu-thermal 48.2C; gpu-thermal 45.8C; soc0-thermal 46.0C; soc1-thermal 51.0C; soc2-thermal 47.3C; tj-thermal 51.0C | cpu-thermal 51.8C; gpu-thermal 48.8C; soc0-thermal 48.7C; soc1-thermal 54.2C; soc2-thermal 50.3C; tj-thermal 54.2C |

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
| TensorRT | FP16 | FP16 | cuda:0 | 7.6 | 3744.4 | 0.781 | 0.4302 | in-graph end2end NMS | 5.698 | 3.916 | 1.432 | 11.604 | 0.147 | 11.934 | 86.18 | 9.197 | 101.64 | 9.37 | 0.9 | 3 |
| TensorRT | INT8 | INT8 | cuda:0 | 5.0 | 2941.0 | 0.74 | 0.3897 | in-graph end2end NMS | 5.702 | 4.231 | 1.343 | 11.817 | 0.015 | 12.124 | 84.62 | 9.289 | 102.57 | 9.11 | 0.7 | 3 |
| TensorRT | FP32 | FP32 | cuda:0 | 11.1 | 3596.5 | 0.779 | 0.4297 | in-graph end2end NMS | 5.68 | 6.911 | 1.463 | 14.613 | 0.077 | 15.307 | 68.43 | 10.56 | 152.4 | 6.481 | 0.7 | 3 |
| TorchScript | FP32 | - | cuda:0 | 9.6 | 1733.9 | 0.78 | 0.4299 | in-graph end2end NMS | 5.683 | 17.492 | 1.282 | 25.012 | 0.088 | 25.606 | 39.98 | 11.387 | 280.14 | 3.511 | 0.4 | 3 |
| TorchScript | FP16 | - | cuda:0 | 5.1 | 1920.4 | 0.78 | 0.4303 | in-graph end2end NMS | 5.602 | 17.99 | 1.276 | 25.395 | 0.103 | 25.941 | 39.38 | 9.772 | 243.21 | 4.03 | 0.5 | 3 |
| PyTorch | FP32 | - | cuda:0 | 5.1 | 1656.6 | 0.778 | 0.429 | native end2end head | 5.256 | 26.12 | 1.214 | 33.144 | 0.074 | 33.592 | 30.17 | 10.545 | 343.75 | 2.861 | 1.5 | 3 |
| NCNN | FP32 | - | cpu | 9.3 | 1521.2 | 0.796 | 0.4532 | raw head + ultralytics NMS (end2end unsupported by format) | 6.344 | 40.662 | 1.662 | 49.21 | 0.591 | 49.848 | 20.32 | 10.526 | 514.91 | 1.931 | 1.3 | 3 |
| NCNN | FP16 | - | cpu | 4.7 | 1523.6 | 0.797 | 0.4528 | raw head + ultralytics NMS (end2end unsupported by format) | 6.311 | 41.319 | 1.583 | 49.756 | 0.877 | 49.621 | 20.1 | 10.528 | 515.92 | 1.909 | 0.8 | 3 |
| MNN | FP16 | - | cpu | 4.7 | 1582.2 | 0.78 | 0.4302 | in-graph end2end NMS | 6.853 | 64.687 | 0.83 | 73.047 | 0.072 | 73.72 | 13.69 | 9.474 | 691.88 | 1.445 | 0.3 | 3 |
| MNN | FP32 | - | cpu | 9.2 | 1586.6 | 0.78 | 0.4299 | in-graph end2end NMS | 7.014 | 64.619 | 0.87 | 73.172 | 0.254 | 73.872 | 13.67 | 9.474 | 693.08 | 1.443 | 0.4 | 3 |
| MNN | INT8 | - | cpu | 2.5 | 1582.3 | 0.783 | 0.4272 | in-graph end2end NMS | 7.05 | 64.736 | 0.948 | 73.468 | 0.074 | 74.136 | 13.61 | 9.472 | 695.74 | 1.437 | 0.3 | 3 |
| ONNX | INT8 | - | cpu | 2.8 | 2386.2 | 0.768 | 0.4167 | in-graph end2end NMS | 6.636 | 66.7 | 0.655 | 74.72 | 0.062 | 76.398 | 13.38 | 12.21 | 905.83 | 1.096 | 0.7 | 3 |
| ONNX | FP32 | - | cpu | 9.4 | 1605.9 | 0.78 | 0.4298 | in-graph end2end NMS | 6.961 | 68.802 | 0.655 | 77.21 | 0.256 | 79.525 | 12.95 | 12.292 | 940.97 | 1.054 | 0.7 | 3 |
| OpenVINO | FP32 | - | cpu | 9.5 | 1044.7 | 0.78 | 0.4298 | in-graph end2end NMS | 5.501 | 71.0 | 0.704 | 77.79 | 0.219 | 79.678 | 12.86 | 11.203 | 866.92 | 1.148 | 0.8 | 3 |
| OpenVINO | FP16 | - | cpu | 5.0 | 1044.8 | 0.78 | 0.4299 | in-graph end2end NMS | 5.877 | 74.092 | 0.699 | 81.48 | 0.311 | 82.944 | 12.27 | 11.02 | 894.01 | 1.114 | 1.3 | 3 |
| ONNX | FP16 | - | cpu | 4.7 | 1780.0 | 0.778 | 0.4284 | in-graph end2end NMS | 7.075 | 103.479 | 0.677 | 111.946 | 0.345 | 114.093 | 8.93 | 12.003 | 1337.33 | 0.744 | 1.3 | 3 |
| TensorFlow GraphDef | FP32 | - | cpu | 9.4 | 2606.0 | 0.78 | 0.4298 | in-graph end2end NMS | 6.906 | 107.87 | 0.662 | 116.142 | 1.156 | 118.927 | 8.61 | 10.857 | 1255.65 | 0.793 | 0.5 | 3 |
| TensorFlow SavedModel | FP32 | - | cpu | 23.5 | 2368.9 | 0.78 | 0.4298 | in-graph end2end NMS | 6.918 | 109.251 | 0.675 | 117.571 | 0.493 | 120.346 | 8.51 | 10.851 | 1272.11 | 0.784 | 1.6 | 3 |
| OpenVINO | INT8 | - | cpu | 3.2 | 1358.1 | 0.776 | 0.4181 | in-graph end2end NMS | 5.413 | 345.801 | 0.655 | 352.437 | 0.464 | 355.435 | 2.84 | 10.587 | 3727.21 | 0.268 | 0.5 | 3 |

### Accuracy detail

A row's mAP is only comparable to another row with the SAME `nms_path`.
This checkpoint is an end2end model, so formats that can export the
in-graph NMS branch do, and formats that cannot fall back to the raw head
scored at conf=0.001 -- which keeps low-confidence boxes the in-graph NMS
discards, and scores roughly 0.022 mAP50-95 higher for that reason alone.

| Format | precision_requested | nms_path | output_shape | precision(B) | recall(B) | metrics/mAP50(B) | metrics/mAP50-95(B) | calibration_split |
|---|---|---|---|---|---|---|---|---|
| PyTorch | FP32 | native end2end head | - | 0.813 | 0.742 | 0.778 | 0.429 | - |
| TensorRT | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.886 | 0.717 | 0.779 | 0.4297 | - |
| TensorRT | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.876 | 0.72 | 0.781 | 0.4302 | - |
| TensorRT | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.798 | 0.755 | 0.74 | 0.3897 | train |
| MNN | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.879 | 0.721 | 0.78 | 0.4299 | - |
| MNN | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.883 | 0.718 | 0.78 | 0.4302 | - |
| MNN | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.882 | 0.718 | 0.783 | 0.4272 | train |
| NCNN | FP32 | raw head + ultralytics NMS (end2end unsupported by format) | (1, 7, 8400) | 0.849 | 0.753 | 0.796 | 0.4532 | - |
| NCNN | FP16 | raw head + ultralytics NMS (end2end unsupported by format) | (1, 7, 8400) | 0.868 | 0.745 | 0.797 | 0.4528 | - |
| ONNX | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.883 | 0.717 | 0.78 | 0.4298 | - |
| ONNX | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.887 | 0.715 | 0.778 | 0.4284 | - |
| ONNX | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.851 | 0.726 | 0.768 | 0.4167 | train |
| OpenVINO | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.883 | 0.717 | 0.78 | 0.4298 | - |
| OpenVINO | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.884 | 0.717 | 0.78 | 0.4299 | - |
| OpenVINO | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.863 | 0.724 | 0.776 | 0.4181 | train |
| TensorFlow GraphDef | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.883 | 0.717 | 0.78 | 0.4298 | - |
| TensorFlow SavedModel | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.883 | 0.717 | 0.78 | 0.4298 | - |
| TorchScript | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.883 | 0.717 | 0.78 | 0.4299 | - |
| TorchScript | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.875 | 0.718 | 0.78 | 0.4303 | - |

### Ultralytics-reported inference time (for comparison)

The single-pass mean over the scored split that `benchmark()` returns, kept
so this table can be lined up against the older reports. It excludes
preprocessing and NMS and carries no dispersion; `e2e_ms` above is the
number to quote.

| Format | precision_requested | Inference time (ms/im) | FPS | e2e_ms | fps_e2e |
|---|---|---|---|---|---|
| PyTorch | FP32 | 27.08 | 36.93 | 33.144 | 30.17 |
| TensorRT | FP32 | 6.97 | 143.53 | 14.613 | 68.43 |
| TensorRT | FP16 | 3.98 | 251.46 | 11.604 | 86.18 |
| TensorRT | INT8 | 4.34 | 230.26 | 11.817 | 84.62 |
| MNN | FP32 | 64.53 | 15.5 | 73.172 | 13.67 |
| MNN | FP16 | 64.62 | 15.47 | 73.047 | 13.69 |
| MNN | INT8 | 64.75 | 15.44 | 73.468 | 13.61 |
| NCNN | FP32 | 40.3 | 24.82 | 49.21 | 20.32 |
| NCNN | FP16 | 40.15 | 24.91 | 49.756 | 20.1 |
| ONNX | FP32 | 66.96 | 14.93 | 77.21 | 12.95 |
| ONNX | FP16 | 101.57 | 9.85 | 111.946 | 8.93 |
| ONNX | INT8 | 65.77 | 15.2 | 74.72 | 13.38 |
| OpenVINO | FP32 | 67.47 | 14.82 | 77.79 | 12.86 |
| OpenVINO | FP16 | 70.72 | 14.14 | 81.48 | 12.27 |
| OpenVINO | INT8 | 337.24 | 2.97 | 352.437 | 2.84 |
| TensorFlow GraphDef | FP32 | 107.92 | 9.27 | 116.142 | 8.61 |
| TensorFlow SavedModel | FP32 | 110.97 | 9.01 | 117.571 | 8.51 |
| TorchScript | FP32 | 16.97 | 58.94 | 25.012 | 39.98 |
| TorchScript | FP16 | 17.24 | 58.0 | 25.395 | 39.38 |

## Pairs that produced no row

| Format | precision_requested | backend_device | error | latency_error |
|---|---|---|---|---|
| CoreML | FP32 | cpu | CoreML export only supported on macOS and non-aarch64 Linux | - |
| CoreML | FP16 | cpu | CoreML export only supported on macOS and non-aarch64 Linux | - |
| CoreML | INT8 | cpu | CoreML export only supported on macOS and non-aarch64 Linux | - |
| TensorFlow Edge TPU | FP32 | cpu | Edge TPU export only supported on non-aarch64 Linux | - |
| TensorFlow Edge TPU | INT8 | cpu | Edge TPU export only supported on non-aarch64 Linux | - |
| ExecuTorch | FP32 | cpu | No module named 'executorch' | - |
| IMX | FP32 | cpu | IMX only supported for YOLOv8n and YOLO11n | - |
| IMX | INT8 | cpu | IMX only supported for YOLOv8n and YOLO11n | - |
| LiteRT | FP32 | cpu | LiteRT benchmark only supported on Linux x86 and macOS | - |
| LiteRT | INT8 | cpu | LiteRT benchmark only supported on Linux x86 and macOS | - |
| PaddlePaddle | FP32 | cpu | Windows and Jetson Paddle exports not supported yet | - |
| TensorFlow SavedModel | INT8 | cpu | worker killed by signal 9 before producing a row. Almost always the OOM killer on this board: check `journalctl -k | grep -i "killed process"`. Exclude the pair with --skip-pair saved_model:8. | - |
