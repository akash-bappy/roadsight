# Edge benchmark: NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super

- Date: 2026-09-22 09:58 UTC
- Model: `best.pt` (md5 7dc03b7fa9b5)
- Dataset: 229 images / 229 labels, sha256 4ae892273aae
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cuda:0
- Protocol: accuracy from one Ultralytics `benchmark()` validation pass; latency end-to-end (preprocess + inference + NMS) at batch 1 over 3 independent pass(es) of 64 in-memory frames after 50 warmup frames, at conf=0.25 (accuracy scored separately at conf=0.001)
- Power: INA3221 module rails sampled during each timed pass
- Cooldown: board held under 54.4C (auto: idle 51.4C + 3.0C margin) before each pair and each pass, max 180s wait
- Stack lock: written (stack.lock.json)
- Stack: ultralytics 8.4.126 | torch 2.13.0 | tensorrt 10.16.2.10 | onnxruntime 1.30.0 | cuda 13.0

## Board state

| field | before | after |
|---|---|---|
| cpu_governor | schedutil | schedutil |
| cpu_mhz | 1728 | 729 |
| gpu_governor | performance | performance |
| gpu_mhz | 1020 of 1020 max | 1020 of 1020 max |
| power_mode | NV Power Mode: 25W 1 | NV Power Mode: 25W 1 |
| thermal | cpu-thermal 50.5C; gpu-thermal 47.0C; soc0-thermal 46.1C; soc1-thermal 51.4C; soc2-thermal 48.4C; tj-thermal 51.4C | cpu-thermal 50.3C; gpu-thermal 48.0C; soc0-thermal 48.1C; soc1-thermal 53.3C; soc2-thermal 49.5C; tj-thermal 53.2C |

## Deployment results

Latency is end to end at batch 1: preprocess + inference + NMS. `e2e_sd` is
the spread BETWEEN pass means -- two formats closer together than that are
not distinguishable by this run. `p90` follows the MLPerf single-stream
convention and is the worst pass's p90.

| Format | precision_requested | precision_applied | backend_device | Size (MB) | peak_rss_mb | metrics/mAP50(B) | metrics/mAP50-95(B) | nms_path | pre_ms | infer_ms | nms_ms | e2e_ms | e2e_sd | e2e_p90 | fps_e2e | power_w | mJ/frame | FPS/W | n_passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TensorRT | FP16 | FP16 | cuda:0 | 7.4 | 3574.3 | 0.781 | 0.43 | in-graph end2end NMS | 5.984 | 4.454 | 1.451 | 12.484 | 0.022 | 12.724 | 80.1 | 9.283 | 111.44 | 8.629 | 3 |
| TensorRT | INT8 | INT8 | cuda:0 | 5.0 | 2820.2 | 0.74 | 0.3897 | in-graph end2end NMS | 5.951 | 4.739 | 1.437 | 12.702 | 0.024 | 12.939 | 78.73 | 8.785 | 105.11 | 8.961 | 3 |
| TensorRT | FP32 | FP32 | cuda:0 | 11.1 | 3350.8 | 0.779 | 0.4296 | in-graph end2end NMS | 7.478 | 8.335 | 1.794 | 18.35 | 0.276 | 19.069 | 54.5 | 10.107 | 179.68 | 5.392 | 3 |
| TorchScript | FP32 | - | cuda:0 | 9.6 | 1734.0 | 0.78 | 0.4299 | in-graph end2end NMS | 5.967 | 18.317 | 1.36 | 26.216 | 0.044 | 26.661 | 38.15 | 10.94 | 280.22 | 3.487 | 3 |
| TorchScript | FP16 | - | cuda:0 | 5.1 | 1916.7 | 0.78 | 0.4303 | in-graph end2end NMS | 5.805 | 18.643 | 1.331 | 26.337 | 0.004 | 26.676 | 37.97 | 9.077 | 233.38 | 4.183 | 3 |
| PyTorch | FP32 | - | cuda:0 | 5.1 | 1659.3 | 0.778 | 0.429 | raw head + ultralytics NMS | 5.47 | 27.044 | 1.29 | 34.422 | 0.182 | 35.282 | 29.05 | 9.181 | 312.37 | 3.164 | 3 |
| NCNN | FP32 | - | cpu | 9.3 | 1479.6 | 0.796 | 0.4532 | raw head + ultralytics NMS (end2end unsupported by format) | 6.497 | 45.262 | 1.944 | 54.324 | 2.272 | 60.179 | 18.41 | 9.4 | 505.57 | 1.958 | 3 |
| NCNN | FP16 | - | cpu | 4.7 | 1480.6 | 0.797 | 0.4528 | raw head + ultralytics NMS (end2end unsupported by format) | 6.464 | 48.055 | 1.985 | 57.136 | 1.142 | 58.996 | 17.5 | 9.311 | 529.31 | 1.88 | 3 |
| MNN | FP16 | - | cpu | 4.7 | 1527.4 | 0.78 | 0.4302 | in-graph end2end NMS | 7.17 | 66.606 | 0.919 | 75.445 | 0.008 | 76.089 | 13.25 | 8.357 | 630.35 | 1.586 | 3 |
| MNN | FP32 | - | cpu | 9.2 | 1539.0 | 0.78 | 0.4299 | in-graph end2end NMS | 7.274 | 66.724 | 0.918 | 75.704 | 0.252 | 76.687 | 13.21 | 8.365 | 633.1 | 1.579 | 3 |
| MNN | INT8 | - | cpu | 2.5 | 1526.6 | 0.783 | 0.4272 | in-graph end2end NMS | 7.144 | 67.232 | 0.944 | 76.089 | 0.032 | 76.676 | 13.14 | 8.368 | 636.59 | 1.571 | 3 |
| ONNX | INT8 | - | cpu | 2.8 | 2353.3 | 0.768 | 0.4167 | in-graph end2end NMS | 7.145 | 71.806 | 0.784 | 80.606 | 0.336 | 83.287 | 12.41 | 10.739 | 860.57 | 1.155 | 3 |
| OpenVINO | FP32 | - | cpu | 9.5 | 1032.8 | 0.78 | 0.4298 | in-graph end2end NMS | 5.848 | 75.42 | 0.8 | 82.683 | 0.238 | 84.533 | 12.09 | 9.805 | 804.59 | 1.233 | 3 |
| ONNX | FP32 | - | cpu | 9.4 | 1561.6 | 0.78 | 0.4298 | in-graph end2end NMS | 7.297 | 75.296 | 0.82 | 84.3 | 0.432 | 88.57 | 11.86 | 10.911 | 912.25 | 1.087 | 3 |
| OpenVINO | FP16 | - | cpu | 5.0 | 1025.2 | 0.78 | 0.4299 | in-graph end2end NMS | 6.086 | 78.539 | 0.824 | 86.36 | 0.177 | 88.241 | 11.58 | 9.756 | 839.51 | 1.187 | 3 |
| ONNX | FP16 | - | cpu | 4.7 | 1741.2 | 0.778 | 0.4284 | in-graph end2end NMS | 7.314 | 108.297 | 0.8 | 117.188 | 0.27 | 120.606 | 8.53 | 10.64 | 1240.1 | 0.802 | 3 |
| TensorFlow GraphDef | FP32 | - | cpu | 9.4 | 2531.3 | 0.78 | 0.4298 | in-graph end2end NMS | 7.342 | 119.126 | 0.764 | 128.028 | 1.287 | 131.386 | 7.81 | 9.325 | 1190.76 | 0.838 | 3 |
| TensorFlow SavedModel | FP32 | - | cpu | 23.5 | 2296.5 | 0.78 | 0.4298 | in-graph end2end NMS | 7.404 | 121.212 | 0.769 | 130.171 | 1.85 | 133.933 | 7.68 | 9.305 | 1206.4 | 0.826 | 3 |
| OpenVINO | INT8 | - | cpu | 3.2 | 1347.7 | 0.777 | 0.4179 | in-graph end2end NMS | 5.729 | 352.455 | 0.775 | 359.657 | 1.577 | 364.788 | 2.78 | 9.406 | 3377.94 | 0.296 | 3 |

### Accuracy detail

A row's mAP is only comparable to another row with the SAME `nms_path`.
This checkpoint is an end2end model, so formats that can export the
in-graph NMS branch do, and formats that cannot fall back to the raw head
scored at conf=0.001 -- which keeps low-confidence boxes the in-graph NMS
discards, and scores roughly 0.022 mAP50-95 higher for that reason alone.

| Format | precision_requested | nms_path | output_shape | precision(B) | recall(B) | metrics/mAP50(B) | metrics/mAP50-95(B) | calibration_split |
|---|---|---|---|---|---|---|---|---|
| PyTorch | FP32 | raw head + ultralytics NMS | - | 0.813 | 0.742 | 0.778 | 0.429 | - |
| TensorRT | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.887 | 0.717 | 0.779 | 0.4296 | - |
| TensorRT | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.886 | 0.717 | 0.781 | 0.43 | - |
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
| OpenVINO | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.87 | 0.718 | 0.777 | 0.4179 | train |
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
| PyTorch | FP32 | 28.4 | 35.21 | 34.422 | 29.05 |
| TensorRT | FP32 | 8.39 | 119.17 | 18.35 | 54.5 |
| TensorRT | FP16 | 4.58 | 218.46 | 12.484 | 80.1 |
| TensorRT | INT8 | 4.83 | 206.83 | 12.702 | 78.73 |
| MNN | FP32 | 66.37 | 15.07 | 75.704 | 13.21 |
| MNN | FP16 | 66.8 | 14.97 | 75.445 | 13.25 |
| MNN | INT8 | 66.85 | 14.96 | 76.089 | 13.14 |
| NCNN | FP32 | 53.23 | 18.79 | 54.324 | 18.41 |
| NCNN | FP16 | 52.34 | 19.11 | 57.136 | 17.5 |
| ONNX | FP32 | 72.03 | 13.88 | 84.3 | 11.86 |
| ONNX | FP16 | 106.65 | 9.38 | 117.188 | 8.53 |
| ONNX | INT8 | 70.47 | 14.19 | 80.606 | 12.41 |
| OpenVINO | FP32 | 71.72 | 13.94 | 82.683 | 12.09 |
| OpenVINO | FP16 | 74.9 | 13.35 | 86.36 | 11.58 |
| OpenVINO | INT8 | 345.41 | 2.9 | 359.657 | 2.78 |
| TensorFlow GraphDef | FP32 | 121.77 | 8.21 | 128.028 | 7.81 |
| TensorFlow SavedModel | FP32 | 124.16 | 8.05 | 130.171 | 7.68 |
| TorchScript | FP32 | 17.98 | 55.61 | 26.216 | 38.15 |
| TorchScript | FP16 | 18.44 | 54.24 | 26.337 | 37.97 |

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
