# Edge benchmark: NVIDIA Jetson Orin NX Engineering Reference Developer Kit Super

- Date: 2026-09-22 23:34 UTC
- Model: `best.pt` (md5 7dc03b7fa9b5)
- Dataset: 229 images / 229 labels, sha256 4ae892273aae
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cuda:0
- Protocol: accuracy from one Ultralytics `benchmark()` validation pass; latency end-to-end (preprocess + inference + NMS) at batch 1 over 3 independent pass(es) of 64 in-memory frames after 50 warmup frames, at conf=0.25 (accuracy scored separately at conf=0.001)
- Power: INA3221 module rails sampled during each timed pass
- Clocks: pinned -- GPU 1173 of 1173 max; CPU 1984 MHz on 8 core(s); railgate off (applied jetson_clocks)
- Board idle: 0.2% of all cores busy before the sweep, loadavg 0.01 (enforced, limit 10.0%). CPU-format rows carry `foreign_cpu_pct`, the CPU other processes took during their worst timed pass.
- Cooldown: board held under 58.2C (auto: idle 55.2C + 3.0C margin) before each pair and each pass, max 180s wait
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
| thermal | cpu-thermal 55.3C; gpu-thermal 53.1C; cv0-thermal 51.6C; cv1-thermal 51.5C; cv2-thermal 47.6C; soc0-thermal 52.7C; soc1-thermal 50.3C; soc2-thermal 50.1C; tj-thermal 55.2C | cpu-thermal 58.2C; gpu-thermal 55.9C; cv0-thermal 54.1C; cv1-thermal 54.3C; cv2-thermal 50.2C; soc0-thermal 55.4C; soc1-thermal 53.2C; soc2-thermal 52.7C; tj-thermal 58.2C |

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
| TensorRT | FP16 | FP16 | cuda:0 | 7.5 | 3757.8 | 0.781 | 0.4296 | in-graph end2end NMS | 5.028 | 3.486 | 1.208 | 10.195 | 0.085 | 10.447 | 98.09 | 10.645 | 104.49 | 9.215 | 0.6 | 3 |
| TensorRT | INT8 | INT8 | cuda:0 | 5.1 | 3015.8 | 0.74 | 0.3897 | in-graph end2end NMS | 5.094 | 3.83 | 1.215 | 10.609 | 0.044 | 10.811 | 94.26 | 10.17 | 102.84 | 9.268 | 0.2 | 3 |
| TensorRT | FP32 | FP32 | cuda:0 | 11.1 | 3602.2 | 0.779 | 0.4297 | in-graph end2end NMS | 5.067 | 6.264 | 1.207 | 13.019 | 0.072 | 13.344 | 76.81 | 12.137 | 153.68 | 6.328 | 0.8 | 3 |
| TorchScript | FP32 | - | cuda:0 | 9.6 | 1761.4 | 0.78 | 0.4299 | in-graph end2end NMS | 5.043 | 15.501 | 1.121 | 22.104 | 0.019 | 22.329 | 45.24 | 13.779 | 302.02 | 3.283 | - | 3 |
| TorchScript | FP16 | - | cuda:0 | 5.1 | 1946.5 | 0.78 | 0.4303 | in-graph end2end NMS | 4.947 | 16.212 | 1.144 | 22.759 | 0.034 | 22.984 | 43.94 | 11.47 | 254.25 | 3.831 | 0.2 | 3 |
| PyTorch | FP32 | - | cuda:0 | 5.1 | 1664.2 | 0.778 | 0.429 | raw head + ultralytics NMS | 4.61 | 23.352 | 1.093 | 29.542 | 0.163 | 30.079 | 33.85 | 12.076 | 354.43 | 2.803 | 0.5 | 3 |
| NCNN | FP32 | - | cpu | 9.3 | 1591.5 | 0.796 | 0.4532 | raw head + ultralytics NMS (end2end unsupported by format) | 5.495 | 28.767 | 1.481 | 36.236 | 0.134 | 37.016 | 27.6 | 12.891 | 466.77 | 2.141 | 1.8 | 3 |
| NCNN | FP16 | - | cpu | 4.7 | 1592.4 | 0.797 | 0.4528 | raw head + ultralytics NMS (end2end unsupported by format) | 5.518 | 29.671 | 1.513 | 37.202 | 0.657 | 37.331 | 26.88 | 12.842 | 477.67 | 2.093 | 1.8 | 3 |
| MNN | FP32 | - | cpu | 9.2 | 1671.4 | 0.78 | 0.4299 | in-graph end2end NMS | 6.056 | 44.316 | 0.639 | 51.631 | 0.046 | 52.297 | 19.37 | 11.336 | 579.01 | 1.709 | 0.3 | 3 |
| MNN | FP16 | - | cpu | 4.7 | 1653.7 | 0.78 | 0.4302 | in-graph end2end NMS | 6.055 | 44.34 | 0.655 | 51.669 | 0.068 | 52.407 | 19.35 | 11.338 | 582.72 | 1.707 | 0.4 | 3 |
| MNN | INT8 | - | cpu | 2.5 | 1655.8 | 0.783 | 0.4272 | in-graph end2end NMS | 6.077 | 44.339 | 0.633 | 51.681 | 0.064 | 52.269 | 19.35 | 11.329 | 579.45 | 1.708 | 0.2 | 3 |
| OpenVINO | FP32 | - | cpu | 9.5 | 1114.3 | 0.78 | 0.4298 | in-graph end2end NMS | 4.555 | 49.91 | 0.632 | 55.611 | 0.096 | 56.156 | 17.98 | 14.084 | 779.52 | 1.277 | 0.7 | 3 |
| ONNX | FP32 | - | cpu | 9.4 | 1670.2 | 0.78 | 0.4298 | in-graph end2end NMS | 6.135 | 49.683 | 0.623 | 57.152 | 0.04 | 58.058 | 17.5 | 16.134 | 913.44 | 1.085 | 0.6 | 3 |
| ONNX | INT8 | - | cpu | 2.8 | 2443.5 | 0.767 | 0.4114 | in-graph end2end NMS | 5.852 | 51.559 | 0.628 | 58.713 | 0.173 | 59.54 | 17.03 | 15.925 | 931.68 | 1.069 | 0.7 | 3 |
| OpenVINO | FP16 | - | cpu | 5.0 | 1100.7 | 0.78 | 0.4299 | in-graph end2end NMS | 4.78 | 52.577 | 0.616 | 58.724 | 0.249 | 59.627 | 17.03 | 13.76 | 800.19 | 1.238 | 1.2 | 3 |
| ONNX | FP16 | - | cpu | 4.7 | 1861.5 | 0.778 | 0.4284 | in-graph end2end NMS | 6.282 | 76.713 | 0.626 | 84.235 | 0.142 | 85.504 | 11.87 | 15.768 | 1317.14 | 0.753 | 0.6 | 3 |
| TensorFlow GraphDef | FP32 | - | cpu | 9.4 | 2634.7 | 0.78 | 0.4298 | in-graph end2end NMS | 6.098 | 82.517 | 0.619 | 89.883 | 0.883 | 91.514 | 11.13 | 13.154 | 1176.02 | 0.846 | 2.3 | 3 |
| TensorFlow SavedModel | FP32 | - | cpu | 23.5 | 2419.5 | 0.78 | 0.4298 | in-graph end2end NMS | 6.079 | 83.097 | 0.642 | 90.497 | 0.812 | 92.421 | 11.05 | 13.116 | 1184.46 | 0.843 | 0.3 | 3 |
| OpenVINO | INT8 | - | cpu | 3.2 | 1411.4 | 0.777 | 0.4201 | in-graph end2end NMS | 4.97 | 232.574 | 0.612 | 238.702 | 0.16 | 246.687 | 4.19 | 13.626 | 3245.9 | 0.307 | 0.9 | 3 |

### Accuracy detail

A row's mAP is only comparable to another row with the SAME `nms_path`.
This checkpoint is an end2end model, so formats that can export the
in-graph NMS branch do, and formats that cannot fall back to the raw head
scored at conf=0.001 -- which keeps low-confidence boxes the in-graph NMS
discards, and scores roughly 0.022 mAP50-95 higher for that reason alone.

| Format | precision_requested | nms_path | output_shape | precision(B) | recall(B) | metrics/mAP50(B) | metrics/mAP50-95(B) | calibration_split |
|---|---|---|---|---|---|---|---|---|
| PyTorch | FP32 | raw head + ultralytics NMS | - | 0.813 | 0.742 | 0.778 | 0.429 | - |
| TensorRT | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.886 | 0.717 | 0.779 | 0.4297 | - |
| TensorRT | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.876 | 0.719 | 0.781 | 0.4296 | - |
| TensorRT | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.798 | 0.755 | 0.74 | 0.3897 | train |
| MNN | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.879 | 0.721 | 0.78 | 0.4299 | - |
| MNN | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.883 | 0.718 | 0.78 | 0.4302 | - |
| MNN | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.882 | 0.718 | 0.783 | 0.4272 | train |
| NCNN | FP32 | raw head + ultralytics NMS (end2end unsupported by format) | (1, 7, 8400) | 0.849 | 0.753 | 0.796 | 0.4532 | - |
| NCNN | FP16 | raw head + ultralytics NMS (end2end unsupported by format) | (1, 7, 8400) | 0.868 | 0.745 | 0.797 | 0.4528 | - |
| ONNX | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.883 | 0.717 | 0.78 | 0.4298 | - |
| ONNX | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.887 | 0.715 | 0.778 | 0.4284 | - |
| ONNX | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.832 | 0.716 | 0.767 | 0.4114 | train |
| OpenVINO | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.883 | 0.717 | 0.78 | 0.4298 | - |
| OpenVINO | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.884 | 0.717 | 0.78 | 0.4299 | - |
| OpenVINO | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.861 | 0.723 | 0.777 | 0.4201 | train |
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
| PyTorch | FP32 | 23.93 | 41.79 | 29.542 | 33.85 |
| TensorRT | FP32 | 6.36 | 157.21 | 13.019 | 76.81 |
| TensorRT | FP16 | 3.57 | 280.35 | 10.195 | 98.09 |
| TensorRT | INT8 | 3.89 | 257.07 | 10.609 | 94.26 |
| MNN | FP32 | 44.19 | 22.63 | 51.631 | 19.37 |
| MNN | FP16 | 44.31 | 22.57 | 51.669 | 19.35 |
| MNN | INT8 | 44.24 | 22.6 | 51.681 | 19.35 |
| NCNN | FP32 | 28.46 | 35.13 | 36.236 | 27.6 |
| NCNN | FP16 | 28.51 | 35.07 | 37.202 | 26.88 |
| ONNX | FP32 | 48.47 | 20.63 | 57.152 | 17.5 |
| ONNX | FP16 | 75.94 | 13.17 | 84.235 | 11.87 |
| ONNX | INT8 | 50.71 | 19.72 | 58.713 | 17.03 |
| OpenVINO | FP32 | 47.4 | 21.1 | 55.611 | 17.98 |
| OpenVINO | FP16 | 50.22 | 19.91 | 58.724 | 17.03 |
| OpenVINO | INT8 | 231.69 | 4.32 | 238.702 | 4.19 |
| TensorFlow GraphDef | FP32 | 84.03 | 11.9 | 89.883 | 11.13 |
| TensorFlow SavedModel | FP32 | 84.5 | 11.83 | 90.497 | 11.05 |
| TorchScript | FP32 | 15.22 | 65.7 | 22.104 | 45.24 |
| TorchScript | FP16 | 15.78 | 63.35 | 22.759 | 43.94 |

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
| TensorFlow SavedModel | INT8 | cpu | killed after 3600s | - |
