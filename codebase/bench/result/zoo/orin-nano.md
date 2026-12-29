# Edge benchmark: NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super

- Date: 2026-12-29 14:31 UTC
- Model: `yolo26n-zoo.pt` (md5 ca20e553ef1b)
- Dataset: 229 images / 229 labels, sha256 77a1ac6415c4
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cuda:0
- Protocol: accuracy from one Ultralytics `benchmark()` validation pass; latency end-to-end (preprocess + inference + NMS) at batch 1 over 3 independent pass(es) of 64 in-memory frames after 50 warmup frames, at conf=0.25 (accuracy scored separately at conf=0.001)
- Power: INA3221 module rails sampled during each timed pass
- Clocks: pinned -- GPU 1020 of 1020 max; CPU 1728 MHz on 6 core(s); railgate off (already pinned before the sweep started)
- Board idle: 0.9% of all cores busy before the sweep, loadavg 0.48 (enforced, limit 10.0%). CPU-format rows carry `foreign_cpu_pct`, the CPU other processes took during their worst timed pass.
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
| thermal | cpu-thermal 48.0C; gpu-thermal 46.4C; soc0-thermal 45.8C; soc1-thermal 50.9C; soc2-thermal 47.4C; tj-thermal 50.9C | cpu-thermal 52.0C; gpu-thermal 48.9C; soc0-thermal 48.6C; soc1-thermal 54.3C; soc2-thermal 50.5C; tj-thermal 54.3C |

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
| TensorRT | INT8 | INT8 | cuda:0 | 5.4 | 3585.6 | 0.714 | 0.3837 | in-graph end2end NMS | 5.664 | 3.528 | 1.359 | 11.06 | 0.084 | 11.34 | 90.42 | 8.626 | 92.61 | 10.482 | 0.9 | 3 |
| TensorRT | FP16 | FP16 | cuda:0 | 7.3 | 3758.3 | 0.763 | 0.4221 | in-graph end2end NMS | 5.689 | 3.951 | 1.367 | 11.554 | 0.148 | 11.888 | 86.55 | 9.29 | 102.67 | 9.316 | 0.7 | 3 |
| TensorRT | FP32 | FP32 | cuda:0 | 11.0 | 3596.5 | 0.764 | 0.4219 | in-graph end2end NMS | 5.714 | 6.874 | 1.389 | 14.529 | 0.066 | 15.095 | 68.83 | 10.194 | 147.24 | 6.752 | 1.3 | 3 |
| TorchScript | FP32 | - | cuda:0 | 9.7 | 1753.8 | 0.766 | 0.4235 | in-graph end2end NMS | 5.633 | 17.069 | 1.214 | 24.436 | 0.03 | 24.788 | 40.92 | 11.037 | 262.05 | 3.708 | 0.1 | 3 |
| TorchScript | FP16 | - | cuda:0 | 5.1 | 1934.6 | 0.766 | 0.4239 | in-graph end2end NMS | 5.577 | 17.851 | 1.246 | 25.204 | 0.099 | 25.852 | 39.68 | 9.388 | 231.04 | 4.226 | 0.4 | 3 |
| PyTorch | FP32 | - | cuda:0 | 5.1 | 1656.6 | 0.768 | 0.43 | native end2end head | 5.344 | 26.172 | 1.172 | 33.239 | 0.135 | 33.859 | 30.08 | 10.172 | 334.8 | 2.958 | 1.2 | 3 |
| NCNN | FP16 | - | cpu | 4.7 | 1582.9 | 0.778 | 0.4394 | raw head + ultralytics NMS (end2end unsupported by format) | 6.265 | 40.594 | 1.563 | 48.947 | 0.675 | 49.29 | 20.43 | 10.148 | 493.96 | 2.013 | 1.9 | 3 |
| NCNN | FP32 | - | cpu | 9.3 | 1583.0 | 0.777 | 0.4399 | raw head + ultralytics NMS (end2end unsupported by format) | 6.248 | 40.729 | 1.541 | 49.037 | 0.377 | 49.305 | 20.39 | 10.136 | 494.33 | 2.012 | 1.1 | 3 |
| MNN | INT8 | - | cpu | 2.5 | 1645.8 | 0.766 | 0.4237 | in-graph end2end NMS | 6.896 | 64.661 | 0.814 | 73.064 | 0.093 | 73.722 | 13.69 | 9.101 | 664.79 | 1.504 | 0.4 | 3 |
| MNN | FP32 | - | cpu | 9.2 | 1662.7 | 0.763 | 0.4227 | in-graph end2end NMS | 6.829 | 64.756 | 0.785 | 73.072 | 0.067 | 73.64 | 13.69 | 9.109 | 665.51 | 1.502 | 0.4 | 3 |
| MNN | FP16 | - | cpu | 4.7 | 1644.0 | 0.764 | 0.4227 | in-graph end2end NMS | 6.893 | 64.736 | 0.833 | 73.15 | 0.056 | 73.732 | 13.67 | 9.091 | 664.86 | 1.504 | 0.3 | 3 |
| ONNX | INT8 | - | cpu | 2.8 | 2447.6 | 0.74 | 0.4028 | in-graph end2end NMS | 6.653 | 66.751 | 0.68 | 74.832 | 0.313 | 76.296 | 13.36 | 11.826 | 881.11 | 1.13 | 0.9 | 3 |
| ONNX | FP32 | - | cpu | 9.4 | 1668.2 | 0.766 | 0.4235 | in-graph end2end NMS | 6.901 | 68.489 | 0.69 | 76.867 | 0.094 | 78.437 | 13.01 | 11.936 | 913.04 | 1.09 | 0.6 | 3 |
| OpenVINO | FP32 | - | cpu | 9.5 | 1103.6 | 0.766 | 0.4235 | in-graph end2end NMS | 5.367 | 71.169 | 0.697 | 77.804 | 0.142 | 79.176 | 12.85 | 10.821 | 840.64 | 1.188 | 0.8 | 3 |
| OpenVINO | FP16 | - | cpu | 5.0 | 1094.7 | 0.764 | 0.4219 | in-graph end2end NMS | 5.63 | 74.158 | 0.705 | 81.31 | 0.172 | 82.751 | 12.3 | 10.635 | 862.67 | 1.156 | 0.7 | 3 |
| ONNX | FP16 | - | cpu | 4.7 | 1860.6 | 0.767 | 0.4227 | in-graph end2end NMS | 7.134 | 102.21 | 0.653 | 110.714 | 0.17 | 112.488 | 9.03 | 11.627 | 1278.82 | 0.777 | 0.6 | 3 |
| TensorFlow GraphDef | FP32 | - | cpu | 9.4 | 2658.9 | 0.766 | 0.4235 | in-graph end2end NMS | 6.885 | 106.531 | 0.67 | 114.803 | 0.476 | 116.92 | 8.71 | 10.488 | 1197.64 | 0.831 | 1.8 | 3 |
| TensorFlow SavedModel | FP32 | - | cpu | 23.5 | 2397.4 | 0.766 | 0.4235 | in-graph end2end NMS | 6.86 | 108.087 | 0.638 | 116.283 | 0.387 | 119.124 | 8.6 | 10.479 | 1213.17 | 0.821 | 0.4 | 3 |
| OpenVINO | INT8 | - | cpu | 3.2 | 1407.7 | 0.766 | 0.4239 | in-graph end2end NMS | 5.376 | 344.96 | 0.712 | 351.625 | 0.141 | 354.344 | 2.84 | 10.131 | 3558.88 | 0.281 | 0.5 | 3 |

### Accuracy detail

A row's mAP is only comparable to another row with the SAME `nms_path`.
This checkpoint is an end2end model, so formats that can export the
in-graph NMS branch do, and formats that cannot fall back to the raw head
scored at conf=0.001 -- which keeps low-confidence boxes the in-graph NMS
discards, and scores roughly 0.022 mAP50-95 higher for that reason alone.

| Format | precision_requested | nms_path | output_shape | precision(B) | recall(B) | metrics/mAP50(B) | metrics/mAP50-95(B) | calibration_split |
|---|---|---|---|---|---|---|---|---|
| PyTorch | FP32 | native end2end head | - | 0.807 | 0.731 | 0.768 | 0.43 | - |
| TensorRT | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.825 | 0.721 | 0.764 | 0.4219 | - |
| TensorRT | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.828 | 0.715 | 0.763 | 0.4221 | - |
| TensorRT | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.825 | 0.714 | 0.714 | 0.3837 | train |
| MNN | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.814 | 0.729 | 0.763 | 0.4227 | - |
| MNN | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.82 | 0.724 | 0.764 | 0.4227 | - |
| MNN | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.855 | 0.706 | 0.766 | 0.4237 | train |
| NCNN | FP32 | raw head + ultralytics NMS (end2end unsupported by format) | (1, 7, 8400) | 0.835 | 0.73 | 0.777 | 0.4399 | - |
| NCNN | FP16 | raw head + ultralytics NMS (end2end unsupported by format) | (1, 7, 8400) | 0.839 | 0.723 | 0.778 | 0.4394 | - |
| ONNX | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.815 | 0.726 | 0.766 | 0.4235 | - |
| ONNX | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.811 | 0.732 | 0.767 | 0.4227 | - |
| ONNX | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.82 | 0.699 | 0.74 | 0.4028 | train |
| OpenVINO | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.815 | 0.726 | 0.766 | 0.4235 | - |
| OpenVINO | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.814 | 0.726 | 0.764 | 0.4219 | - |
| OpenVINO | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.822 | 0.727 | 0.766 | 0.4239 | train |
| TensorFlow GraphDef | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.815 | 0.726 | 0.766 | 0.4235 | - |
| TensorFlow SavedModel | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.815 | 0.726 | 0.766 | 0.4235 | - |
| TorchScript | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.815 | 0.726 | 0.766 | 0.4235 | - |
| TorchScript | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.835 | 0.713 | 0.766 | 0.4239 | - |

### Ultralytics-reported inference time (for comparison)

The single-pass mean over the scored split that `benchmark()` returns, kept
so this table can be lined up against the older reports. It excludes
preprocessing and NMS and carries no dispersion; `e2e_ms` above is the
number to quote.

| Format | precision_requested | Inference time (ms/im) | FPS | e2e_ms | fps_e2e |
|---|---|---|---|---|---|
| PyTorch | FP32 | 26.83 | 37.27 | 33.239 | 30.08 |
| TensorRT | FP32 | 6.94 | 144.12 | 14.529 | 68.83 |
| TensorRT | FP16 | 3.91 | 255.57 | 11.554 | 86.55 |
| TensorRT | INT8 | 3.61 | 276.71 | 11.06 | 90.42 |
| MNN | FP32 | 64.52 | 15.5 | 73.072 | 13.69 |
| MNN | FP16 | 64.63 | 15.47 | 73.15 | 13.67 |
| MNN | INT8 | 64.34 | 15.54 | 73.064 | 13.69 |
| NCNN | FP32 | 40.51 | 24.68 | 49.037 | 20.39 |
| NCNN | FP16 | 40.82 | 24.5 | 48.947 | 20.43 |
| ONNX | FP32 | 66.59 | 15.02 | 76.867 | 13.01 |
| ONNX | FP16 | 101.38 | 9.86 | 110.714 | 9.03 |
| ONNX | INT8 | 65.64 | 15.23 | 74.832 | 13.36 |
| OpenVINO | FP32 | 67.73 | 14.76 | 77.804 | 12.85 |
| OpenVINO | FP16 | 70.98 | 14.09 | 81.31 | 12.3 |
| OpenVINO | INT8 | 337.03 | 2.97 | 351.625 | 2.84 |
| TensorFlow GraphDef | FP32 | 108.11 | 9.25 | 114.803 | 8.71 |
| TensorFlow SavedModel | FP32 | 109.37 | 9.14 | 116.283 | 8.6 |
| TorchScript | FP32 | 16.76 | 59.67 | 24.436 | 40.92 |
| TorchScript | FP16 | 17.18 | 58.21 | 25.204 | 39.68 |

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
