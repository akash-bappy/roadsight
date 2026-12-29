# Edge benchmark: NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super

- Date: 2026-12-29 13:03 UTC
- Model: `yolo26n-zoo.pt` (md5 ca20e553ef1b)
- Dataset: 229 images / 229 labels, sha256 77a1ac6415c4
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cuda:0
- Protocol: accuracy from one Ultralytics `benchmark()` validation pass; latency end-to-end (preprocess + inference + NMS) at batch 1 over 3 independent pass(es) of 64 in-memory frames after 50 warmup frames, at conf=0.25 (accuracy scored separately at conf=0.001)
- Power: INA3221 module rails sampled during each timed pass
- Clocks: pinned -- GPU 1020 of 1020 max; CPU 1728 MHz on 6 core(s); railgate off (already pinned before the sweep started)
- Board idle: 0.8% of all cores busy before the sweep, loadavg 1.25 (enforced, limit 10.0%). CPU-format rows carry `foreign_cpu_pct`, the CPU other processes took during their worst timed pass.
- Cooldown: board held under 56.0C (auto: idle 53.0C + 3.0C margin) before each pair and each pass, max 180s wait
- Stack: ultralytics 8.4.126 | torch 2.13.0 | tensorrt 10.16.2.10 | onnxruntime 1.30.0 | cuda 13.0

## Board state

| field | before | after |
|---|---|---|
| clocks | pinned -- GPU 1020 of 1020 max; CPU 1728 MHz on 6 core(s); railgate off | pinned -- GPU 1020 of 1020 max; CPU 1728 MHz on 6 core(s); railgate off |
| cpu_governor | schedutil | schedutil |
| cpu_mhz | 1728 | 1728 |
| gpu_governor | nvhost_podgov | nvhost_podgov |
| gpu_mhz | 1020 of 1020 max | 1020 of 1020 max |
| power_mode | NV Power Mode: MAXN_SUPER 2 | NV Power Mode: MAXN_SUPER 2 |
| thermal | cpu-thermal 49.7C; gpu-thermal 47.4C; soc0-thermal 47.6C; soc1-thermal 52.8C; soc2-thermal 48.8C; tj-thermal 52.8C | cpu-thermal 53.4C; gpu-thermal 50.2C; soc0-thermal 49.8C; soc1-thermal 55.6C; soc2-thermal 51.9C; tj-thermal 55.6C |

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
| TensorRT | FP16 | FP16 | cuda:0 | 7.9 | 3704.5 | 0.764 | 0.4226 | in-graph end2end NMS | 5.66 | 4.24 | 1.343 | 11.777 | 0.072 | 12.057 | 84.91 | 10.337 | 114.06 | 8.214 | 2.4 | 3 |
| TensorRT | INT8 | INT8 | cuda:0 | 5.1 | 3183.9 | 0.72 | 0.394 | in-graph end2end NMS | 5.701 | 4.573 | 1.355 | 12.156 | 0.01 | 12.32 | 82.27 | 10.305 | 122.54 | 7.983 | 0.4 | 3 |
| TensorRT | FP32 | FP32 | cuda:0 | 11.1 | 3598.1 | 0.764 | 0.422 | in-graph end2end NMS | 5.676 | 7.464 | 1.339 | 15.007 | 0.064 | 15.444 | 66.63 | 11.268 | 162.63 | 5.914 | 0.3 | 3 |
| TorchScript | FP32 | - | cuda:0 | 9.7 | 1752.9 | 0.766 | 0.4235 | in-graph end2end NMS | 5.706 | 17.531 | 1.264 | 25.006 | 0.329 | 25.651 | 39.99 | 12.289 | 302.53 | 3.254 | 1.6 | 3 |
| TorchScript | FP16 | - | cuda:0 | 5.1 | 1938.0 | 0.766 | 0.4239 | in-graph end2end NMS | 5.599 | 18.291 | 1.259 | 25.662 | 0.189 | 26.351 | 38.97 | 10.351 | 263.5 | 3.765 | 0.3 | 3 |
| PyTorch | FP32 | - | cuda:0 | 5.1 | 1655.7 | 0.768 | 0.43 | native end2end head | 5.302 | 26.19 | 1.224 | 33.269 | 0.066 | 33.645 | 30.06 | 10.716 | 355.59 | 2.805 | 1.2 | 3 |
| NCNN | FP32 | - | cpu | 9.3 | 1527.1 | 0.777 | 0.4399 | raw head + ultralytics NMS (end2end unsupported by format) | 6.327 | 40.915 | 1.511 | 49.288 | 0.487 | 50.008 | 20.29 | 10.484 | 511.16 | 1.935 | 1.5 | 3 |
| NCNN | FP16 | - | cpu | 4.7 | 1527.8 | 0.778 | 0.4394 | raw head + ultralytics NMS (end2end unsupported by format) | 6.435 | 40.87 | 1.598 | 49.432 | 0.499 | 50.45 | 20.23 | 10.516 | 511.99 | 1.924 | 1.2 | 3 |
| MNN | FP16 | - | cpu | 4.7 | 1583.8 | 0.764 | 0.4227 | in-graph end2end NMS | 6.882 | 64.592 | 0.764 | 72.872 | 0.012 | 73.444 | 13.72 | 9.556 | 696.23 | 1.436 | 0.4 | 3 |
| MNN | FP32 | - | cpu | 9.2 | 1595.9 | 0.763 | 0.4227 | in-graph end2end NMS | 6.876 | 64.748 | 0.847 | 73.094 | 0.171 | 73.86 | 13.68 | 9.552 | 698.08 | 1.432 | 0.4 | 3 |
| MNN | INT8 | - | cpu | 2.5 | 1588.2 | 0.766 | 0.4237 | in-graph end2end NMS | 6.829 | 64.822 | 0.844 | 73.16 | 0.007 | 73.699 | 13.67 | 9.578 | 700.61 | 1.427 | 0.5 | 3 |
| ONNX | INT8 | - | cpu | 2.8 | 2393.1 | 0.74 | 0.4028 | in-graph end2end NMS | 6.679 | 66.828 | 0.8 | 75.04 | 0.293 | 76.513 | 13.33 | 12.176 | 905.79 | 1.095 | 0.9 | 3 |
| ONNX | FP32 | - | cpu | 9.4 | 1610.6 | 0.766 | 0.4235 | in-graph end2end NMS | 6.895 | 69.117 | 0.666 | 77.457 | 0.111 | 79.048 | 12.91 | 12.268 | 940.86 | 1.052 | 0.8 | 3 |
| OpenVINO | FP32 | - | cpu | 9.5 | 1058.2 | 0.766 | 0.4235 | in-graph end2end NMS | 5.309 | 71.502 | 0.685 | 78.052 | 0.021 | 79.751 | 12.81 | 11.141 | 863.84 | 1.15 | 1.0 | 3 |
| OpenVINO | FP16 | - | cpu | 5.0 | 1044.3 | 0.764 | 0.4219 | in-graph end2end NMS | 5.608 | 74.754 | 0.691 | 81.835 | 0.235 | 83.833 | 12.22 | 10.964 | 892.53 | 1.115 | 1.7 | 3 |
| ONNX | FP16 | - | cpu | 4.7 | 1807.9 | 0.767 | 0.4227 | in-graph end2end NMS | 7.047 | 102.791 | 0.66 | 111.165 | 0.46 | 112.473 | 9.0 | 12.005 | 1328.46 | 0.749 | 0.8 | 3 |
| TensorFlow GraphDef | FP32 | - | cpu | 9.4 | 2603.4 | 0.766 | 0.4235 | in-graph end2end NMS | 6.895 | 107.809 | 0.639 | 116.076 | 0.845 | 119.561 | 8.62 | 10.792 | 1245.97 | 0.798 | 0.7 | 3 |
| TensorFlow SavedModel | FP32 | - | cpu | 23.5 | 2375.0 | 0.766 | 0.4235 | in-graph end2end NMS | 6.972 | 108.346 | 0.654 | 116.644 | 0.686 | 119.418 | 8.57 | 10.778 | 1252.06 | 0.795 | 1.2 | 3 |
| OpenVINO | INT8 | - | cpu | 3.2 | 1364.0 | 0.764 | 0.4206 | in-graph end2end NMS | 5.435 | 348.727 | 0.695 | 355.442 | 0.283 | 358.731 | 2.81 | 10.569 | 3751.0 | 0.266 | 0.7 | 3 |

### Accuracy detail

A row's mAP is only comparable to another row with the SAME `nms_path`.
This checkpoint is an end2end model, so formats that can export the
in-graph NMS branch do, and formats that cannot fall back to the raw head
scored at conf=0.001 -- which keeps low-confidence boxes the in-graph NMS
discards, and scores roughly 0.022 mAP50-95 higher for that reason alone.

| Format | precision_requested | nms_path | output_shape | precision(B) | recall(B) | metrics/mAP50(B) | metrics/mAP50-95(B) | calibration_split |
|---|---|---|---|---|---|---|---|---|
| PyTorch | FP32 | native end2end head | - | 0.807 | 0.731 | 0.768 | 0.43 | - |
| TensorRT | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.825 | 0.721 | 0.764 | 0.422 | - |
| TensorRT | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.816 | 0.727 | 0.764 | 0.4226 | - |
| TensorRT | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.804 | 0.7 | 0.72 | 0.394 | train |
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
| OpenVINO | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.825 | 0.715 | 0.764 | 0.4206 | train |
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
| PyTorch | FP32 | 27.18 | 36.79 | 33.269 | 30.06 |
| TensorRT | FP32 | 7.55 | 132.45 | 15.007 | 66.63 |
| TensorRT | FP16 | 4.33 | 230.96 | 11.777 | 84.91 |
| TensorRT | INT8 | 4.66 | 214.71 | 12.156 | 82.27 |
| MNN | FP32 | 64.55 | 15.49 | 73.094 | 13.68 |
| MNN | FP16 | 64.51 | 15.5 | 72.872 | 13.72 |
| MNN | INT8 | 64.55 | 15.49 | 73.16 | 13.67 |
| NCNN | FP32 | 40.89 | 24.45 | 49.288 | 20.29 |
| NCNN | FP16 | 41.05 | 24.36 | 49.432 | 20.23 |
| ONNX | FP32 | 67.3 | 14.86 | 77.457 | 12.91 |
| ONNX | FP16 | 101.72 | 9.83 | 111.165 | 9.0 |
| ONNX | INT8 | 66.06 | 15.14 | 75.04 | 13.33 |
| OpenVINO | FP32 | 68.3 | 14.64 | 78.052 | 12.81 |
| OpenVINO | FP16 | 71.61 | 13.96 | 81.835 | 12.22 |
| OpenVINO | INT8 | 341.54 | 2.93 | 355.442 | 2.81 |
| TensorFlow GraphDef | FP32 | 108.44 | 9.22 | 116.076 | 8.62 |
| TensorFlow SavedModel | FP32 | 109.31 | 9.15 | 116.644 | 8.57 |
| TorchScript | FP32 | 16.96 | 58.96 | 25.006 | 39.99 |
| TorchScript | FP16 | 17.83 | 56.09 | 25.662 | 38.97 |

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
