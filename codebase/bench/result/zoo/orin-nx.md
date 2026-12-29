# Edge benchmark: NVIDIA Jetson Orin NX Engineering Reference Developer Kit Super

- Date: 2026-12-29 15:47 UTC
- Model: `yolo26n-zoo.pt` (md5 ca20e553ef1b)
- Dataset: 229 images / 229 labels, sha256 77a1ac6415c4
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cuda:0
- Protocol: accuracy from one Ultralytics `benchmark()` validation pass; latency end-to-end (preprocess + inference + NMS) at batch 1 over 3 independent pass(es) of 64 in-memory frames after 50 warmup frames, at conf=0.25 (accuracy scored separately at conf=0.001)
- Power: INA3221 module rails sampled during each timed pass
- Clocks: pinned -- GPU 1173 of 1173 max; CPU 1984 MHz on 8 core(s); railgate off (already pinned before the sweep started)
- Board idle: 0.5% of all cores busy before the sweep, loadavg 0.69 (enforced, limit 10.0%). CPU-format rows carry `foreign_cpu_pct`, the CPU other processes took during their worst timed pass.
- Cooldown: board held under 57.7C (auto: idle 54.7C + 3.0C margin) before each pair and each pass, max 180s wait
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
| thermal | cpu-thermal 54.7C; gpu-thermal 51.9C; cv0-thermal 50.6C; cv1-thermal 50.6C; cv2-thermal 46.5C; soc0-thermal 51.4C; soc1-thermal 49.0C; soc2-thermal 48.9C; tj-thermal 54.7C | cpu-thermal 56.9C; gpu-thermal 54.4C; cv0-thermal 52.7C; cv1-thermal 53.0C; cv2-thermal 48.8C; soc0-thermal 53.8C; soc1-thermal 51.5C; soc2-thermal 51.2C; tj-thermal 56.9C |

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
| TensorRT | INT8 | INT8 | cuda:0 | 5.4 | 3602.0 | 0.727 | 0.3937 | in-graph end2end NMS | 5.113 | 3.113 | 1.202 | 9.894 | 0.004 | 10.037 | 101.07 | 11.177 | 103.85 | 9.043 | 0.4 | 3 |
| TensorRT | FP16 | FP16 | cuda:0 | 7.5 | 3861.3 | 0.764 | 0.4225 | in-graph end2end NMS | 5.068 | 3.46 | 1.169 | 10.166 | 0.052 | 10.437 | 98.37 | 10.846 | 106.66 | 9.07 | 0.4 | 3 |
| TensorRT | FP32 | FP32 | cuda:0 | 11.1 | 3601.4 | 0.764 | 0.422 | in-graph end2end NMS | 5.076 | 6.256 | 1.206 | 13.004 | 0.051 | 13.277 | 76.9 | 12.47 | 157.84 | 6.166 | 0.2 | 3 |
| TorchScript | FP32 | - | cuda:0 | 9.7 | 1760.6 | 0.766 | 0.4235 | in-graph end2end NMS | 5.039 | 15.517 | 1.124 | 22.13 | 0.084 | 22.592 | 45.19 | 14.474 | 317.6 | 3.122 | 2.0 | 3 |
| TorchScript | FP16 | - | cuda:0 | 5.1 | 1943.6 | 0.766 | 0.4239 | in-graph end2end NMS | 4.942 | 16.002 | 1.103 | 22.5 | 0.035 | 22.749 | 44.44 | 11.974 | 262.71 | 3.712 | 1.1 | 3 |
| PyTorch | FP32 | - | cuda:0 | 5.1 | 1673.0 | 0.768 | 0.43 | native end2end head | 4.595 | 23.165 | 1.051 | 29.298 | 0.086 | 29.672 | 34.13 | 12.072 | 347.24 | 2.827 | 0.7 | 3 |
| NCNN | FP32 | - | cpu | 9.3 | 1589.8 | 0.777 | 0.4399 | raw head + ultralytics NMS (end2end unsupported by format) | 5.489 | 28.751 | 1.442 | 36.179 | 0.592 | 36.664 | 27.64 | 12.881 | 465.75 | 2.146 | 0.4 | 3 |
| NCNN | FP16 | - | cpu | 4.7 | 1592.7 | 0.778 | 0.4394 | raw head + ultralytics NMS (end2end unsupported by format) | 5.591 | 29.307 | 1.469 | 36.879 | 0.974 | 37.306 | 27.12 | 12.835 | 470.64 | 2.113 | 1.2 | 3 |
| MNN | FP32 | - | cpu | 9.2 | 1659.2 | 0.763 | 0.4227 | in-graph end2end NMS | 6.096 | 44.35 | 0.615 | 51.705 | 0.04 | 52.374 | 19.34 | 11.41 | 586.58 | 1.695 | 0.3 | 3 |
| MNN | INT8 | - | cpu | 2.5 | 1651.6 | 0.766 | 0.4237 | in-graph end2end NMS | 6.055 | 44.467 | 0.623 | 51.789 | 0.041 | 52.322 | 19.31 | 11.437 | 591.69 | 1.688 | 0.3 | 3 |
| MNN | FP16 | - | cpu | 4.7 | 1659.5 | 0.764 | 0.4227 | in-graph end2end NMS | 6.221 | 44.314 | 0.652 | 51.823 | 0.066 | 52.537 | 19.3 | 11.405 | 587.51 | 1.692 | 0.6 | 3 |
| OpenVINO | FP32 | - | cpu | 9.5 | 1108.6 | 0.766 | 0.4235 | in-graph end2end NMS | 4.857 | 49.389 | 0.678 | 55.433 | 0.419 | 56.446 | 18.04 | 14.156 | 779.97 | 1.274 | 0.8 | 3 |
| ONNX | FP32 | - | cpu | 9.4 | 1670.4 | 0.766 | 0.4235 | in-graph end2end NMS | 6.124 | 49.735 | 0.654 | 57.288 | 0.308 | 58.553 | 17.46 | 16.304 | 923.4 | 1.071 | 0.6 | 3 |
| OpenVINO | FP16 | - | cpu | 5.0 | 1095.8 | 0.764 | 0.4219 | in-graph end2end NMS | 4.794 | 52.702 | 0.646 | 58.88 | 0.391 | 59.822 | 16.98 | 13.839 | 806.99 | 1.227 | 1.0 | 3 |
| ONNX | INT8 | - | cpu | 2.8 | 2478.5 | 0.744 | 0.4031 | in-graph end2end NMS | 6.173 | 51.556 | 0.606 | 59.107 | 0.08 | 60.011 | 16.92 | 16.09 | 939.83 | 1.051 | 0.8 | 3 |
| ONNX | FP16 | - | cpu | 4.7 | 1863.2 | 0.767 | 0.4227 | in-graph end2end NMS | 6.427 | 76.547 | 0.708 | 84.337 | 0.234 | 85.452 | 11.86 | 15.941 | 1338.89 | 0.744 | 0.6 | 3 |
| TensorFlow GraphDef | FP32 | - | cpu | 9.4 | 2630.1 | 0.766 | 0.4235 | in-graph end2end NMS | 6.1 | 81.954 | 0.597 | 89.283 | 0.701 | 91.126 | 11.2 | 13.279 | 1180.92 | 0.843 | 2.0 | 3 |
| TensorFlow SavedModel | FP32 | - | cpu | 23.5 | 2434.3 | 0.766 | 0.4235 | in-graph end2end NMS | 6.106 | 83.075 | 0.634 | 90.475 | 0.627 | 92.027 | 11.05 | 13.215 | 1192.91 | 0.836 | 0.5 | 3 |
| OpenVINO | INT8 | - | cpu | 3.2 | 1411.7 | 0.765 | 0.4255 | in-graph end2end NMS | 4.774 | 229.934 | 0.622 | 235.871 | 0.455 | 238.729 | 4.24 | 13.715 | 3228.82 | 0.309 | 0.6 | 3 |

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
| TensorRT | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.834 | 0.717 | 0.764 | 0.4225 | - |
| TensorRT | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.812 | 0.717 | 0.727 | 0.3937 | train |
| MNN | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.814 | 0.729 | 0.763 | 0.4227 | - |
| MNN | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.82 | 0.724 | 0.764 | 0.4227 | - |
| MNN | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.855 | 0.706 | 0.766 | 0.4237 | train |
| NCNN | FP32 | raw head + ultralytics NMS (end2end unsupported by format) | (1, 7, 8400) | 0.835 | 0.73 | 0.777 | 0.4399 | - |
| NCNN | FP16 | raw head + ultralytics NMS (end2end unsupported by format) | (1, 7, 8400) | 0.839 | 0.723 | 0.778 | 0.4394 | - |
| ONNX | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.815 | 0.726 | 0.766 | 0.4235 | - |
| ONNX | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.811 | 0.732 | 0.767 | 0.4227 | - |
| ONNX | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.83 | 0.7 | 0.744 | 0.4031 | train |
| OpenVINO | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.815 | 0.726 | 0.766 | 0.4235 | - |
| OpenVINO | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.814 | 0.726 | 0.764 | 0.4219 | - |
| OpenVINO | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.853 | 0.713 | 0.765 | 0.4255 | train |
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
| PyTorch | FP32 | 24.13 | 41.44 | 29.298 | 34.13 |
| TensorRT | FP32 | 6.35 | 157.55 | 13.004 | 76.9 |
| TensorRT | FP16 | 3.56 | 280.96 | 10.166 | 98.37 |
| TensorRT | INT8 | 3.24 | 308.85 | 9.894 | 101.07 |
| MNN | FP32 | 44.27 | 22.59 | 51.705 | 19.34 |
| MNN | FP16 | 44.4 | 22.52 | 51.823 | 19.3 |
| MNN | INT8 | 44.5 | 22.47 | 51.789 | 19.31 |
| NCNN | FP32 | 28.75 | 34.78 | 36.179 | 27.64 |
| NCNN | FP16 | 28.27 | 35.37 | 36.879 | 27.12 |
| ONNX | FP32 | 48.38 | 20.67 | 57.288 | 17.46 |
| ONNX | FP16 | 75.88 | 13.18 | 84.337 | 11.86 |
| ONNX | INT8 | 50.63 | 19.75 | 59.107 | 16.92 |
| OpenVINO | FP32 | 47.68 | 20.97 | 55.433 | 18.04 |
| OpenVINO | FP16 | 50.41 | 19.84 | 58.88 | 16.98 |
| OpenVINO | INT8 | 224.4 | 4.46 | 235.871 | 4.24 |
| TensorFlow GraphDef | FP32 | 83.32 | 12.0 | 89.283 | 11.2 |
| TensorFlow SavedModel | FP32 | 84.66 | 11.81 | 90.475 | 11.05 |
| TorchScript | FP32 | 14.99 | 66.72 | 22.13 | 45.19 |
| TorchScript | FP16 | 15.63 | 63.96 | 22.5 | 44.44 |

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
| TensorFlow SavedModel | INT8 | cpu | worker killed by signal 15 before producing a row. Almost always the OOM killer on this board: check `journalctl -k | grep -i "killed process"`. Exclude the pair with --skip-pair saved_model:8. | - |
