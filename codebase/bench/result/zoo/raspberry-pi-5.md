# Edge benchmark: Raspberry Pi 5 Model B Rev 1.0

- Date: 2026-12-29 14:13 UTC
- Model: `yolo26n-zoo.pt` (md5 ca20e553ef1b)
- Dataset: 229 images / 229 labels, sha256 77a1ac6415c4
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cpu
- Protocol: accuracy from one Ultralytics `benchmark()` validation pass; latency end-to-end (preprocess + inference + NMS) at batch 1 over 3 independent pass(es) of 64 in-memory frames after 50 warmup frames, at conf=0.25 (accuracy scored separately at conf=0.001)
- Power: INA3221 module rails sampled during each timed pass
- Clocks: pinned -- CPU 2400 MHz on 4 core(s) (already pinned before the sweep started)
- Board idle: 0.1% of all cores busy before the sweep, loadavg 0.14 (enforced, limit 10.0%). CPU-format rows carry `foreign_cpu_pct`, the CPU other processes took during their worst timed pass.
- Cooldown: board held under 37.8C (auto: idle 34.8C + 3.0C margin) before each pair and each pass, max 180s wait
- Stack: ultralytics 8.4.129 | torch 2.13.0 | onnxruntime 1.30.0 | cuda 13.0

## Board state

| field | before | after |
|---|---|---|
| clocks | pinned -- CPU 2400 MHz on 4 core(s) | pinned -- CPU 2400 MHz on 4 core(s) |
| cpu_governor | performance | performance |
| cpu_mhz | 2400 | 2400 |
| thermal | cpu-thermal 34.8C | cpu-thermal 40.8C |
| throttled | 0x0 | 0x80000 |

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
| NCNN | FP16 | - | cpu | 4.7 | 969.3 | 0.776 | 0.4386 | raw head + ultralytics NMS (end2end unsupported by format) | 3.285 | 58.414 | 1.09 | 63.149 | 0.346 | 62.627 | 15.84 | - | - | - | 0.1 | 3 |
| NCNN | FP32 | - | cpu | 9.3 | 973.0 | 0.777 | 0.4378 | raw head + ultralytics NMS (end2end unsupported by format) | 3.287 | 58.778 | 1.122 | 63.546 | 0.892 | 63.114 | 15.74 | - | - | - | 0.5 | 3 |
| MNN | FP32 | - | cpu | 9.2 | 974.4 | 0.764 | 0.4214 | in-graph end2end NMS | 3.543 | 85.423 | 0.464 | 89.872 | 0.016 | 90.156 | 11.13 | - | - | - | 0.1 | 3 |
| MNN | FP16 | - | cpu | 4.7 | 963.9 | 0.765 | 0.4219 | in-graph end2end NMS | 3.58 | 85.435 | 0.464 | 89.932 | 0.026 | 90.194 | 11.12 | - | - | - | 0.3 | 3 |
| MNN | INT8 | - | cpu | 2.5 | 958.0 | 0.766 | 0.4229 | in-graph end2end NMS | 3.556 | 85.675 | 0.492 | 90.174 | 0.02 | 90.473 | 11.09 | - | - | - | 0.2 | 3 |
| OpenVINO | FP16 | - | cpu | 5.0 | 1018.8 | 0.765 | 0.4224 | in-graph end2end NMS | 2.664 | 90.712 | 0.455 | 94.242 | 0.012 | 94.671 | 10.61 | - | - | - | 0.7 | 3 |
| OpenVINO | FP32 | - | cpu | 9.5 | 1029.4 | 0.765 | 0.4222 | in-graph end2end NMS | 3.502 | 89.909 | 0.512 | 94.305 | 0.077 | 94.775 | 10.6 | - | - | - | 0.3 | 3 |
| ONNX | FP32 | - | cpu | 9.4 | 994.6 | 0.765 | 0.4222 | in-graph end2end NMS | 5.435 | 118.893 | 0.468 | 125.259 | 0.161 | 126.224 | 7.98 | - | - | - | 0.2 | 3 |
| ONNX | INT8 | - | cpu | 2.8 | 1770.2 | 0.744 | 0.4074 | in-graph end2end NMS | 5.565 | 122.103 | 0.484 | 128.658 | 0.35 | 129.942 | 7.77 | - | - | - | 0.3 | 3 |
| ExecuTorch | FP32 | - | cpu | 9.3 | 1040.0 | 0.774 | 0.4388 | raw head + ultralytics NMS (end2end unsupported by format) | 3.538 | 125.324 | 1.136 | 130.439 | 0.2 | 131.375 | 7.67 | - | - | - | 0.4 | 3 |
| ONNX | FP16 | - | cpu | 4.7 | 980.2 | 0.765 | 0.4236 | in-graph end2end NMS | 5.524 | 152.387 | 0.494 | 158.902 | 0.176 | 160.737 | 6.29 | - | - | - | 0.2 | 3 |
| PyTorch | FP32 | - | cpu | 5.1 | 835.6 | 0.768 | 0.4303 | native end2end head | 2.553 | 248.529 | 0.415 | 251.92 | 1.463 | 256.636 | 3.97 | - | - | - | 0.5 | 3 |
| TorchScript | FP32 | - | cpu | 9.7 | 900.0 | 0.765 | 0.4222 | in-graph end2end NMS | 3.342 | 331.565 | 0.426 | 335.705 | 0.533 | 340.352 | 2.98 | - | - | - | - | 3 |

### Accuracy detail

A row's mAP is only comparable to another row with the SAME `nms_path`.
This checkpoint is an end2end model, so formats that can export the
in-graph NMS branch do, and formats that cannot fall back to the raw head
scored at conf=0.001 -- which keeps low-confidence boxes the in-graph NMS
discards, and scores roughly 0.022 mAP50-95 higher for that reason alone.

| Format | precision_requested | nms_path | output_shape | precision(B) | recall(B) | metrics/mAP50(B) | metrics/mAP50-95(B) | calibration_split |
|---|---|---|---|---|---|---|---|---|
| PyTorch | FP32 | native end2end head | - | 0.82 | 0.723 | 0.768 | 0.4303 | - |
| ExecuTorch | FP32 | raw head + ultralytics NMS (end2end unsupported by format) | (1, 7, 8400) | 0.844 | 0.718 | 0.774 | 0.4388 | - |
| MNN | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.842 | 0.715 | 0.764 | 0.4214 | - |
| MNN | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.825 | 0.721 | 0.765 | 0.4219 | - |
| MNN | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.863 | 0.702 | 0.766 | 0.4229 | train |
| NCNN | FP32 | raw head + ultralytics NMS (end2end unsupported by format) | (1, 7, 8400) | 0.832 | 0.729 | 0.777 | 0.4378 | - |
| NCNN | FP16 | raw head + ultralytics NMS (end2end unsupported by format) | (1, 7, 8400) | 0.839 | 0.721 | 0.776 | 0.4386 | - |
| ONNX | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.855 | 0.712 | 0.765 | 0.4222 | - |
| ONNX | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.849 | 0.713 | 0.765 | 0.4236 | - |
| ONNX | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.881 | 0.667 | 0.744 | 0.4074 | train |
| OpenVINO | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.855 | 0.712 | 0.765 | 0.4222 | - |
| OpenVINO | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.855 | 0.711 | 0.765 | 0.4224 | - |
| TorchScript | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.855 | 0.712 | 0.765 | 0.4222 | - |

### Ultralytics-reported inference time (for comparison)

The single-pass mean over the scored split that `benchmark()` returns, kept
so this table can be lined up against the older reports. It excludes
preprocessing and NMS and carries no dispersion; `e2e_ms` above is the
number to quote.

| Format | precision_requested | Inference time (ms/im) | FPS | e2e_ms | fps_e2e |
|---|---|---|---|---|---|
| PyTorch | FP32 | 255.87 | 3.91 | 251.92 | 3.97 |
| ExecuTorch | FP32 | 126.7 | 7.89 | 130.439 | 7.67 |
| MNN | FP32 | 85.21 | 11.74 | 89.872 | 11.13 |
| MNN | FP16 | 85.78 | 11.66 | 89.932 | 11.12 |
| MNN | INT8 | 85.12 | 11.75 | 90.174 | 11.09 |
| NCNN | FP32 | 58.46 | 17.1 | 63.546 | 15.74 |
| NCNN | FP16 | 58.93 | 16.97 | 63.149 | 15.84 |
| ONNX | FP32 | 119.53 | 8.37 | 125.259 | 7.98 |
| ONNX | FP16 | 153.41 | 6.52 | 158.902 | 6.29 |
| ONNX | INT8 | 122.19 | 8.18 | 128.658 | 7.77 |
| OpenVINO | FP32 | 89.33 | 11.19 | 94.305 | 10.6 |
| OpenVINO | FP16 | 90.27 | 11.08 | 94.242 | 10.61 |
| TorchScript | FP32 | 334.08 | 2.99 | 335.705 | 2.98 |

## Pairs that produced no row

| Format | precision_requested | backend_device | error | latency_error |
|---|---|---|---|---|
| CoreML | FP32 | cpu | CoreML export only supported on macOS and non-aarch64 Linux | - |
| CoreML | FP16 | cpu | CoreML export only supported on macOS and non-aarch64 Linux | - |
| CoreML | INT8 | cpu | CoreML export only supported on macOS and non-aarch64 Linux | - |
| TensorFlow Edge TPU | FP32 | cpu | Edge TPU export only supported on non-aarch64 Linux | - |
| TensorFlow Edge TPU | INT8 | cpu | Edge TPU export only supported on non-aarch64 Linux | - |
| TensorRT | FP32 | cpu | inference not supported on CPU | - |
| TensorRT | FP16 | cpu | inference not supported on CPU | - |
| TensorRT | INT8 | cpu | inference not supported on CPU | - |
| IMX | FP32 | cpu | IMX only supported for YOLOv8n and YOLO11n | - |
| IMX | INT8 | cpu | IMX only supported for YOLOv8n and YOLO11n | - |
| LiteRT | FP32 | cpu | LiteRT benchmark only supported on Linux x86 and macOS | - |
| LiteRT | INT8 | cpu | LiteRT benchmark only supported on Linux x86 and macOS | - |
| OpenVINO | INT8 | cpu | No module named 'nncf' | - |
| PaddlePaddle | FP32 | cpu | No module named 'x2paddle' | - |
| TensorFlow GraphDef | FP32 | cpu | ❌  Download failure for https://github.com/ultralytics/assets/releases/download/v8.4.0/calibration_image_sample_data_20x128x128x3_float32.npy.zip. Environment may be offline. | - |
| TensorFlow SavedModel | FP32 | cpu | ❌  Download failure for https://github.com/ultralytics/assets/releases/download/v8.4.0/calibration_image_sample_data_20x128x128x3_float32.npy.zip. Environment may be offline. | - |
| TensorFlow SavedModel | INT8 | cpu | worker killed by signal 9 before producing a row. Almost always the OOM killer on this board: check `journalctl -k | grep -i "killed process"`. Exclude the pair with --skip-pair saved_model:8. | - |
| TorchScript | FP16 | cpu | FP16 TorchScript export is only supported on GPU, i.e. use device=0. | - |
