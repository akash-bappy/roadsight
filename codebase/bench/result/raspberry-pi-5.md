# Edge benchmark: Raspberry Pi 5 Model B Rev 1.0

- Date: 2026-09-22 15:00 UTC
- Model: `best.pt` (md5 7dc03b7fa9b5)
- Dataset: 229 images / 229 labels, sha256 4ae892273aae
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cpu
- Protocol: accuracy from one Ultralytics `benchmark()` validation pass; latency end-to-end (preprocess + inference + NMS) at batch 1 over 3 independent pass(es) of 64 in-memory frames after 50 warmup frames, at conf=0.25 (accuracy scored separately at conf=0.001)
- Power: INA3221 module rails sampled during each timed pass
- Cooldown: board held under 55.9C (auto: idle 52.9C + 3.0C margin) before each pair and each pass, max 180s wait
- Stack: ultralytics 8.4.145 | torch 2.14.0 | onnxruntime 1.30.0 | cuda 13.0

## Board state

| field | before | after |
|---|---|---|
| cpu_governor | ondemand | ondemand |
| cpu_mhz | 2400 | 2400 |
| thermal | cpu-thermal 52.9C | cpu-thermal 59.5C |

## Deployment results

Latency is end to end at batch 1: preprocess + inference + NMS. `e2e_sd` is
the spread BETWEEN pass means -- two formats closer together than that are
not distinguishable by this run. `p90` follows the MLPerf single-stream
convention and is the worst pass's p90.

| Format | precision_requested | precision_applied | backend_device | Size (MB) | peak_rss_mb | metrics/mAP50(B) | metrics/mAP50-95(B) | nms_path | pre_ms | infer_ms | nms_ms | e2e_ms | e2e_sd | e2e_p90 | fps_e2e | power_w | mJ/frame | FPS/W | n_passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NCNN | FP32 | - | cpu | 9.3 | 995.0 | 0.797 | 0.4518 | raw head + ultralytics NMS | 4.443 | 61.783 | 1.058 | 67.831 | 0.162 | 79.664 | 14.74 | - | - | - | 3 |
| NCNN | FP16 | - | cpu | 4.7 | 994.5 | 0.797 | 0.4535 | raw head + ultralytics NMS | 4.64 | 62.017 | 1.128 | 68.343 | 0.976 | 79.356 | 14.63 | - | - | - | 3 |
| OpenVINO | FP32 | - | cpu | 9.5 | 1050.9 | 0.797 | 0.452 | raw head + ultralytics NMS | 4.416 | 96.399 | 1.205 | 102.398 | 9.431 | 124.113 | 9.77 | - | - | - | 3 |
| OpenVINO | FP16 | - | cpu | 5.0 | 1035.9 | 0.798 | 0.4517 | raw head + ultralytics NMS | 3.856 | 97.201 | 1.281 | 102.881 | 9.599 | 124.481 | 9.72 | - | - | - | 3 |
| ExecuTorch | FP32 | - | cpu | 9.3 | 1044.8 | 0.797 | 0.452 | raw head + ultralytics NMS | 4.159 | 128.546 | 1.088 | 134.172 | 5.683 | 150.639 | 7.45 | - | - | - | 3 |
| ONNX | FP32 | - | cpu | 9.3 | 1013.7 | 0.797 | 0.452 | raw head + ultralytics NMS | 10.699 | 127.848 | 2.916 | 141.967 | 11.279 | 166.773 | 7.04 | - | - | - | 3 |
| ONNX | INT8 | - | cpu | 2.8 | 1794.2 | 0.797 | 0.4402 | raw head + ultralytics NMS | 10.978 | 129.785 | 2.914 | 144.207 | 10.535 | 166.538 | 6.93 | - | - | - | 3 |
| ONNX | FP16 | - | cpu | 4.7 | 1000.5 | 0.797 | 0.4508 | raw head + ultralytics NMS | 10.859 | 164.239 | 2.888 | 178.548 | 13.717 | 207.58 | 5.6 | - | - | - | 3 |
| PyTorch | FP32 | - | cpu | 5.1 | 886.1 | 0.797 | 0.452 | raw head + ultralytics NMS | 2.976 | 245.645 | 0.798 | 249.989 | 0.108 | 253.114 | 4.0 | - | - | - | 3 |
| TorchScript | FP32 | - | cpu | 9.6 | 917.9 | 0.797 | 0.452 | raw head + ultralytics NMS | 4.029 | 339.174 | 0.907 | 344.503 | 0.641 | 347.976 | 2.9 | - | - | - | 3 |

### Accuracy detail

A row's mAP is only comparable to another row with the SAME `nms_path`.
This checkpoint is an end2end model, so formats that can export the
in-graph NMS branch do, and formats that cannot fall back to the raw head
scored at conf=0.001 -- which keeps low-confidence boxes the in-graph NMS
discards, and scores roughly 0.022 mAP50-95 higher for that reason alone.

| Format | precision_requested | nms_path | output_shape | precision(B) | recall(B) | metrics/mAP50(B) | metrics/mAP50-95(B) | calibration_split |
|---|---|---|---|---|---|---|---|---|
| PyTorch | FP32 | raw head + ultralytics NMS | - | 0.87 | 0.748 | 0.797 | 0.452 | - |
| ExecuTorch | FP32 | raw head + ultralytics NMS | (1, 7, 8400) | 0.87 | 0.748 | 0.797 | 0.452 | - |
| NCNN | FP32 | raw head + ultralytics NMS | (1, 7, 8400) | 0.854 | 0.754 | 0.797 | 0.4518 | - |
| NCNN | FP16 | raw head + ultralytics NMS | (1, 7, 8400) | 0.841 | 0.759 | 0.797 | 0.4535 | - |
| ONNX | FP32 | raw head + ultralytics NMS | (1, 7, 8400) | 0.87 | 0.748 | 0.797 | 0.452 | - |
| ONNX | FP16 | raw head + ultralytics NMS | (1, 7, 8400) | 0.866 | 0.747 | 0.797 | 0.4508 | - |
| ONNX | INT8 | raw head + ultralytics NMS | (1, 7, 8400) | 0.852 | 0.746 | 0.797 | 0.4402 | train |
| OpenVINO | FP32 | raw head + ultralytics NMS | (1, 7, 8400) | 0.87 | 0.748 | 0.797 | 0.452 | - |
| OpenVINO | FP16 | raw head + ultralytics NMS | (1, 7, 8400) | 0.872 | 0.749 | 0.798 | 0.4517 | - |
| TorchScript | FP32 | raw head + ultralytics NMS | (1, 7, 8400) | 0.87 | 0.748 | 0.797 | 0.452 | - |

### Ultralytics-reported inference time (for comparison)

The single-pass mean over the scored split that `benchmark()` returns, kept
so this table can be lined up against the older reports. It excludes
preprocessing and NMS and carries no dispersion; `e2e_ms` above is the
number to quote.

| Format | precision_requested | Inference time (ms/im) | FPS | e2e_ms | fps_e2e |
|---|---|---|---|---|---|
| PyTorch | FP32 | 351.87 | 2.84 | 249.989 | 4.0 |
| ExecuTorch | FP32 | 131.2 | 7.62 | 134.172 | 7.45 |
| NCNN | FP32 | 60.84 | 16.44 | 67.831 | 14.74 |
| NCNN | FP16 | 61.14 | 16.35 | 68.343 | 14.63 |
| ONNX | FP32 | 130.39 | 7.67 | 141.967 | 7.04 |
| ONNX | FP16 | 165.67 | 6.04 | 178.548 | 5.6 |
| ONNX | INT8 | 139.08 | 7.19 | 144.207 | 6.93 |
| OpenVINO | FP32 | 95.77 | 10.44 | 102.398 | 9.77 |
| OpenVINO | FP16 | 96.02 | 10.41 | 102.881 | 9.72 |
| TorchScript | FP32 | 341.92 | 2.92 | 344.503 | 2.9 |

## Pairs that produced no row

| Format | precision_requested | backend_device | error | latency_error |
|---|---|---|---|---|
| Core AI | FP32 | cpu | Core AI export requires macOS>=26 on Apple silicon; coreai-core publishes macosx_26_0_arm64 wheels only. | - |
| Core AI | FP16 | cpu | Core AI export requires macOS>=26 on Apple silicon; coreai-core publishes macosx_26_0_arm64 wheels only. | - |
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
| MNN | FP32 | cpu | MNN not benchmarked on Python>=3.13 (protobuf ABI conflict with TensorFlow) | - |
| MNN | FP16 | cpu | MNN not benchmarked on Python>=3.13 (protobuf ABI conflict with TensorFlow) | - |
| MNN | INT8 | cpu | MNN not benchmarked on Python>=3.13 (protobuf ABI conflict with TensorFlow) | - |
| OpenVINO | INT8 | cpu | killed after 3600s | - |
| PaddlePaddle | FP32 | cpu | PaddlePaddle not benchmarked on Python>=3.13 (protobuf ABI conflict with TensorFlow) | - |
| TensorFlow GraphDef | FP32 | cpu | worker killed by signal 11 before producing a row. Almost always the OOM killer on this board: check `journalctl -k | grep -i "killed process"`. Exclude the pair with --skip-pair pb:32. | - |
| TensorFlow SavedModel | FP32 | cpu | worker killed by signal 11 before producing a row. Almost always the OOM killer on this board: check `journalctl -k | grep -i "killed process"`. Exclude the pair with --skip-pair saved_model:32. | - |
| TensorFlow SavedModel | INT8 | cpu | worker killed by signal 9 before producing a row. Almost always the OOM killer on this board: check `journalctl -k | grep -i "killed process"`. Exclude the pair with --skip-pair saved_model:8. | - |
| TorchScript | FP16 | cpu | FP16 TorchScript export is only supported on GPU, i.e. use device=0. | - |
