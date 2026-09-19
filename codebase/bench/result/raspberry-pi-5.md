# Edge benchmark: Raspberry Pi 5 Model B Rev 1.0

- Date: 2026-09-19 00:42 UTC
- Model: `best.pt` (md5 7dc03b7fa9b5)
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cpu
- Protocol: Ultralytics `benchmark()`, one export and one validation per pair, no repeats and no warmup
- Stack: ultralytics 8.4.145 | torch 2.14.0 | onnxruntime 1.30.0 | cuda 13.0

## Board state

| field | before | after |
|---|---|---|
| cpu_governor | ondemand | ondemand |
| cpu_mhz | 2400 | 2400 |
| thermal | cpu-thermal 56.2C | cpu-thermal 72.7C |

## Results

| Format | precision_requested | precision_applied | backend_device | Size (MB) | peak_rss_mb | precision(B) | recall(B) | metrics/mAP50(B) | metrics/mAP50-95(B) | Inference time (ms/im) | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NCNN | FP32 | - | cpu | 9.3 | 993.1 | 0.854 | 0.754 | 0.797 | 0.4518 | 65.55 | 15.25 |
| NCNN | FP16 | - | cpu | 4.7 | 992.6 | 0.841 | 0.759 | 0.797 | 0.4535 | 68.54 | 14.59 |
| OpenVINO | FP32 | - | cpu | 9.5 | 1045.8 | 0.87 | 0.748 | 0.797 | 0.452 | 111.23 | 8.99 |
| OpenVINO | FP16 | - | cpu | 5.0 | 1031.5 | 0.872 | 0.749 | 0.798 | 0.4517 | 112.31 | 8.9 |
| ExecuTorch | FP32 | - | cpu | 9.3 | 1042.9 | 0.87 | 0.748 | 0.797 | 0.452 | 133.36 | 7.5 |
| ONNX | FP32 | - | cpu | 9.3 | 1011.0 | 0.87 | 0.748 | 0.797 | 0.452 | 138.8 | 7.2 |
| ONNX | INT8 | - | cpu | 2.8 | 1790.0 | 0.852 | 0.746 | 0.797 | 0.4402 | 139.08 | 7.19 |
| ONNX | FP16 | - | cpu | 4.7 | 998.2 | 0.866 | 0.747 | 0.797 | 0.4508 | 182.47 | 5.48 |
| TorchScript | FP32 | - | cpu | 9.6 | 914.9 | 0.87 | 0.748 | 0.797 | 0.452 | 342.94 | 2.92 |
| PyTorch | FP32 | - | cpu | 5.1 | 879.8 | 0.87 | 0.748 | 0.797 | 0.452 | 350.19 | 2.86 |

## Pairs that produced no row

| Format | precision_requested | backend_device | error |
|---|---|---|---|
| Core AI | FP32 | cpu | Core AI export requires macOS>=26 on Apple silicon; coreai-core publishes macosx_26_0_arm64 wheels only. |
| Core AI | FP16 | cpu | Core AI export requires macOS>=26 on Apple silicon; coreai-core publishes macosx_26_0_arm64 wheels only. |
| CoreML | FP32 | cpu | CoreML export only supported on macOS and non-aarch64 Linux |
| CoreML | FP16 | cpu | CoreML export only supported on macOS and non-aarch64 Linux |
| CoreML | INT8 | cpu | CoreML export only supported on macOS and non-aarch64 Linux |
| TensorFlow Edge TPU | FP32 | cpu | Edge TPU export only supported on non-aarch64 Linux |
| TensorFlow Edge TPU | INT8 | cpu | Edge TPU export only supported on non-aarch64 Linux |
| TensorRT | FP32 | cpu | inference not supported on CPU |
| TensorRT | FP16 | cpu | inference not supported on CPU |
| TensorRT | INT8 | cpu | inference not supported on CPU |
| IMX | FP32 | cpu | IMX only supported for YOLOv8n and YOLO11n |
| IMX | INT8 | cpu | IMX only supported for YOLOv8n and YOLO11n |
| LiteRT | FP32 | cpu | LiteRT benchmark only supported on Linux x86 and macOS |
| LiteRT | INT8 | cpu | LiteRT benchmark only supported on Linux x86 and macOS |
| MNN | FP32 | cpu | MNN not benchmarked on Python>=3.13 (protobuf ABI conflict with TensorFlow) |
| MNN | FP16 | cpu | MNN not benchmarked on Python>=3.13 (protobuf ABI conflict with TensorFlow) |
| MNN | INT8 | cpu | MNN not benchmarked on Python>=3.13 (protobuf ABI conflict with TensorFlow) |
| OpenVINO | INT8 | cpu | killed after 1800s |
| PaddlePaddle | FP32 | cpu | PaddlePaddle not benchmarked on Python>=3.13 (protobuf ABI conflict with TensorFlow) |
| TensorFlow GraphDef | FP32 | cpu | worker killed by signal 11 before producing a row. Almost always the OOM killer on this board: check `journalctl -k | grep -i "killed process"`. Exclude the pair with --skip-pair pb:32. |
| TensorFlow SavedModel | FP32 | cpu | worker killed by signal 11 before producing a row. Almost always the OOM killer on this board: check `journalctl -k | grep -i "killed process"`. Exclude the pair with --skip-pair saved_model:32. |
| TensorFlow SavedModel | INT8 | cpu | worker killed by signal 9 before producing a row. Almost always the OOM killer on this board: check `journalctl -k | grep -i "killed process"`. Exclude the pair with --skip-pair saved_model:8. |
| TorchScript | FP16 | cpu | FP16 TorchScript export is only supported on GPU, i.e. use device=0. |
