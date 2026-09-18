# Edge benchmark: NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super

- Date: 2026-09-18 22:33 UTC
- Model: `best.pt` (md5 7dc03b7fa9b5)
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cuda:0
- Protocol: Ultralytics `benchmark()`, one export and one validation per pair, no repeats and no warmup
- Stack: ultralytics 8.4.126 | torch 2.13.0 | tensorrt 10.16.2.10 | onnxruntime 1.30.0 | cuda 13.0

## Board state

| field | before | after |
|---|---|---|
| cpu_governor | schedutil | schedutil |
| cpu_mhz | 1728 | 806 |
| gpu_governor | performance | performance |
| gpu_mhz | 1020 of 1020 max | 1020 of 1020 max |
| power_mode | NV Power Mode: 25W 1 | NV Power Mode: 25W 1 |
| thermal | cpu-thermal 55.1C; gpu-thermal 52.9C; soc0-thermal 52.0C; soc1-thermal 57.6C; soc2-thermal 54.0C; tj-thermal 57.6C | cpu-thermal 56.8C; gpu-thermal 54.4C; soc0-thermal 53.6C; soc1-thermal 59.4C; soc2-thermal 55.8C; tj-thermal 59.4C |

## Results

| Format | precision_requested | precision_applied | backend_device | Size (MB) | peak_rss_mb | precision(B) | recall(B) | metrics/mAP50(B) | metrics/mAP50-95(B) | Inference time (ms/im) | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TensorRT | FP16 | FP16 | cuda:0 | 7.7 | 3573.4 | 0.876 | 0.719 | 0.781 | 0.4297 | 4.69 | 213.37 |
| TensorRT | INT8 | INT8 | cuda:0 | 5.1 | 3050.2 | 0.798 | 0.755 | 0.74 | 0.3897 | 4.88 | 205.05 |
| TensorRT | FP32 | FP32 | cuda:0 | 11.2 | 3496.3 | 0.887 | 0.717 | 0.779 | 0.4296 | 8.39 | 119.18 |
| TorchScript | FP32 | - | cuda:0 | 9.6 | 1733.4 | 0.883 | 0.717 | 0.78 | 0.4299 | 18.21 | 54.91 |
| TorchScript | FP16 | - | cuda:0 | 5.1 | 1917.2 | 0.875 | 0.718 | 0.78 | 0.4303 | 18.62 | 53.69 |
| PyTorch | FP32 | - | cuda:0 | 5.1 | 1655.1 | 0.813 | 0.742 | 0.778 | 0.429 | 28.07 | 35.63 |
| NCNN | FP16 | - | cpu | 4.7 | 1486.9 | 0.868 | 0.745 | 0.797 | 0.4528 | 52.83 | 18.93 |
| NCNN | FP32 | - | cpu | 9.3 | 1485.8 | 0.849 | 0.753 | 0.796 | 0.4532 | 55.04 | 18.17 |
| MNN | FP32 | - | cpu | 9.2 | 1549.5 | 0.879 | 0.721 | 0.78 | 0.4299 | 66.74 | 14.98 |
| MNN | FP16 | - | cpu | 4.7 | 1535.6 | 0.883 | 0.718 | 0.78 | 0.4302 | 67.1 | 14.9 |
| MNN | INT8 | - | cpu | 2.5 | 1532.9 | 0.882 | 0.718 | 0.783 | 0.4272 | 67.11 | 14.9 |
| ONNX | INT8 | - | cpu | 2.8 | 2353.8 | 0.851 | 0.726 | 0.768 | 0.4167 | 70.05 | 14.28 |
| OpenVINO | FP32 | - | cpu | 9.5 | 1040.3 | 0.883 | 0.717 | 0.78 | 0.4298 | 71.75 | 13.94 |
| ONNX | FP32 | - | cpu | 9.4 | 1569.2 | 0.883 | 0.717 | 0.78 | 0.4298 | 73.65 | 13.58 |
| OpenVINO | FP16 | - | cpu | 5.0 | 1027.5 | 0.884 | 0.717 | 0.78 | 0.4299 | 78.01 | 12.82 |
| ONNX | FP16 | - | cpu | 4.7 | 1744.9 | 0.887 | 0.715 | 0.778 | 0.4284 | 108.52 | 9.22 |
| TensorFlow GraphDef | FP32 | - | cpu | 9.4 | 2565.3 | 0.883 | 0.717 | 0.78 | 0.4298 | 122.02 | 8.2 |
| TensorFlow SavedModel | FP32 | - | cpu | 23.5 | 2343.0 | 0.883 | 0.717 | 0.78 | 0.4298 | 124.53 | 8.03 |
| OpenVINO | INT8 | - | cpu | 3.2 | 1349.1 | 0.873 | 0.723 | 0.773 | 0.4194 | 347.63 | 2.88 |

## Pairs that produced no row

| Format | precision_requested | backend_device | error |
|---|---|---|---|
| CoreML | FP32 | cpu | CoreML export only supported on macOS and non-aarch64 Linux |
| CoreML | FP16 | cpu | CoreML export only supported on macOS and non-aarch64 Linux |
| CoreML | INT8 | cpu | CoreML export only supported on macOS and non-aarch64 Linux |
| TensorFlow Edge TPU | FP32 | cpu | Edge TPU export only supported on non-aarch64 Linux |
| TensorFlow Edge TPU | INT8 | cpu | Edge TPU export only supported on non-aarch64 Linux |
| ExecuTorch | FP32 | cpu | No module named 'executorch' |
| IMX | FP32 | cpu | IMX only supported for YOLOv8n and YOLO11n |
| IMX | INT8 | cpu | IMX only supported for YOLOv8n and YOLO11n |
| LiteRT | FP32 | cpu | LiteRT benchmark only supported on Linux x86 and macOS |
| LiteRT | INT8 | cpu | LiteRT benchmark only supported on Linux x86 and macOS |
| PaddlePaddle | FP32 | cpu | Windows and Jetson Paddle exports not supported yet |
| TensorFlow SavedModel | INT8 | cpu | worker killed by signal 9 before producing a row. Almost always the OOM killer on this board: check `journalctl -k | grep -i "killed process"`. Exclude the pair with --skip-pair saved_model:8. |
