# Edge benchmark: NVIDIA Jetson Orin NX Engineering Reference Developer Kit Super

- Date: 2026-09-18 20:53 UTC
- Model: `best.pt` (md5 7dc03b7fa9b5)
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cuda:0
- Protocol: Ultralytics `benchmark()`, one export and one validation per pair, no repeats and no warmup
- Stack: ultralytics 8.4.129 | torch 2.13.0+cu130 | tensorrt 10.16.2.10 | onnxruntime 1.30.0 | cuda 13.0

## Board state

| field | before | after |
|---|---|---|
| cpu_governor | schedutil | schedutil |
| cpu_mhz | 1497 | 1497 |
| gpu_governor | performance | performance |
| gpu_mhz | 1173 of 1173 max | 1173 of 1173 max |
| power_mode | NV Power Mode: 40W 4 | NV Power Mode: 40W 4 |
| thermal | cpu-thermal 58.4C; gpu-thermal 56.1C; cv0-thermal 54.5C; cv1-thermal 55.0C; cv2-thermal 51.2C; soc0-thermal 55.9C; soc1-thermal 55.8C; soc2-thermal 53.0C; tj-thermal 58.4C | cpu-thermal 58.6C; gpu-thermal 56.1C; cv0-thermal 54.6C; cv1-thermal 55.0C; cv2-thermal 51.2C; soc0-thermal 56.3C; soc1-thermal 55.9C; soc2-thermal 53.2C; tj-thermal 58.9C |

## Results

| Format | precision_requested | precision_applied | backend_device | Size (MB) | metrics/mAP50-95(B) | Inference time (ms/im) | FPS |
|---|---|---|---|---|---|---|---|
| TensorRT | INT8 | INT8 | cuda:0 | 5.6 | 0.3806 | 3.33 | 300.37 |
| TensorRT | FP16 | FP16 | cuda:0 | 7.5 | 0.4299 | 3.7 | 270.36 |
| TensorRT | FP32 | FP32 | cuda:0 | 11.2 | 0.4297 | 6.45 | 155.05 |
| TorchScript | FP32 | - | cuda:0 | 9.6 | 0.4299 | 18.27 | 54.73 |
| TorchScript | FP16 | - | cuda:0 | 5.1 | 0.4303 | 18.79 | 53.21 |
| PyTorch | FP32 | - | cuda:0 | 5.1 | 0.429 | 29.72 | 33.65 |
| NCNN | FP16 | - | cpu | 4.7 | 0.4528 | 42.04 | 23.79 |
| NCNN | FP32 | - | cpu | 9.3 | 0.4532 | 42.07 | 23.77 |
| MNN | FP16 | - | cpu | 4.7 | 0.4302 | 56.77 | 17.61 |
| MNN | FP32 | - | cpu | 9.2 | 0.4299 | 56.82 | 17.6 |
| MNN | INT8 | - | cpu | 2.5 | 0.4272 | 56.99 | 17.55 |
| ExecuTorch | FP32 | - | cpu | 9.3 | 0.4519 | 59.94 | 16.68 |
| OpenVINO | FP32 | - | cpu | 9.5 | 0.4298 | 65.97 | 15.16 |
| OpenVINO | FP16 | - | cpu | 5.0 | 0.4299 | 66.66 | 15.0 |
| ONNX | FP32 | - | cpu | 9.4 | 0.4298 | 67.67 | 14.78 |
| ONNX | INT8 | - | cpu | 2.8 | 0.4114 | 69.23 | 14.44 |
| ONNX | FP16 | - | cpu | 4.7 | 0.4284 | 103.23 | 9.69 |
| TensorFlow GraphDef | FP32 | - | cpu | 9.4 | 0.4298 | 104.66 | 9.55 |
| TensorFlow SavedModel | FP32 | - | cpu | 23.5 | 0.4298 | 106.04 | 9.43 |

## Pairs that produced no row

| Format | precision_requested | backend_device | error |
|---|---|---|---|
| CoreML | FP32 | cpu | CoreML export only supported on macOS and non-aarch64 Linux |
| CoreML | FP16 | cpu | CoreML export only supported on macOS and non-aarch64 Linux |
| CoreML | INT8 | cpu | CoreML export only supported on macOS and non-aarch64 Linux |
| TensorFlow Edge TPU | FP32 | cpu | Edge TPU export only supported on non-aarch64 Linux |
| TensorFlow Edge TPU | INT8 | cpu | Edge TPU export only supported on non-aarch64 Linux |
| IMX | FP32 | cpu | IMX only supported for YOLOv8n and YOLO11n |
| IMX | INT8 | cpu | IMX only supported for YOLOv8n and YOLO11n |
| LiteRT | FP32 | cpu | LiteRT benchmark only supported on Linux x86 and macOS |
| LiteRT | INT8 | cpu | LiteRT benchmark only supported on Linux x86 and macOS |
| OpenVINO | INT8 | cpu | issubclass() arg 2 must be a class, a tuple of classes, or a union |
| PaddlePaddle | FP32 | cpu | Windows and Jetson Paddle exports not supported yet |
| TensorFlow SavedModel | INT8 | cpu | W0000 00:00:1789764715.659444  139535 tf_tfl_flatbuffer_helpers.cc:368] Ignored drop_control_dependency. |
