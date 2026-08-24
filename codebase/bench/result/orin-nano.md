# Benchmark — NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super

- Date: 2026-08-24T15:56:32
- Board: NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super
- Platform: Linux-6.8.12-1021-tegra-aarch64-with-glibc2.39 / aarch64
- Model: /home/jetson/Documents/roadsight/codebase/bench/best.pt
- Model md5: c9048a710db9f2c1277726720fed1d12
- Data: /home/jetson/Documents/roadsight/codebase/data/data.yaml
- imgsz: 640
- Ultralytics: 8.4.126

Reference accuracy for this checkpoint, measured on the training box (tune_verify.json): `test/one2one` mAP50 0.8007 / mAP50-95 0.4595; `test/one2many` mAP50 0.8133 / mAP50-95 0.4686.

The mAP column below is benchmark()'s own validation at batch=1 conf=0.001 and runs slightly under those figures for every format, PyTorch included. Compare formats against each other, and against the PyTorch row here -- not against the reference.

Inference time is model inference only — pre/postprocessing excluded.

| Format | Status❔ | Size (MB) | metrics/mAP50-95(B) | Inference time (ms/im) | FPS | precision | device | imgsz | split |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch | ✅ | 5.1 | 0.4596 | 36.26 | 27.58 | FP32 | cuda:0 | 640 | test |
| TorchScript | ✅ | 9.6 | 0.4558 | 22.44 | 44.55 | FP32 | cuda:0 | 640 | test |
| ONNX | ✅ | 9.4 | 0.4558 | 119.61 | 8.36 | FP32 | cuda:0 | 640 | test |
| OpenVINO | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| TensorRT | ✅ | 57.2 | 0.4556 | 9.58 | 104.33 | FP32 | cuda:0 | 640 | test |
| CoreML | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| TensorFlow SavedModel | ✅ | 23.5 | 0.4558 | 155.1 | 6.45 | FP32 | cuda:0 | 640 | test |
| TensorFlow GraphDef | ✅ | 9.4 | 0.4558 | 152.53 | 6.56 | FP32 | cuda:0 | 640 | test |
| TensorFlow Edge TPU | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| PaddlePaddle | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| MNN | ✅ | 9.2 | 0.4555 | 86.74 | 11.53 | FP32 | cuda:0 | 640 | test |
| NCNN | ✅ | 9.3 | 0.4708 | 86.37 | 11.58 | FP32 | cuda:0 | 640 | test |
| IMX | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| RKNN | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| ExecuTorch | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| Axelera AI | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| DEEPX | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| Qualcomm QNN | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| LiteRT | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| Hailo | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| Huawei Ascend | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| PyTorch | ✅ | 5.1 | 0.4596 | 36.6 | 27.32 | FP16 | cuda:0 | 640 | test |
| TorchScript | ✅ | 9.7 | 0.4558 | 22.94 | 43.59 | FP16 | cuda:0 | 640 | test |
| ONNX | ✅ | 9.4 | 0.4558 | 118.26 | 8.46 | FP16 | cuda:0 | 640 | test |
| OpenVINO | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| TensorRT | ✅ | 57.2 | 0.4556 | 9.59 | 104.26 | FP16 | cuda:0 | 640 | test |
| CoreML | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| TensorFlow SavedModel | ✅ | 23.5 | 0.4558 | 154.36 | 6.48 | FP16 | cuda:0 | 640 | test |
| TensorFlow GraphDef | ✅ | 9.4 | 0.4558 | 158.56 | 6.31 | FP16 | cuda:0 | 640 | test |
| TensorFlow Edge TPU | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| PaddlePaddle | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| MNN | ✅ | 9.2 | 0.4555 | 87.73 | 11.4 | FP16 | cuda:0 | 640 | test |
| NCNN | ✅ | 9.3 | 0.4708 | 89.9 | 11.12 | FP16 | cuda:0 | 640 | test |
| IMX | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| RKNN | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| ExecuTorch | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| Axelera AI | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| DEEPX | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| Qualcomm QNN | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| LiteRT | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| Hailo | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| Huawei Ascend | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| PyTorch | ✅ | 5.1 | 0.4596 | 36.46 | 27.43 | INT8 | cuda:0 | 640 | test |
| TorchScript | ✅ | 9.7 | 0.4558 | 22.71 | 44.04 | INT8 | cuda:0 | 640 | test |
| ONNX | ✅ | 9.4 | 0.4558 | 120.5 | 8.3 | INT8 | cuda:0 | 640 | test |
| OpenVINO | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| TensorRT | ✅ | 57.3 | 0.4556 | 9.65 | 103.64 | INT8 | cuda:0 | 640 | test |
| CoreML | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| TensorFlow SavedModel | ✅ | 23.5 | 0.4558 | 154.05 | 6.49 | INT8 | cuda:0 | 640 | test |
| TensorFlow GraphDef | ✅ | 9.4 | 0.4558 | 152.87 | 6.54 | INT8 | cuda:0 | 640 | test |
| TensorFlow Edge TPU | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| PaddlePaddle | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| MNN | ✅ | 9.2 | 0.4555 | 86.86 | 11.51 | INT8 | cuda:0 | 640 | test |
| NCNN | ✅ | 9.3 | 0.4708 | 91.11 | 10.98 | INT8 | cuda:0 | 640 | test |
| IMX | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| RKNN | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| ExecuTorch | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| Axelera AI | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| DEEPX | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| Qualcomm QNN | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| LiteRT | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| Hailo | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| Huawei Ascend | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
