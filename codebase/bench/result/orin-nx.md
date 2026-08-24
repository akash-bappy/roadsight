# Benchmark — NVIDIA Jetson Orin NX Engineering Reference Developer Kit

- Date: 2026-08-24T15:18:06
- Board: NVIDIA Jetson Orin NX Engineering Reference Developer Kit
- Platform: Linux-6.8.12-1021-tegra-aarch64-with-glibc2.39 / aarch64
- Model: /home/jetson/Documents/roadsight/codebase/bench/best.pt
- Model md5: c9048a710db9f2c1277726720fed1d12
- Data: /home/jetson/Documents/roadsight/codebase/data/data.yaml
- imgsz: 640
- Ultralytics: 8.4.125

Reference accuracy for this checkpoint, measured on the training box (tune_verify.json): `test/one2one` mAP50 0.8007 / mAP50-95 0.4595; `test/one2many` mAP50 0.8133 / mAP50-95 0.4686.

The mAP column below is benchmark()'s own validation at batch=1 conf=0.001 and runs slightly under those figures for every format, PyTorch included. Compare formats against each other, and against the PyTorch row here -- not against the reference.

Inference time is model inference only — pre/postprocessing excluded.

| Format | Status❔ | Size (MB) | metrics/mAP50-95(B) | Inference time (ms/im) | FPS | precision | device | imgsz | split |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch | ✅ | 5.1 | 0.4596 | 36.15 | 27.67 | FP32 | cuda:0 | 640 | test |
| TorchScript | ✅ | 9.6 | 0.4558 | 36.51 | 27.39 | FP32 | cuda:0 | 640 | test |
| ONNX | ✅ | 9.4 | 0.4558 | 92.0 | 10.87 | FP32 | cuda:0 | 640 | test |
| OpenVINO | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| TensorRT | ✅ | 57.2 | 0.4556 | 19.86 | 50.36 | FP32 | cuda:0 | 640 | test |
| CoreML | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| TensorFlow SavedModel | ✅ | 23.5 | 0.4558 | 135.38 | 7.39 | FP32 | cuda:0 | 640 | test |
| TensorFlow GraphDef | ✅ | 9.4 | 0.4558 | 135.96 | 7.35 | FP32 | cuda:0 | 640 | test |
| TensorFlow Edge TPU | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| PaddlePaddle | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| MNN | ✅ | 9.2 | 0.4555 | 62.13 | 16.09 | FP32 | cuda:0 | 640 | test |
| NCNN | ✅ | 9.3 | 0.4708 | 214.79 | 4.66 | FP32 | cuda:0 | 640 | test |
| IMX | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| RKNN | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| ExecuTorch | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| Axelera AI | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| DEEPX | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| Qualcomm QNN | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| LiteRT | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| Hailo | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| Huawei Ascend | ❌ | 0.0 | - | - | - | FP32 | cuda:0 | 640 | test |
| PyTorch | ✅ | 5.1 | 0.4596 | 36.41 | 27.46 | FP16 | cuda:0 | 640 | test |
| TorchScript | ✅ | 9.7 | 0.4558 | 38.27 | 26.13 | FP16 | cuda:0 | 640 | test |
| ONNX | ✅ | 9.4 | 0.4558 | 92.94 | 10.76 | FP16 | cuda:0 | 640 | test |
| OpenVINO | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| TensorRT | ✅ | 57.2 | 0.4557 | 20.36 | 49.11 | FP16 | cuda:0 | 640 | test |
| CoreML | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| TensorFlow SavedModel | ✅ | 23.5 | 0.4558 | 129.46 | 7.72 | FP16 | cuda:0 | 640 | test |
| TensorFlow GraphDef | ✅ | 9.4 | 0.4558 | 134.14 | 7.45 | FP16 | cuda:0 | 640 | test |
| TensorFlow Edge TPU | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| PaddlePaddle | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| MNN | ✅ | 9.2 | 0.4555 | 60.29 | 16.58 | FP16 | cuda:0 | 640 | test |
| NCNN | ✅ | 9.3 | 0.4708 | 67.03 | 14.92 | FP16 | cuda:0 | 640 | test |
| IMX | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| RKNN | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| ExecuTorch | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| Axelera AI | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| DEEPX | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| Qualcomm QNN | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| LiteRT | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| Hailo | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| Huawei Ascend | ❌ | 0.0 | - | - | - | FP16 | cuda:0 | 640 | test |
| PyTorch | ✅ | 5.1 | 0.4596 | 36.12 | 27.68 | INT8 | cuda:0 | 640 | test |
| TorchScript | ✅ | 9.7 | 0.4558 | 38.33 | 26.09 | INT8 | cuda:0 | 640 | test |
| ONNX | ✅ | 9.4 | 0.4558 | 90.33 | 11.07 | INT8 | cuda:0 | 640 | test |
| OpenVINO | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| TensorRT | ✅ | 57.2 | 0.4556 | 20.36 | 49.11 | INT8 | cuda:0 | 640 | test |
| CoreML | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| TensorFlow SavedModel | ✅ | 23.5 | 0.4558 | 130.51 | 7.66 | INT8 | cuda:0 | 640 | test |
| TensorFlow GraphDef | ✅ | 9.4 | 0.4558 | 133.49 | 7.49 | INT8 | cuda:0 | 640 | test |
| TensorFlow Edge TPU | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| PaddlePaddle | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| MNN | ✅ | 9.2 | 0.4555 | 60.82 | 16.44 | INT8 | cuda:0 | 640 | test |
| NCNN | ✅ | 9.3 | 0.4708 | 252.78 | 3.96 | INT8 | cuda:0 | 640 | test |
| IMX | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| RKNN | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| ExecuTorch | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| Axelera AI | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| DEEPX | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| Qualcomm QNN | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| LiteRT | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| Hailo | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
| Huawei Ascend | ❌ | 0.0 | - | - | - | INT8 | cuda:0 | 640 | test |
