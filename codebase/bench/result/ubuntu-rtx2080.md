# Benchmark — ubuntu-RTX2080

- Date: 2026-08-24T13:32:25
- Board: ubuntu-RTX2080
- Platform: Linux-6.8.0-136-generic-x86_64-with-glibc2.35 / x86_64
- Model: /media/ubuntu/ssd/github/roadsight/codebase/bench/best.pt
- Model md5: c9048a710db9f2c1277726720fed1d12
- Data: /media/ubuntu/ssd/github/roadsight/codebase/data/data.yaml
- imgsz: 640
- Ultralytics: 8.4.60

Reference accuracy for this checkpoint, measured on the training box (tune_verify.json): `test/one2one` mAP50 0.8007 / mAP50-95 0.4595; `test/one2many` mAP50 0.8133 / mAP50-95 0.4686.

The mAP column below is benchmark()'s own validation at batch=1 conf=0.001 and runs slightly under those figures for every format, PyTorch included. Compare formats against each other, and against the PyTorch row here -- not against the reference.

Inference time is model inference only — pre/postprocessing excluded.

| Format | Status❔ | Size (MB) | metrics/mAP50-95(B) | Inference time (ms/im) | FPS | precision | device | imgsz | split |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch | ✅ | 5.1 | 0.4595 | 45.7 | 21.88 | FP32 | cpu | 640 | test |
| TorchScript | ✅ | 9.6 | 0.4558 | 46.8 | 21.37 | FP32 | cpu | 640 | test |
| ONNX | ✅ | 9.4 | 0.4558 | 33.83 | 29.56 | FP32 | cpu | 640 | test |
| OpenVINO | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| TensorRT | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| CoreML | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| TensorFlow SavedModel | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| TensorFlow GraphDef | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| TensorFlow Lite | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| TensorFlow Edge TPU | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| TensorFlow.js | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| PaddlePaddle | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| MNN | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| NCNN | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| IMX | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| RKNN | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| ExecuTorch | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| Axelera AI | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| DEEPX | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| Qualcomm QNN | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| PyTorch | ✅ | 5.1 | 0.4599 | 1905.18 | 0.52 | FP16 | cpu | 640 | test |
| TorchScript | ✅ | 9.7 | 0.456 | 2767.17 | 0.36 | FP16 | cpu | 640 | test |
| ONNX | ✅ | 4.7 | 0.4564 | 27.19 | 36.78 | FP16 | cpu | 640 | test |
| OpenVINO | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| TensorRT | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| CoreML | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| TensorFlow SavedModel | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| TensorFlow GraphDef | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| TensorFlow Lite | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| TensorFlow Edge TPU | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| TensorFlow.js | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| PaddlePaddle | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| MNN | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| NCNN | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| IMX | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| RKNN | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| ExecuTorch | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| Axelera AI | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| DEEPX | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| Qualcomm QNN | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| PyTorch | ✅ | 5.1 | 0.4595 | 36.33 | 27.53 | INT8 | cpu | 640 | test |
| TorchScript | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| ONNX | ✅ | 2.9 | 0.0 | 51.41 | 19.45 | INT8 | cpu | 640 | test |
| OpenVINO | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| TensorRT | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| CoreML | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| TensorFlow SavedModel | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| TensorFlow GraphDef | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| TensorFlow Lite | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| TensorFlow Edge TPU | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| TensorFlow.js | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| PaddlePaddle | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| MNN | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| NCNN | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| IMX | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| RKNN | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| ExecuTorch | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| Axelera AI | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| DEEPX | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| Qualcomm QNN | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
