# Benchmark — Raspberry Pi 5 Model B Rev 1.0

- Date: 2026-08-24T23:07:26
- Board: Raspberry Pi 5 Model B Rev 1.0
- Platform: Linux-6.18.34+rpt-rpi-2712-aarch64-with-glibc2.41 / aarch64
- Model: /home/pi/roadsight/codebase/bench/best.pt
- Model md5: c9048a710db9f2c1277726720fed1d12
- Data: /home/pi/roadsight/codebase/data/data.yaml
- imgsz: 640
- Ultralytics: 8.4.127

Reference accuracy for this checkpoint, measured on the training box (tune_verify.json): `test/one2one` mAP50 0.8007 / mAP50-95 0.4595; `test/one2many` mAP50 0.8133 / mAP50-95 0.4686.

The mAP column below is benchmark()'s own validation at batch=1 conf=0.001 and runs slightly under those figures for every format, PyTorch included. Compare formats against each other, and against the PyTorch row here -- not against the reference.

Inference time is model inference only — pre/postprocessing excluded.

| Format | Status❔ | Size (MB) | metrics/mAP50-95(B) | Inference time (ms/im) | FPS | precision | device | imgsz | split |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch | ✅ | 5.1 | 0.4598 | 297.9 | 3.36 | FP32 | cpu | 640 | test |
| TorchScript | ✅ | 9.6 | 0.4567 | 408.28 | 2.45 | FP32 | cpu | 640 | test |
| ONNX | ✅ | 9.4 | 0.4567 | 217.66 | 4.59 | FP32 | cpu | 640 | test |
| OpenVINO | ✅ | 9.5 | 0.4567 | 168.73 | 5.93 | FP32 | cpu | 640 | test |
| TensorRT | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| CoreML | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| PaddlePaddle | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| MNN | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| NCNN | ✅ | 9.3 | 0.4691 | 148.82 | 6.72 | FP32 | cpu | 640 | test |
| IMX | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| RKNN | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| ExecuTorch | ✅ | 9.3 | 0.4706 | 209.2 | 4.78 | FP32 | cpu | 640 | test |
| Axelera AI | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| DEEPX | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| Qualcomm QNN | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| LiteRT | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| Hailo | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| Huawei Ascend | ❌ | 0.0 | - | - | - | FP32 | cpu | 640 | test |
| PyTorch | ✅ | 5.1 | 0.4598 | 338.16 | 2.96 | FP16 | cpu | 640 | test |
| TorchScript | ✅ | 9.7 | 0.4567 | 426.91 | 2.34 | FP16 | cpu | 640 | test |
| ONNX | ✅ | 9.4 | 0.4567 | 220.63 | 4.53 | FP16 | cpu | 640 | test |
| OpenVINO | ✅ | 9.5 | 0.4567 | 167.57 | 5.97 | FP16 | cpu | 640 | test |
| TensorRT | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| CoreML | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| PaddlePaddle | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| MNN | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| NCNN | ✅ | 9.3 | 0.4691 | 148.8 | 6.72 | FP16 | cpu | 640 | test |
| IMX | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| RKNN | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| ExecuTorch | ✅ | 9.3 | 0.4706 | 209.73 | 4.77 | FP16 | cpu | 640 | test |
| Axelera AI | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| DEEPX | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| Qualcomm QNN | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| LiteRT | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| Hailo | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| Huawei Ascend | ❌ | 0.0 | - | - | - | FP16 | cpu | 640 | test |
| PyTorch | ✅ | 5.1 | 0.4598 | 348.05 | 2.87 | INT8 | cpu | 640 | test |
| TorchScript | ✅ | 9.7 | 0.4567 | 427.92 | 2.34 | INT8 | cpu | 640 | test |
| ONNX | ✅ | 9.4 | 0.4567 | 150.35 | 6.65 | INT8 | cpu | 640 | test |
| OpenVINO | ✅ | 9.5 | 0.4567 | 119.32 | 8.38 | INT8 | cpu | 640 | test |
| TensorRT | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| CoreML | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| PaddlePaddle | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| MNN | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| NCNN | ✅ | 9.3 | 0.4691 | 69.4 | 14.41 | INT8 | cpu | 640 | test |
| IMX | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| RKNN | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| ExecuTorch | ✅ | 9.3 | 0.4706 | 160.42 | 6.23 | INT8 | cpu | 640 | test |
| Axelera AI | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| DEEPX | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| Qualcomm QNN | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| LiteRT | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| Hailo | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
| Huawei Ascend | ❌ | 0.0 | - | - | - | INT8 | cpu | 640 | test |
