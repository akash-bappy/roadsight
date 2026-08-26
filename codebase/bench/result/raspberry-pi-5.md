# Benchmark — Raspberry Pi 5 Model B Rev 1.0

- Date: 2026-08-26T13:26:36
- Board: Raspberry Pi 5 Model B Rev 1.0
- Platform: Linux-6.18.39+rpt-rpi-2712-aarch64-with-glibc2.41 / aarch64
- Model: /home/pi/roadsight/codebase/bench/best.pt
- Model md5: c9048a710db9f2c1277726720fed1d12
- Data: /home/pi/roadsight/codebase/data/data.yaml
- imgsz: 640 | split: test | repeats: 3 | seed: 0 | warmup: 30s
- Device requested: cpu
- Source of record: `raspberry-pi-5.json`

## Board state

Recorded because the archived 2026-08-24 sweep could not be interpreted without it. Latency here is only comparable across boards that ran in the same power mode with settled clocks.

| field | before sweep | after sweep |
|---|---|---|
| cpu_online | 0-3 | 0-3 |
| cpu_mhz | 2400 | 2400 |
| cpu_governor | ondemand | ondemand |
| thermal | cpu-thermal 47.4C | cpu-thermal 79.8C |
| pi_temp | 48.3'C | 80.7'C |
| pi_throttled | 0x0 | 0xe0000 |
| pi_arm_mhz | 2400 | 2400 |

## Software stack

| component | version |
|---|---|
| python | 3.13.5 |
| ultralytics | 8.4.127 |
| torch | 2.13.0 |
| torchvision | 0.28.0 |
| onnxruntime | 1.29.0 |
| openvino | 2026.3.0 |
| ncnn | 1.0.20260526 |
| tensorflow | 2.21.0 |
| numpy | 2.3.5 |
| opencv | 5.0.0.93 |
| cuda | 13.0 |
| cudnn | 92000 |
| torch_cuda_available | False |

onnxruntime providers: AzureExecutionProvider, CPUExecutionProvider

The mAP column is benchmark()'s own validation at batch=1 conf=0.001, which runs slightly under a full test evaluation for every format, PyTorch included. Compare formats against each other and against the PyTorch row here.

Inference time is model inference only: pre/postprocessing excluded. `backend_device` is where the row actually ran, which is not always the device that was requested.

## Results (median of 3 repeats)

| Format | precision | precision_applied | backend_device | Size (MB) | mAP50-95 | ms_median | ms_min | ms_max | spread_x | FPS_median | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NCNN | FP32 | FP32 | cpu | 9.3 | 0.4691 | 65.12 | 64.19 | 67.53 | 1.05 | 15.36 | 3 |
| OpenVINO | FP32 | FP32 | cpu | 9.5 | 0.4567 | 108.67 | 102.93 | 110.19 | 1.07 | 9.2 | 3 |
| ONNX | FP32 | FP32 | cpu | 9.4 | 0.4567 | 140.98 | 140.11 | 144.24 | 1.03 | 7.09 | 3 |
| ExecuTorch | FP32 | FP32 | cpu | 9.3 | 0.4706 | 143.62 | 136.15 | 145.86 | 1.07 | 6.96 | 3 |
| PyTorch | FP32 | FP32 | cpu | 5.1 | 0.4598 | 255.96 | 255.1 | 257.46 | 1.01 | 3.91 | 3 |
| TorchScript | FP32 | FP32 | cpu | 9.6 | 0.4567 | 348.58 | 339.99 | 352.12 | 1.04 | 2.87 | 3 |
