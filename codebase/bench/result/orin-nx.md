# Benchmark — NVIDIA Jetson Orin NX Engineering Reference Developer Kit

- Date: 2026-08-25T20:04:25
- Board: NVIDIA Jetson Orin NX Engineering Reference Developer Kit
- Platform: Linux-6.8.12-1021-tegra-aarch64-with-glibc2.39 / aarch64
- Model: /home/jetson/Documents/roadsight/codebase/bench/best.pt
- Model md5: c9048a710db9f2c1277726720fed1d12
- Data: /home/jetson/Documents/roadsight/codebase/data/data.yaml
- imgsz: 640 | split: test | repeats: 3 | seed: 0 | warmup: 30s
- Device requested: cuda:0
- Source of record: `orin-nx.json`

## Board state

Recorded because the archived 2026-08-24 sweep could not be interpreted without it. Latency here is only comparable across boards that ran in the same power mode with settled clocks.

| field | before sweep | after sweep |
|---|---|---|
| power_mode | MAXN (id 0) | MAXN (id 0) |
| gpu_mhz | 306 of 918 max | 918 of 918 max |
| gpu_governor | nvhost_podgov | nvhost_podgov |
| cpu_online | 0-7 | 0-7 |
| cpu_mhz | 1113 to 1984 | 729 to 1984 |
| cpu_governor | schedutil | schedutil |
| thermal | cpu-thermal 48.5C; gpu-thermal 45.9C; cv0-thermal 46.7C; cv1-thermal 46.5C; cv2-thermal 46.5C; soc0-thermal 48.8C; soc1-thermal 47.9C; soc2-thermal 47.1C; tj-thermal 48.8C | cpu-thermal 52.2C; gpu-thermal 49.7C; cv0-thermal 50.7C; cv1-thermal 51.0C; cv2-thermal 50.3C; soc0-thermal 52.9C; soc1-thermal 52.1C; soc2-thermal 51.1C; tj-thermal 52.9C |
| jetson_clocks | SOC family:tegra234  Machine:NVIDIA Jetson Orin NX Engineering Reference Developer Kit | SOC family:tegra234  Machine:NVIDIA Jetson Orin NX Engineering Reference Developer Kit |
| tegra_release | # R39 (release), REVISION: 2.1, GCID: 46758480, BOARD: generic, EABI: aarch64, DATE: Fri Aug  7 05:54:22 AM UTC 2026 | # R39 (release), REVISION: 2.1, GCID: 46758480, BOARD: generic, EABI: aarch64, DATE: Fri Aug  7 05:54:22 AM UTC 2026 |

## Software stack

| component | version |
|---|---|
| python | 3.12.3 |
| ultralytics | 8.4.125 |
| torch | 2.13.0 |
| torchvision | 0.28.0 |
| onnxruntime | 1.24.0 |
| openvino | 2026.3.0 |
| mnn | 3.6.1 |
| ncnn | 1.0.20260526 |
| tensorflow | 2.19.0 |
| numpy | 1.26.4 |
| opencv | 4.11.0.86 |
| cuda | 13.0 |
| cudnn | 92000 |
| torch_cuda_available | True |
| gpu | Orin |

onnxruntime providers: AzureExecutionProvider, CPUExecutionProvider

The mAP column is benchmark()'s own validation at batch=1 conf=0.001, which runs slightly under a full test evaluation for every format, PyTorch included. Compare formats against each other and against the PyTorch row here.

Inference time is model inference only: pre/postprocessing excluded. `backend_device` is where the row actually ran, which is not always the device that was requested.

## Results (median of 3 repeats)

| Format | precision | precision_applied | backend_device | Size (MB) | mAP50-95 | ms_median | ms_min | ms_max | spread_x | FPS_median | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TensorRT | FP32 | FP32 | cuda:0 | 57.3 | 0.4559 | 9.96 | 9.69 | 10.29 | 1.06 | 100.4 | 3 |
| TorchScript | FP32 | FP32 | cuda:0 | 9.6 | 0.4558 | 16.29 | 16.18 | 16.4 | 1.01 | 61.39 | 3 |
| PyTorch | FP32 | FP32 | cuda:0 | 5.1 | 0.4596 | 25.25 | 25.25 | 25.37 | 1.0 | 39.6 | 3 |
| NCNN | FP32 | FP32 | cpu | 9.3 | 0.4708 | 46.02 | 43.53 | 49.85 | 1.15 | 21.73 | 3 |
| MNN | FP32 | FP32 | cpu | 9.2 | 0.4555 | 46.55 | 46.2 | 46.94 | 1.02 | 21.48 | 3 |
| ONNX | FP32 | FP32 | cpu | 9.4 | 0.4558 | 60.93 | 57.69 | 62.63 | 1.09 | 16.41 | 3 |
| TensorFlow GraphDef | FP32 | FP32 | cpu | 9.4 | 0.4558 | 101.34 | 101.29 | 101.67 | 1.0 | 9.87 | 3 |
| TensorFlow SavedModel | FP32 | FP32 | cpu | 23.5 | 0.4558 | 104.71 | 102.57 | 106.86 | 1.04 | 9.55 | 3 |
