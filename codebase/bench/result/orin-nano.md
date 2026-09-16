# Benchmark — NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super

- Date: 2026-09-17T01:06:00
- Board: NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super
- Platform: Linux-6.8.12-1021-tegra-aarch64-with-glibc2.39 / aarch64
- Model: /home/jetson/Documents/roadsight/codebase/bench/best.pt
- Model md5: 7dc03b7fa9b596d0c6936d2975d515ad
- Data: /home/jetson/Documents/roadsight/codebase/data/data.yaml
- imgsz: 640 | split: test | repeats: 3 | seed: 0 | warmup: 30s
- Device requested: cuda:0
- Source of record: `orin-nano.json`

## Warnings

Conditions that make these rows less comparable than the table implies. Read them before quoting a number.

- GPU clocks were not locked at the start of the sweep (gpu_locked=no (min 306 of 918)). DVFS ramp is then part of every measurement; run `sudo jetson_clocks` first, or the `performance` governor on a Pi.
- CPU clocks were not locked at the start of the sweep (cpu_locked=no). DVFS ramp is then part of every measurement; run `sudo jetson_clocks` first, or the `performance` governor on a Pi.
- 7 format(s) produced no usable row: CoreML, ExecuTorch, IMX, LiteRT, PaddlePaddle, TensorFlow Edge TPU, TensorFlow SavedModel. Each row carries its own `error`; most are formats this board cannot run rather than defects in the export.

## Board state

Recorded because the archived 2026-08-24 sweep could not be interpreted without it. Latency here is only comparable across boards that ran in the same power mode with settled clocks.

| field | before sweep | after sweep |
|---|---|---|
| power_mode | 25W (id 1) | 25W (id 1) |
| gpu_mhz | 306 of 918 max | 306 of 918 max |
| gpu_locked | no (min 306 of 918) | no (min 306 of 918) |
| gpu_governor | nvhost_podgov | nvhost_podgov |
| cpu_online | 0-5 | 0-5 |
| cpu_mhz | 729 to 1344 | 729 to 960 |
| cpu_governor | schedutil | schedutil |
| cpu_locked | no | no |
| thermal | cpu-thermal 44.4C; gpu-thermal 42.5C; soc0-thermal 43.2C; soc1-thermal 47.4C; soc2-thermal 44.0C; tj-thermal 47.4C | cpu-thermal 55.6C; gpu-thermal 53.1C; soc0-thermal 52.9C; soc1-thermal 58.4C; soc2-thermal 54.5C; tj-thermal 58.4C |
| board_watts | 5.37 | 5.86 |
| jetson_clocks | SOC family:tegra234  Machine:NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super | SOC family:tegra234  Machine:NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super |
| tegra_release | # R39 (release), REVISION: 2.1, GCID: 46758480, BOARD: generic, EABI: aarch64, DATE: Fri Aug  7 05:54:22 AM UTC 2026 | # R39 (release), REVISION: 2.1, GCID: 46758480, BOARD: generic, EABI: aarch64, DATE: Fri Aug  7 05:54:22 AM UTC 2026 |

## Software stack

| component | version |
|---|---|
| python | 3.12.3 |
| ultralytics | 8.4.126 |
| torch | 2.13.0 |
| torchvision | 0.28.0 |
| tensorrt | 10.16.2.10 |
| onnxruntime | 1.30.0 |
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

INT8 calibration images came from the `train` split (fraction 1.0); mAP is scored on `test`. Those are deliberately different sets: calibrating on the split being scored would quantize the model against the images used to judge it.

`ms_median` and `FPS_median` are model inference only, which is the figure to compare backends with. `sustained_fps` is the same export driven end to end through predict() over real frames, preprocessing and NMS included, which is the figure a real-time claim rests on. `power_w_mean` and `mj_per_frame` are board draw measured during that loop, and are absent on boards with no power rail.

The mAP column is benchmark()'s own validation at batch=1 conf=0.001, which runs slightly under a full test evaluation for every format, PyTorch included. Compare formats against each other and against the PyTorch row here.

Inference time is model inference only: pre/postprocessing excluded. `backend_device` is where the row actually ran, which is not always the device that was requested.

## Results (median of 3 repeats)

| Format | precision | precision_applied | backend_device | Size (MB) | mAP50-95 | ms_median | ms_min | ms_max | spread_x | FPS_median | sustained_fps | power_w_mean | mj_per_frame | rss_mb | peak_rss_mb | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TensorRT | INT8 | INT8 | cuda:0 | 5.2 | 0.3881 | 5.91 | 5.84 | 6.03 | 1.03 | 169.2 | 104.33 | 9.0 | 86.5 | 3128.9 | 3181.1 | 3 |
| TensorRT | FP16 | FP16 | cuda:0 | 7.9 | 0.4295 | 6.27 | 6.25 | 6.34 | 1.01 | 159.49 | 100.26 | 9.82 | 97.8 | 3394.3 | 3758.2 | 3 |
| TensorRT | FP32 | FP32 | cuda:0 | 12.4 | 0.4296 | 10.25 | 10.23 | 10.33 | 1.01 | 97.56 | 69.31 | 11.93 | 172.8 | 3255.2 | 3598.6 | 3 |
| TorchScript | FP32 | FP32 | cuda:0 | 9.6 | 0.4299 | 21.17 | 21.05 | 22.23 | 1.06 | 47.24 | 39.01 | 10.25 | 262.8 | 1725.0 | 1739.9 | 3 |
| TorchScript | FP16 | FP16 | cuda:0 | 5.1 | 0.4303 | 22.39 | 22.26 | 23.1 | 1.04 | 44.66 | 37.34 | 8.42 | 225.5 | 1888.9 | 1904.3 | 3 |
| PyTorch | FP32 | FP32 | cuda:0 | 5.1 | 0.429 | 34.82 | 34.74 | 35.06 | 1.01 | 28.72 | 26.76 | 9.13 | 341.2 | 1645.2 | 1659.4 | 3 |
| NCNN | FP16 | FP16 | cpu | 4.7 | 0.4528 | 60.16 | 59.88 | 60.89 | 1.02 | 16.62 | 16.68 | 7.51 | 450.2 | 1562.4 | 1570.6 | 3 |
| NCNN | FP32 | FP32 | cpu | 9.3 | 0.4532 | 60.69 | 58.66 | 61.32 | 1.05 | 16.48 | 16.52 | 7.51 | 454.6 | 1550.7 | 1571.7 | 3 |
| MNN | FP32 | FP32 | cpu | 9.2 | 0.4299 | 84.59 | 84.18 | 84.62 | 1.01 | 11.82 | 11.06 | 6.69 | 604.9 | 1638.3 | 1655.6 | 3 |
| MNN | INT8 | INT8 | cpu | 2.5 | 0.4272 | 84.67 | 84.5 | 84.88 | 1.0 | 11.81 | 11.05 | 6.71 | 610.0 | 1626.6 | 1637.9 | 3 |
| MNN | FP16 | FP16 | cpu | 4.7 | 0.4302 | 84.73 | 84.71 | 84.86 | 1.0 | 11.8 | 10.99 | 6.66 | 606.0 | 1638.4 | 1652.9 | 3 |
| ONNX | INT8 | INT8 | cpu | 2.8 | 0.4167 | 86.82 | 86.77 | 86.85 | 1.0 | 11.52 | 10.63 | 8.41 | 791.2 | 1957.0 | 2433.9 | 3 |
| ONNX | FP32 | FP32 | cpu | 9.4 | 0.4298 | 89.62 | 88.95 | 116.08 | 1.31 | 11.16 | 10.42 | 8.35 | 803.3 | 1681.4 | 1680.8 | 3 |
| OpenVINO | FP32 | FP32 | cpu | 9.5 | 0.4298 | 90.76 | 90.25 | 92.37 | 1.02 | 11.02 | 10.42 | 7.75 | 744.0 | 1038.2 | 1094.4 | 3 |
| OpenVINO | FP16 | FP16 | cpu | 5.0 | 0.4299 | 95.2 | 94.45 | 95.3 | 1.01 | 10.5 | 9.89 | 7.63 | 771.3 | 1036.6 | 1097.0 | 3 |
| ONNX | FP16 | FP16 | cpu | 4.7 | 0.4284 | 134.0 | 133.9 | 134.13 | 1.0 | 7.46 | 7.06 | 8.19 | 1160.1 | 1823.7 | 1839.8 | 3 |
| TensorFlow GraphDef | FP32 | FP32 | cpu | 9.4 | 0.4298 | 147.86 | 147.62 | 148.2 | 1.0 | 6.76 | 6.77 | 7.52 | 1112.3 | 2564.2 | 2664.5 | 3 |
| TensorFlow SavedModel | FP32 | FP32 | cpu | 23.5 | 0.4298 | 150.24 | 149.51 | 150.49 | 1.01 | 6.66 | 6.69 | 7.5 | 1122.6 | 2379.2 | 2441.0 | 3 |
| OpenVINO | INT8 | INT8 | cpu | 3.2 | 0.4212 | 443.65 | 443.49 | 445.53 | 1.0 | 2.25 | 2.22 | 7.29 | 3283.8 | 1244.3 | 1413.9 | 3 |
