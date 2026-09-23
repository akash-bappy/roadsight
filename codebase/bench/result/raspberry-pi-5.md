# Edge benchmark: Raspberry Pi 5 Model B Rev 1.0

- Date: 2026-09-23 19:47 UTC
- Model: `best.pt` (md5 7dc03b7fa9b5)
- Dataset: 229 images / 229 labels, sha256 4ae892273aae
- imgsz 640 | mAP split: test | INT8 calibration: train | device: cpu
- Protocol: accuracy from one Ultralytics `benchmark()` validation pass; latency end-to-end (preprocess + inference + NMS) at batch 1 over 3 independent pass(es) of 64 in-memory frames after 50 warmup frames, at conf=0.25 (accuracy scored separately at conf=0.001)
- Power: INA3221 module rails sampled during each timed pass
- Clocks: pinned -- CPU 2400 MHz on 4 core(s) (applied governor performance, min = max frequency)
- Board idle: 0.7% of all cores busy before the sweep, loadavg 0.10 (enforced, limit 10.0%). CPU-format rows carry `foreign_cpu_pct`, the CPU other processes took during their worst timed pass.
- Cooldown: board held under 38.9C (auto: idle 35.9C + 3.0C margin) before each pair and each pass, max 180s wait
- Stack: ultralytics 8.4.129 | torch 2.13.0 | onnxruntime 1.30.0 | cuda 13.0

## Board state

| field | before | after |
|---|---|---|
| clocks | pinned -- CPU 2400 MHz on 4 core(s) | pinned -- CPU 2400 MHz on 4 core(s) |
| cpu_governor | performance | performance |
| cpu_mhz | 2400 | 2400 |
| thermal | cpu-thermal 36.4C | cpu-thermal 41.4C |
| throttled | 0x0 | 0xe0000 |

## Deployment results

Latency is end to end at batch 1: preprocess + inference + NMS. `e2e_sd` is
the spread BETWEEN pass means -- two formats closer together than that are
not distinguishable by this run. `p90` follows the MLPerf single-stream
convention and is the worst pass's p90. `foreign_cpu_pct` is how much of
the board other processes took during the worst timed pass -- on a quiet
board it is near zero, and a CPU row measured beside real load is not
comparable to one that was not.

| Format | precision_requested | precision_applied | backend_device | Size (MB) | peak_rss_mb | metrics/mAP50(B) | metrics/mAP50-95(B) | nms_path | pre_ms | infer_ms | nms_ms | e2e_ms | e2e_sd | e2e_p90 | fps_e2e | power_w | mJ/frame | FPS/W | foreign_cpu_pct | n_passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NCNN | FP16 | - | cpu | 4.8 | 970.5 | 0.797 | 0.4513 | raw head + ultralytics NMS (end2end unsupported by format) | 3.33 | 60.868 | 1.158 | 65.757 | 0.354 | 75.493 | 15.21 | - | - | - | 0.7 | 3 |
| NCNN | FP32 | - | cpu | 9.3 | 970.1 | 0.796 | 0.4522 | raw head + ultralytics NMS (end2end unsupported by format) | 3.402 | 62.235 | 1.132 | 67.181 | 0.28 | 75.954 | 14.89 | - | - | - | 1.5 | 3 |
| MNN | FP16 | - | cpu | 4.7 | 961.1 | 0.778 | 0.429 | in-graph end2end NMS | 3.578 | 85.919 | 0.496 | 90.497 | 0.158 | 91.821 | 11.05 | - | - | - | 0.7 | 3 |
| MNN | FP32 | - | cpu | 9.2 | 966.8 | 0.781 | 0.4294 | in-graph end2end NMS | 3.654 | 85.883 | 0.5 | 90.536 | 0.052 | 91.874 | 11.05 | - | - | - | 1.0 | 3 |
| MNN | INT8 | - | cpu | 2.5 | 958.9 | 0.783 | 0.4245 | in-graph end2end NMS | 3.607 | 86.052 | 0.476 | 90.636 | 0.239 | 92.599 | 11.03 | - | - | - | 1.0 | 3 |
| OpenVINO | FP16 | - | cpu | 5.0 | 1020.6 | 0.781 | 0.4301 | in-graph end2end NMS | 2.748 | 91.924 | 0.479 | 95.66 | 0.346 | 101.998 | 10.45 | - | - | - | 0.7 | 3 |
| OpenVINO | FP32 | - | cpu | 9.5 | 1031.6 | 0.781 | 0.4301 | in-graph end2end NMS | 3.428 | 91.442 | 0.474 | 95.767 | 0.133 | 101.706 | 10.44 | - | - | - | 0.8 | 3 |
| ONNX | FP32 | - | cpu | 9.4 | 995.2 | 0.781 | 0.4301 | in-graph end2end NMS | 5.531 | 122.287 | 0.468 | 128.797 | 0.171 | 135.005 | 7.76 | - | - | - | 0.9 | 3 |
| ExecuTorch | FP32 | - | cpu | 9.3 | 1041.5 | 0.797 | 0.452 | raw head + ultralytics NMS (end2end unsupported by format) | 3.469 | 124.684 | 1.244 | 129.821 | 0.139 | 135.322 | 7.7 | - | - | - | 1.5 | 3 |
| ONNX | INT8 | - | cpu | 2.8 | 1775.3 | 0.768 | 0.4109 | in-graph end2end NMS | 5.578 | 124.696 | 0.499 | 131.331 | 0.781 | 137.27 | 7.61 | - | - | - | 1.1 | 3 |
| ONNX | FP16 | - | cpu | 4.7 | 981.2 | 0.779 | 0.4307 | in-graph end2end NMS | 5.553 | 155.711 | 0.474 | 162.294 | 0.446 | 167.551 | 6.16 | - | - | - | 1.0 | 3 |
| TensorFlow GraphDef | FP32 | - | cpu | 9.4 | 1966.3 | 0.781 | 0.4301 | in-graph end2end NMS | 3.607 | 205.105 | 0.499 | 209.699 | 0.356 | 213.974 | 4.77 | - | - | - | 0.8 | 3 |
| TensorFlow SavedModel | FP32 | - | cpu | 23.6 | 1808.7 | 0.781 | 0.4301 | in-graph end2end NMS | 3.696 | 206.989 | 0.495 | 211.683 | 0.181 | 218.292 | 4.72 | - | - | - | 0.5 | 3 |
| PyTorch | FP32 | - | cpu | 5.1 | 836.3 | 0.778 | 0.4292 | native end2end head | 2.503 | 249.639 | 0.407 | 253.012 | 0.276 | 256.165 | 3.95 | - | - | - | 0.9 | 3 |
| TorchScript | FP32 | - | cpu | 9.6 | 899.3 | 0.781 | 0.4301 | in-graph end2end NMS | 3.414 | 337.024 | 0.433 | 341.243 | 0.579 | 344.629 | 2.93 | - | - | - | 0.9 | 3 |

### Accuracy detail

A row's mAP is only comparable to another row with the SAME `nms_path`.
This checkpoint is an end2end model, so formats that can export the
in-graph NMS branch do, and formats that cannot fall back to the raw head
scored at conf=0.001 -- which keeps low-confidence boxes the in-graph NMS
discards, and scores roughly 0.022 mAP50-95 higher for that reason alone.

| Format | precision_requested | nms_path | output_shape | precision(B) | recall(B) | metrics/mAP50(B) | metrics/mAP50-95(B) | calibration_split |
|---|---|---|---|---|---|---|---|---|
| PyTorch | FP32 | native end2end head | - | 0.819 | 0.731 | 0.778 | 0.4292 | - |
| ExecuTorch | FP32 | raw head + ultralytics NMS (end2end unsupported by format) | (1, 7, 8400) | 0.87 | 0.748 | 0.797 | 0.452 | - |
| MNN | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.887 | 0.718 | 0.781 | 0.4294 | - |
| MNN | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.881 | 0.715 | 0.778 | 0.429 | - |
| MNN | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.887 | 0.722 | 0.783 | 0.4245 | train |
| NCNN | FP32 | raw head + ultralytics NMS (end2end unsupported by format) | (1, 7, 8400) | 0.868 | 0.739 | 0.796 | 0.4522 | - |
| NCNN | FP16 | raw head + ultralytics NMS (end2end unsupported by format) | (1, 7, 8400) | 0.869 | 0.745 | 0.797 | 0.4513 | - |
| ONNX | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.886 | 0.715 | 0.781 | 0.4301 | - |
| ONNX | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.877 | 0.715 | 0.779 | 0.4307 | - |
| ONNX | INT8 | in-graph end2end NMS | (1, 300, 6) | 0.833 | 0.727 | 0.768 | 0.4109 | train |
| OpenVINO | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.886 | 0.715 | 0.781 | 0.4301 | - |
| OpenVINO | FP16 | in-graph end2end NMS | (1, 300, 6) | 0.886 | 0.716 | 0.781 | 0.4301 | - |
| TensorFlow GraphDef | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.886 | 0.715 | 0.781 | 0.4301 | - |
| TensorFlow SavedModel | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.886 | 0.715 | 0.781 | 0.4301 | - |
| TorchScript | FP32 | in-graph end2end NMS | (1, 300, 6) | 0.886 | 0.715 | 0.781 | 0.4301 | - |

### Ultralytics-reported inference time (for comparison)

The single-pass mean over the scored split that `benchmark()` returns, kept
so this table can be lined up against the older reports. It excludes
preprocessing and NMS and carries no dispersion; `e2e_ms` above is the
number to quote.

| Format | precision_requested | Inference time (ms/im) | FPS | e2e_ms | fps_e2e |
|---|---|---|---|---|---|
| PyTorch | FP32 | 259.47 | 3.85 | 253.012 | 3.95 |
| ExecuTorch | FP32 | 128.69 | 7.77 | 129.821 | 7.7 |
| MNN | FP32 | 85.74 | 11.66 | 90.536 | 11.05 |
| MNN | FP16 | 85.91 | 11.64 | 90.497 | 11.05 |
| MNN | INT8 | 85.78 | 11.66 | 90.636 | 11.03 |
| NCNN | FP32 | 61.08 | 16.37 | 67.181 | 14.89 |
| NCNN | FP16 | 60.54 | 16.52 | 65.757 | 15.21 |
| ONNX | FP32 | 122.41 | 8.17 | 128.797 | 7.76 |
| ONNX | FP16 | 156.03 | 6.41 | 162.294 | 6.16 |
| ONNX | INT8 | 124.56 | 8.03 | 131.331 | 7.61 |
| OpenVINO | FP32 | 90.93 | 11.0 | 95.767 | 10.44 |
| OpenVINO | FP16 | 91.58 | 10.92 | 95.66 | 10.45 |
| TensorFlow GraphDef | FP32 | 209.88 | 4.76 | 209.699 | 4.77 |
| TensorFlow SavedModel | FP32 | 211.06 | 4.74 | 211.683 | 4.72 |
| TorchScript | FP32 | 337.13 | 2.97 | 341.243 | 2.93 |

## Pairs that produced no row

| Format | precision_requested | backend_device | error | latency_error |
|---|---|---|---|---|
| CoreML | FP32 | cpu | CoreML export only supported on macOS and non-aarch64 Linux | - |
| CoreML | FP16 | cpu | CoreML export only supported on macOS and non-aarch64 Linux | - |
| CoreML | INT8 | cpu | CoreML export only supported on macOS and non-aarch64 Linux | - |
| TensorFlow Edge TPU | FP32 | cpu | Edge TPU export only supported on non-aarch64 Linux | - |
| TensorFlow Edge TPU | INT8 | cpu | Edge TPU export only supported on non-aarch64 Linux | - |
| TensorRT | FP32 | cpu | inference not supported on CPU | - |
| TensorRT | FP16 | cpu | inference not supported on CPU | - |
| TensorRT | INT8 | cpu | inference not supported on CPU | - |
| IMX | FP32 | cpu | IMX only supported for YOLOv8n and YOLO11n | - |
| IMX | INT8 | cpu | IMX only supported for YOLOv8n and YOLO11n | - |
| LiteRT | FP32 | cpu | LiteRT benchmark only supported on Linux x86 and macOS | - |
| LiteRT | INT8 | cpu | LiteRT benchmark only supported on Linux x86 and macOS | - |
| OpenVINO | INT8 | cpu | No module named 'nncf' | - |
| PaddlePaddle | FP32 | cpu | No module named 'x2paddle' | - |
| TensorFlow SavedModel | INT8 | cpu | worker killed by signal 9 before producing a row. Almost always the OOM killer on this board: check `journalctl -k | grep -i "killed process"`. Exclude the pair with --skip-pair saved_model:8. | - |
| TorchScript | FP16 | cpu | FP16 TorchScript export is only supported on GPU, i.e. use device=0. | - |
