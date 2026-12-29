# Why TensorRT INT8 is slower than FP16 (Orin Nano, 2026-12-29)

Ultralytics 8.4.126 keeps all 88 sigmoid activations in FP32 when it exports INT8. The engines below come
from the same ONNX file and calibration cache of `yolo26n-zoo.pt`; only the precision settings differ.

| Engine | GPU time (ms) | FP32 convolutions | INT8/FP32 conversions | Test mAP50-95 |
|---|---|---|---|---|
| FP16 | 3.99 | 0 | 0 | 0.423 |
| INT8 as exported (sigmoids in FP32) | 4.32 | 20 of 102 | 36 (0.77 ms) | 0.394 |
| INT8 without the sigmoid constraint | 3.39 | 4 of 102 | 3 (0.10 ms) | 0.384 |

- GPU time: mean of three `trtexec --loadEngine=<engine> --iterations=600 --duration=0` runs (spread below 0.02 ms),
  MAXN_SUPER, clocks pinned. It excludes pre- and postprocessing.
- `p_*.json` and `l_*.json`: per-layer times and layer precisions (`--dumpProfile --exportProfile --exportLayerInfo`,
  300 iterations). Profiling adds overhead, so its per-layer sums exceed the GPU times above.
- Measured on the Orin Nano only. `build.py` builds the engines.
