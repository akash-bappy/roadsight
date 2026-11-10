# R1.5: RT-DETR-l on our Jetson Orin NX

- Board: NVIDIA Jetson Orin NX Engineering Reference Developer Kit Super; date 2026-11-10 15:39 UTC
- Power mode: NV Power Mode: MAXN_SUPER 0; clocks: pinned -- GPU 1173 of 1173 max; CPU 1984 MHz on 8 core(s); railgate off
- Stack: ultralytics 8.4.126, torch 2.13.0+cu130, tensorrt 10.16.2.10, python 3.12.3
- Protocol: export+accuracy via ultralytics benchmark(); latency end-to-end (preprocess+inference+NMS) over --repeats independent passes after --warmup, batch 1, in-memory frames, conf=0.25
- Checkpoint: Table 3 RT-DETR-l (md5 21bc857365745594370b7933c5622624); test split sha256 77a1ac6415c4

**Anchor:** YOLO26n TensorRT FP16 today 10.283 ms end to end; paper 10.195 ms (+0.9%).

| Format | Precision (applied) | Test mAP50-95 | End-to-end ms (mean ± SD) | p90 ms | FPS | >= 30 FPS | Power W | mJ/frame | × YOLO26n FP16 | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| PyTorch | FP32 | 0.4658 | 108.153 ± 0.390 | 111.286 | 9.2 | no | 20.80 | 2240 | 10.5 | ✅ |
| TensorRT | FP32 (FP32) | 0.4654 | 42.061 ± 0.082 | 42.611 | 23.8 | no | 21.43 | 888 | 4.1 | ✅ |
| TensorRT | FP16 (FP16) | 0.4648 | 24.724 ± 0.009 | 24.991 | 40.5 | yes | 20.57 | 504 | 2.4 | ✅ |
| TensorRT | INT8 (INT8) | 0.4633 | 27.256 ± 0.098 | 27.769 | 36.7 | yes | 17.18 | 458 | 2.7 | ✅ |

Table 3 test mAP50-95 of this checkpoint: 0.465 (FP32/FP16 rows should match within ~0.002; INT8 may drop). Latency is end to end (preprocess + inference + postprocess), batch 1, conf 0.25, as the paper's edge table. RT-DETR has no NMS on any format.
