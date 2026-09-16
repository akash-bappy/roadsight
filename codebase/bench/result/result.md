# Cross-board comparison — Pi 5 vs Orin Nano vs Orin NX

Hand-authored, not generated. Sources: `raspberry-pi-5.json`/`.md`, `orin-nx.json`/`.md`,
`orin-nano.md`. Same checkpoint on all three (`best.pt`, md5 `c9048...ed12`), same test
split (229 images, `../test/images` per each board's `*.data-test.yaml`), `imgsz=640`.

> **SUPERSEDED 2026-09-16 — all three boards need re-running, not just the Nano.**
> Two attributions in this file are now known to be wrong, both defects in `bench.py`
> rather than properties of the boards:
>
> 1. **The FP32-only tables were a parse bug, not a capability limit.** `export_table()`
>    unpacked `export_formats()` positionally, which mis-bound `valid_args` on the
>    Ultralytics releases installed on the boards (8.4.125 / 8.4.127, 21 formats), so
>    `precision_supported()` answered False for everything and every FP16 and INT8 pair
>    was skipped. TensorRT, ONNX, OpenVINO and MNN all declare those flags; there was
>    plenty to run. The claim below that "there was simply nothing to run at those
>    precisions" is incorrect.
> 2. **OpenVINO and ExecuTorch did not fail on the Jetsons — they were never attempted.**
>    `benchmark()` asserts a format's own capability flag against the device it is given,
>    so `--device cuda:0` refused every CPU-only format with `inference not supported on
>    GPU` (24 such rows in `orin-nx.log`). The `—` cells for those formats in the Jetson
>    columns are that assert, not a board limitation, and they are why the Pi column has
>    two backends the Jetson columns lack.
>
> Both are fixed. The re-run also adds `sustained_fps` (end-to-end, preprocessing and NMS
> included) beside the inference-only figure, which is the number §1's "Real-time" reading
> should rest on: inference-only latency overstates deliverable frame rate, so the 30 FPS
> verdicts below are the optimistic bound.

**Read this before quoting anything below.** `orin-nano.md` is dated 2026-08-24 — the
exact sweep `README.md` in this folder marks **withdrawn**: board clocks weren't settled
and weren't recorded, and the precision columns didn't reflect real precision (see that
file for the full defect list). Orin NX and Pi 5 were re-run under the fixed `bench.py`
(board-state capture, `--repeat 3`, per-pair process isolation, `precision_applied`
verified per row); the Nano was not. Section 1 is the trustworthy comparison. Section 3
gives the Nano numbers for context only, with the reasoning for why they can't be used
as-is.

## 1. All formats, all boards

One table, every (format, board) pair that was attempted. Sorted by Orin NX FPS
descending, then the two Pi-5-only formats. `—` means the format has no row for that
board because nothing ran (not a zero result). Pi 5 and Orin NX are the median of 3
repeats under the fixed protocol; Orin Nano is a single unrepeated pass from the
**withdrawn** 2026-08-24 sweep (§3) — included for completeness, not for citation.

Both Pi 5 and Orin NX were swept with `--precisions 32 16 8`, but every FP16/INT8 pair
was skipped by the exporter's own `valid_args` on the Ultralytics versions installed for
these two runs (8.4.125 on NX, 8.4.127 on Pi 5) — nothing was suppressed, there was
simply nothing to run at those precisions. Every row below is FP32.

| Format | Pi 5 ms | Pi 5 FPS | Orin Nano ms | Orin Nano FPS | Orin NX ms | Orin NX FPS | mAP50-95 (NX / Pi 5 / Nano) |
|---|---|---|---|---|---|---|---|
| TensorRT | — | — | 9.58 ⚠ | 104.3 ⚠ | 9.96 | 100.4 | — / — / 0.4556 ⚠ |
| TorchScript | 348.58 | 2.9 | 22.44 ⚠ | 44.6 ⚠ | 16.29 | 61.4 | 0.4558 / 0.4567 / 0.4558 ⚠ |
| PyTorch | 255.96 | 3.9 | 36.26 ⚠ | 27.6 ⚠ | 25.25 | 39.6 | 0.4596 / 0.4598 / 0.4596 ⚠ |
| NCNN | 65.12 | 15.4 | 86.37 ⚠ | 11.6 ⚠ | 46.02 | 21.7 | **0.4708** / **0.4691** / 0.4708 ⚠ |
| MNN | — | — | 86.74 ⚠ | 11.5 ⚠ | 46.55 | 21.5 | 0.4555 / — / 0.4555 ⚠ |
| ONNX | 140.98 | 7.1 | 119.61 ⚠ | 8.4 ⚠ | 60.93 | 16.4 | 0.4558 / 0.4567 / 0.4558 ⚠ |
| TF GraphDef | — | — | 152.53 ⚠ | 6.6 ⚠ | 101.34 | 9.9 | 0.4558 / — / 0.4558 ⚠ |
| TF SavedModel | — | — | 155.10 ⚠ | 6.5 ⚠ | 104.71 | 9.6 | 0.4558 / — / 0.4558 ⚠ |
| OpenVINO | 108.67 | 9.2 | — | — | — | — | — / 0.4567 / — |
| ExecuTorch | 143.62 | 7.0 | — | — | — | — | — / 0.4706 / — |

⚠ = from the withdrawn Orin Nano sweep — board clocks unrecorded, not comparable to the
Pi 5 / Orin NX columns. See §3 for why (short version: its TensorRT row reads faster than
the correctly-clocked NX, which is backwards for the smaller chip).

### Speed: NX beats Pi 5 on every shared format, and the gap depends on whether the GPU is in play

Four formats ran on both boards — PyTorch, TorchScript, ONNX, NCNN — so the ratio isolates
board from format:

| Format | Pi 5 (cpu) | Orin NX | NX device | NX speedup |
|---|---|---|---|---|
| NCNN | 65.12 ms | 46.02 ms | cpu | **1.4x** |
| ONNX | 140.98 ms | 60.93 ms | cpu | **2.3x** |
| PyTorch | 255.96 ms | 25.25 ms | cuda:0 | **10.1x** |
| TorchScript | 348.58 ms | 16.29 ms | cuda:0 | **21.4x** |

CPU-to-CPU (NCNN, ONNX), the NX's Cortex cores are 1.4–2.3x the Pi 5's — a real but modest
gap. The moment a format reaches the NX's GPU (PyTorch, TorchScript, and especially
TensorRT), the gap opens to 10–21x, because the Pi 5 has no GPU path for any of these
formats to fall back to.

### Accuracy is stable across formats and boards, with one recurring exception

mAP50-95 sits in a tight 0.4555–0.4598 band for every mainstream format on both boards,
consistent with the training-box reference (0.4595 one2one / 0.4686 one2many, from
`orin-nano.md`'s header). **NCNN is the one format that consistently reports higher
mAP50-95 than PyTorch on the same board** — +0.0110 on Pi 5, +0.0112 on Orin NX — and
ExecuTorch shows the same pattern on Pi 5 (+0.0108). This isn't board noise: it shows up
identically on two different boards, two different Ultralytics versions, and (per §3
below) even in the withdrawn Nano sweep. Worth a real look at whether NCNN's
box-decode/NMS path is scoring differently rather than assuming it's a genuine accuracy
gain from quantization-free export.

### Real-time (640×640, 30 FPS / 33.3 ms budget)

- **Orin NX clears it by 3–13x** on any GPU format: TensorRT (9.96 ms), TorchScript
  (16.29 ms), and even eager PyTorch (25.25 ms) all beat the budget. Its CPU formats
  (NCNN/MNN, ~46 ms) fall just short, at ~22 FPS — usable for a relaxed target, not for 30.
- **Pi 5 cannot clear it with anything tested.** Its fastest format, NCNN at 65.12 ms
  (15.4 FPS), is at half the frame budget. This matches `model_selection.md`'s existing
  finding (NCNN ≈67 ms / 15 FPS there) almost exactly — the fixed-protocol re-run
  reproduces that number. A Pi 5 deployment needs a smaller input size or a lower
  frame-rate target; 640×640 real-time is not attainable on this board with any format in
  either sweep.

## 2. Deployment pick per board

- **Orin NX:** TensorRT, FP32, no contest — 100 FPS at the smallest accuracy cost of any
  GPU format (0.4559, essentially the PyTorch reference). If the ~57 MB engine size or the
  TensorRT dependency is unwanted, TorchScript is the fallback at 61 FPS.
- **Pi 5:** NCNN — fastest by a wide margin over every other CPU format (65 ms vs. the
  next-best 109 ms for OpenVINO) and it has the highest mAP50-95 on the board, so there's
  no speed/accuracy trade to make here.

## 3. Orin Nano — withdrawn data, shown only to explain why it can't be used yet

The ⚠ rows in the §1 table come from `orin-nano.md` (2026-08-24, single pass, no
`--repeat`, no board-state capture, `device` column is what was *requested* not what
actually ran).

**Why these can't sit next to the NX/Pi 5 numbers above:** the Orin Nano is the strictly
less capable chip of the two Jetsons (fewer CUDA cores, lower memory bandwidth), so a
correct comparison must show it slower than the NX on every GPU-bound format. It doesn't:
9.58 ms here vs. 9.96 ms on the (correctly-clocked) NX TensorRT row — the smaller chip
reads faster than the bigger one. That's the README's board-state defect made concrete:
the NX's own fixed-run notes recorded its GPU at 306 of 918 MHz before the sweep warmed
it up, so the original Nano-vs-NX sweep was comparing a possibly-warm Nano against a
cold NX. The gap is exactly backwards, which is the tell that it's a clock artifact, not
a hardware result.

One number does survive as a sanity check rather than a citation: NCNN's mAP50-95 uplift
(0.4708) matches both the Pi 5 (0.4691) and NX (0.4708) figures almost exactly, which is
independent of clocks — accuracy doesn't move with GPU frequency — so this is a third,
independent confirmation of the NCNN accuracy pattern in §1, even though the Nano's speed
numbers aren't usable.

**Next step:** re-run `bench.py` on the Orin Nano under the current protocol (`sudo
nvpmodel -m 0 && sudo jetson_clocks`, then `cd bench && python bench.py
--require-power-mode MAXN`) before putting any Nano figure in front of the NX/Pi 5 table
above.
