# Benchmark results: status and history

The procedure for producing these reports is in [`../bench.md`](../bench.md).
This file records what each sweep in this folder is worth, and why.

## Status of the reports here

The current reports are the Orin NX sweep of 2026-09-22 and the Orin Nano and
Raspberry Pi 5 sweeps of 2026-09-23. All three use checkpoint
`model_md5 7dc03b7f...` on the same scored split (`dataset.sha256 4ae89227...`),
with 3 timed passes per pair, and all three carry `clocks` and `idle_load`
records: clocks pinned, idle load enforced under 10%. They replaced the
2026-09-18/19 reports scored below, which survive only in git history.

**The Pi 5 mAP column now lines up with the Jetsons'.** The earlier Pi run used
Ultralytics 8.4.145, where the default `nms: None` exports the raw head from
every format, and it scored about 0.452 against the Jetsons' 0.4298. `bench.py`
now requests the end2end head explicitly (`settings.head`), and the re-run gives
`(1, 300, 6)` outputs and ONNX FP32 mAP50-95 0.4301 (Jetsons 0.4298). The
0.0003 gap is numerical and within the noise of a 229-image split.

What the current reports still do not support:

- **Precision on CPU formats.** `precision_applied` is `-` on every CPU row.
  MNN FP32/FP16/INT8 all run at about 90.5 ms on the Pi. ONNX INT8 is no faster
  than FP32, and ONNX FP16 is slower (162 vs 129 ms) because the CPU execution
  provider has no FP16 kernels. On the Pi's Cortex-A76, NCNN and OpenVINO may
  compute in FP16 even for FP32 rows by default. Read the precision column on
  CPU rows as export/storage precision only. TensorRT is the only format where
  compute precision is confirmed.
- **mAP across `nms_path` values.** NCNN and ExecuTorch cannot export the
  in-graph NMS, and they score about 0.022 higher for that reason alone.
  Compare mAP only within one `nms_path`. PyTorch is labelled `native end2end
  head` on the Pi and Nano but `raw head + ultralytics NMS` on the NX, with the
  same mAP. The label differs, not the model.
- **Energy on the Pi.** The Pi has no INA3221, so its power columns are empty,
  even though the report header says "INA3221 module rails sampled" (that line
  is printed unconditionally). A Pi energy figure needs an external meter, and
  it would measure the whole board, not the Jetsons' module rails.
- **A clean thermal record on the Pi.** `vcgencmd get_throttled` went from
  `0x0` before the sweep to `0xe0000` after it (frequency cap, throttling and
  soft temperature limit all occurred). Only before/after is recorded, so the
  event cannot be tied to a row. Pass means agree to within 0.8 ms and match
  Ultralytics' own inference timings, which suggests the timed passes were not
  affected; an export step is the likelier cause. Two Pi pairs (MNN FP16,
  NCNN FP32) also started after the cooldown timed out at 40-41C.
- **Identical stacks.** The Pi ran Ultralytics 8.4.129, numpy 2.5.3 and
  OpenVINO 2026.3.1; the Jetsons ran 8.4.126, 1.26.4 and 2026.3.0. The Pi's
  exact environment is `raspberry-pi-5.orin-nx-stack.requirements.txt`;
  `raspberry-pi-5.requirements.txt` is the earlier 8.4.145 environment. The
  "cuda 13.0" in the Pi header is the version torch was built against; the Pi
  has no GPU (`cuda_available: False`).

On statistics: `e2e_sd` comes from 3 passes, so a 95% interval is about 4.3
times it. `p90` comes from 64 frames per pass, so it follows the MLPerf
single-stream convention but is not MLPerf-compliant (which requires at least
1024 queries). mAP is a single pass on 229 images, so format differences under
about 0.005 need bootstrap intervals before they are called real.

`stack.lock.json` is left over from the 2026-09-21 harness, which enforced a
cross-board stack lock. That enforcement was removed on 2026-09-22, and nothing
reads this file now.

## The 2026-08-24 sweep, withdrawn

That sweep produced three reports from checkpoint md5
`c9048a710db9f2c1277726720fed1d12`. It had two independent defects, and neither
one showed up in its output: the Orin NX was not in an operating state
comparable with the Orin Nano, and the FP32 / FP16 / INT8 axis never took
effect on any of the three boards. Both defects reached the paper. The control
measurement below was taken on the training box (RTX 2080 Ti, Ultralytics
8.4.60, TensorRT 10.16.1.11) on 2026-08-25.

### The Orin NX was not in a comparable operating state

The sweep put the Orin Nano at 9.58 ms on TensorRT and the Orin NX at 19.86 ms.
The NX has strictly more GPU headroom than the Nano, so the ranking is backwards.

Splitting the FP32 rows by the processor each backend actually uses separates the
anomaly cleanly:

| Backend | Runs on | Nano (ms) | NX (ms) | Faster |
|---|---|---|---|---|
| TensorRT | GPU | 9.58 | 19.86 | Nano, 2.07x |
| TorchScript | GPU | 22.44 | 36.51 | Nano, 1.63x |
| PyTorch | GPU | 36.26 | 36.15 | tie |
| ONNX | CPU | 119.61 | 92.00 | NX, 1.30x |
| MNN | CPU | 86.74 | 62.13 | NX, 1.40x |
| TensorFlow SavedModel | CPU | 155.10 | 135.38 | NX, 1.15x |
| TensorFlow GraphDef | CPU | 152.53 | 135.96 | NX, 1.12x |
| NCNN | CPU | 86.37 | 214.79 | see below |

Every GPU backend favours the Nano. Every CPU backend except NCNN favours the NX,
by roughly the margin the two CPUs' core counts and clocks predict. A healthy CPU
beside a slow GPU is a GPU clock symptom, not a silicon difference and not an
arithmetic error in the harness.

NCNN is the exception and it is instructive rather than contradictory. Its three
NX passes returned **214.79, 67.03 and 252.78 ms** for a byte-identical model
(mAP 0.4708 and 9.3 MB in all three). The fastest of those, 67.03 ms, beats the
Nano's best of 86.37 ms exactly as the CPU comparison predicts; the other two do
not. A 3.8x spread on unchanged work means the NX was not in a steady state at
all, and that spread is wider than the entire Nano-versus-NX gap the table was
being used to argue about. The Nano's own NCNN spread over the same three passes
is 86.37 to 91.11 ms.

**Vendor anchor.** Published Ultralytics figures for stock YOLO26n, TensorRT,
640 px (`model_selection.md` §3c, fetched 2026-08-22) put
the two boards within 7 percent of each other, with the NX slightly ahead:

| Device | Published FP32 | Archived FP32 | Ratio |
|---|---|---|---|
| Orin Nano Super | 7.53 ms | 9.58 ms | 1.27x slower |
| Orin NX 16 GB | 7.01 ms | 19.86 ms | 2.83x slower |

A different checkpoint and a different JetPack make the absolute values
non-comparable, which is why the ratio column is the one that matters. The Nano
is off by an amount a checkpoint difference explains. The NX is not. Published
order is NX ahead by 1.07x; archived order is Nano ahead by 2.07x.

**Leading hypothesis, not a finding.** The evidence identifies *where* the defect
is (the NX GPU clock domain) and rules out the harness arithmetic, the
checkpoint, and the CPU. It does not identify the cause, because the archived run
recorded no power mode, no clock state and no thermal reading. `nvpmodel` mode
and whether `jetson_clocks` was applied are the first suspects; a TensorRT
version difference between the two boards is the second, and is equally
unrecorded, since the old header printed only `ultralytics.__version__`. The
three archived runs turned out to be on 8.4.125 (NX), 8.4.126 (Nano) and 8.4.127
(Pi), which nobody knew at the time. Both suspects are settled by the re-run.

### The precision axis never took effect

For every format except TensorRT, the FP32, FP16 and INT8 rows carry identical
mAP **and** identical export size. The same artifact was measured three times
under three labels:

| Board | Format | mAP, all three passes | MB, all three passes |
|---|---|---|---|
| Jetsons | ONNX | 0.4558 | 9.4 |
| Jetsons | MNN | 0.4555 | 9.2 |
| Jetsons | NCNN | 0.4708 | 9.3 |
| Pi 5 | OpenVINO | 0.4567 | 9.5 |
| Pi 5 | NCNN | 0.4691 | 9.3 |
| Pi 5 | ExecuTorch | 0.4706 | 9.3 |

Two distinct mechanisms produce this, and they need different fixes.

**A. The flag never reached the exporter.** Ultralytics declares per-format
`valid_args` and silently drops anything absent from it. NCNN declares
`['batch', 'half']`, so `int8=True` was discarded without a word. ExecuTorch and
TensorFlow GraphDef declare only `['batch']`. PyTorch declares nothing at all.
The old script labelled each row by the flag it *requested*, so a dropped flag
became a precision column.

**B. The flag was accepted and changed nothing.** OpenVINO and ONNX both declare
`int8`, and both returned an INT8 export byte-identical in size to their FP32
one, with identical mAP. `valid_args` cannot catch this; only inspecting the
artifact can.

TensorRT is the one format where the flags do reach the builder, and even there
the engine came out at 57.2 MB and within 1 percent of the same latency in all
three passes on both Jetsons. Published FP16 speedups for these boards are
1.65x (Nano) and 1.70x (NX). The archived FP16 speedup was 1.00x.

### Run order was read as precision

The three passes always ran FP32, then FP16, then INT8, once each, inside a
single process. Precision and position in the sweep were therefore perfectly
confounded, and on the Pi the third pass came out systematically faster than the
first for artifacts that the previous section shows were unchanged:

| Pi 5 format | FP32 pass | FP16 pass | INT8 pass | Pass 3 vs pass 1 |
|---|---|---|---|---|
| ONNX | 217.66 | 220.63 | 150.35 | 1.45x faster |
| OpenVINO | 168.73 | 167.57 | 119.32 | 1.41x faster |
| NCNN | 148.82 | 148.80 | 69.40 | 2.14x faster |
| ExecuTorch | 209.20 | 209.73 | 160.42 | 1.30x faster |
| PyTorch | 297.90 | 338.16 | 348.05 | 1.17x *slower* |

The exported formats all speed up in the third pass and eager PyTorch does not,
which is the signature of a process-level effect (library load order, thread
pools, page cache, board thermals) rather than of quantization. `NCNN INT8` at
69.40 ms is that artifact, and it reached the abstract as the Raspberry Pi's
headline **14.41 FPS**.

### A control on known-good hardware

To confirm the FP16 path itself is sound and the defect is board-side, the same
checkpoint was built through the same Ultralytics code path on the training box:

| Engine | Size | Latency | mAP | Precision read from builder log |
|---|---|---|---|---|
| TensorRT FP32 | 11.2 MB | 3.17 ms | 0.4558 | `building FP32 engine` |
| TensorRT FP16 | 6.6 MB | 1.34 ms | 0.4554 | `building FP16 engine` |

An effective FP16 flag produces a smaller engine, a 2.37x speedup and a small
accuracy shift. The archived Jetson engines showed none of the three. Note also
that the same ONNX builds to 11.2 MB here and to 57.2 MB on both Jetsons; Jetson
engines are normally larger, but a 5x difference that is *also* invariant across
three precisions is a second reason to check the TensorRT version on those
boards during the re-run.

## How the 2026-09-18/19 sweep scored

A historical record, kept as written. It scores that sweep against the four
criteria **as they stood in 2026-09**, some of which named fields (`spread_x`,
`suppressed`, `artifact_sha`) that the harness of the day did not in fact emit;
the acceptance checks in `bench.md` supersede them. Read this as the account
of a sweep, not as a check anyone can re-run.

Against the four criteria as they then stood, as run:

1. **Partially met.** Both Jetsons report a locked power mode held across the
   sweep and the same TensorRT (10.16.2.10), but the modes are *not* the same:
   the Orin NX ran at 40W, the Orin Nano at 25W. Each board is at its own
   maximum, which is the right choice for a deployment question and the wrong
   one for a like-for-like silicon comparison. Say which is being asked before
   quoting a cross-board delta.
   One further wrinkle: the Nano's `cpu_mhz` fell from 1728 to 806 between the
   before and after readings, under the `schedutil` governor. Its GPU stayed
   pinned at 1020 MHz, so the TensorRT and TorchScript rows are unaffected, but
   its CPU-backend rows (NCNN, ONNX, OpenVINO, MNN, TensorFlow) were measured
   across a falling clock and should not be compared with the NX's, which held
   1497 MHz throughout.
2. **Met.** TensorRT FP16 carries `precision_applied: FP16` and a smaller engine
   on both Jetsons (7.7 vs 11.2 MB on the Nano, 7.5 vs 11.2 MB on the NX).
3. **Met.** `suppressed` is empty on all three boards. The pairs that produced
   no row are listed in each report with the reason, and all are platform
   limitations (CoreML on aarch64, Edge TPU, LiteRT, IMX, Paddle) except
   `saved_model:8` on the Nano, killed by the OOM killer.
4. **Not met.** `repeat` is unset on all three boards: one export and one
   validation per pair, no warmup, so there is no `spread_x` and no latency
   figure has a variance. This is the one acceptance criterion the sweep does
   not satisfy. A repeated sweep is required before any close-run cross-board
   or cross-format ordering is asserted -- see the NCNN
   instability in the Orin NX section above, which is precisely the failure mode repeats detect.

Two rows also want a sentence in any write-up rather than silence: OpenVINO INT8
on the Nano at 347.63 ms, a five-fold regression against its own FP32 at 71.75
ms, and the `saved_model:8` OOM kill.
