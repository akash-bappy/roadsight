# Edge benchmark protocol, and why the 2026-08-24 sweep was withdrawn

**The archived sweep in `bench/result/` must not be quoted.** It contains two
independent defects, neither of which was visible in the output it produced: the
Orin NX was not in an operating state comparable with the Orin Nano, and the
FP32 / FP16 / INT8 axis never took effect on any of the three boards. Both
defects reached the paper. `bench.py` has been rebuilt around controls that make
each of them either impossible or loud.

> **What this document is not.** It is not a results section. No latency figure
> here is quotable, including the ones in the evidence tables: they are printed
> to show why they cannot be trusted. Quotable numbers require the re-run
> described in [§5](#5-reproducing).

Source of record: `bench/result/orin-nano.md`, `orin-nx.md` and
`raspberry-pi-5.md`, produced 2026-08-24, all three from checkpoint md5
`c9048a710db9f2c1277726720fed1d12`. The control measurement in
[§2.4](#24-a-control-on-known-good-hardware) was taken on the training box
(RTX 2080 Ti, Ultralytics 8.4.60, TensorRT 10.16.1.11) on 2026-08-25.

---

## 1. Protocol

The tuned checkpoint is exported to every format Ultralytics can build on the
board, and each export is scored on the **held-out test split** (229 images, 467
instances) at batch size 1 and 640x640 input.

Ultralytics' own `benchmark()` does the export-and-score loop and returns Format
/ Status / Size / mAP50-95 / Inference time / FPS. Everything `bench.py` adds
exists to make the resulting rows comparable with each other and across boards.

Three details of `benchmark()` determine how the output must be read.

- **`benchmark()` has no `split=` argument.** Its validation call is a fixed
  argument list with no `split` and no `**kwargs` (its own `**kwargs` go to
  `export()`, not `val()`), so `val()` falls back to `split: val`. Passing
  `split=` forwards it to the exporter and changes nothing about what is scored.
  The only lever is the data yaml, so `bench.py` writes a copy whose `val:` key
  points at the test images. Without this the edge table's mAP column would be
  validation while the accuracy tables are test.
- **The mAP column is not a full test evaluation.** `benchmark()` validates at
  batch=1 conf=0.001 through whichever head the export baked in, which on this
  checkpoint lands about 0.013 below the published test figure for *every*
  format including PyTorch. Compare formats against each other and against the
  PyTorch row in the same report, never against the paper's accuracy table.
- **"Inference time (ms/im)" is model inference only.** Preprocessing and
  postprocessing are excluded. That matters against YOLO26: its NMS-free head
  spends about 0.1 ms postprocessing where the other families spend 1.2 to
  1.6 ms, and this column does not show it. Any end-to-end claim has to add the
  postprocess figure from validation.

---

## 2. Why the archived sweep was withdrawn

### 2.1 The Orin NX was not in a comparable operating state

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
640 px ([`model_selection.md` §3c](model_selection.md), fetched 2026-08-22) put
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

### 2.2 The precision axis never took effect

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

### 2.3 Run order was read as precision

The three passes always ran FP32, then FP16, then INT8, once each, inside a
single process. Precision and position in the sweep were therefore perfectly
confounded, and on the Pi the third pass came out systematically faster than the
first for artifacts that §2.2 shows were unchanged:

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

### 2.4 A control on known-good hardware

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

---

## 3. Controls now in `bench.py`

Each control closes a specific defect above.

1. **Board state is recorded** (`device_state()`), before and after the sweep:
   `nvpmodel` power mode, GPU devfreq current and maximum, CPU online mask,
   governors and clocks, every thermal zone, `jetson_clocks`, JetPack, and the
   Pi 5 equivalents including `get_throttled`. Closes §2.1's unrecoverability.
2. **`--require-power-mode` aborts before any export** when the detected mode
   does not match. This is the single check that would have caught the NX result
   while the board was still on the bench.
3. **The software stack is recorded**: torch, torchvision, CUDA, cuDNN,
   TensorRT, OpenVINO, MNN, NCNN, TensorFlow, numpy, OpenCV, Python, and the
   active onnxruntime execution providers.
4. **A precision is skipped unless the format declares it** in `valid_args`,
   with the reason printed. Closes §2.2 mechanism A.
5. **Every export is hashed.** A precision whose artifact is byte-identical to
   that format's FP32 build is marked `precision_effective: no`, kept out of the
   summary, listed under "Suppressed rows", and the process exits 2. Closes
   §2.2 mechanism B.
6. **The applied precision is observed, not assumed.** The worker taps the
   Ultralytics logger for the TensorRT builder's own `building FP16 engine` line,
   which is the only place the precision actually built is stated. Where no such
   line exists, the artifact hash is the evidence, and a precision with neither
   is recorded as `FP16?` rather than `FP16`.
7. **Pair order is shuffled per repeat** and `pass_index` is recorded, so a
   residual position-in-sweep effect is measurable instead of being read as a
   quantization result. Closes §2.3.
8. **Each (format, precision) pair runs in its own subprocess.** This is what
   makes shuffling safe: TensorFlow, MNN and PaddlePaddle contend over protobuf
   and CPU thread pools when they share an interpreter, so a fixed in-process
   order was itself a confound. It also retires the old "no subprocess
   isolation" caveat, since a segfault is now one failed row rather than a lost
   sweep.
9. **`--repeat` defaults to 3** and the report gives median with min, max and
   spread. One pass from this harness cannot separate a result from noise, per
   the NCNN figures in §2.1.
10. **`--warmup-seconds` runs the checkpoint before timing**, so a DVFS ramp does
    not land on whichever format happened to go first.
11. **`backend_device` records where a row actually ran.** `--device cuda:0` is
    what was requested; ONNX without a CUDA execution provider, and every
    TensorFlow, MNN, NCNN and OpenVINO build, run on the CPU regardless. The
    archived table labelled those rows `cuda:0`, inviting a reader to compare a
    CPU number against a TensorRT number as if both used the GPU.

---

## 4. Output

Three files per board, named after the detected board rather than timestamped, so
one stem is one device. A previous set is moved to `result/archive/` first.

```
result/<board>.json    source of record
result/<board>.md      the same content laid out to be read
result/<board>.log     every worker's Ultralytics output, verbatim
```

The JSON top level is `board`, `slug`, `date`, `platform`, `machine`, `model`,
`model_md5`, `data`, `settings`, `device_state` (`before` / `after`), `software`,
`onnx_providers`, `suppressed`, `summary` and `runs`.

`summary` holds one entry per reportable (format, precision) cell with
`ms_median`, `ms_min`, `ms_max`, `spread_x`, `FPS_median` and `n`. `runs` holds
every individual pass with its `pass_index`, `repeat`, `artifact_sha`,
`precision_requested`, `precision_applied` and `precision_effective`, so a later
question about dispersion or pass order does not require re-running the sweep.
Suppressed rows stay in `runs` and are absent from `summary`: the evidence is
kept, the number is not reportable.

---

## 5. Reproducing

Board setup is part of the measurement, not preparation for it. Every board in a
multi-device table has to run in the same mode.

```bash
sudo nvpmodel -m 0          # MAXN / MAXN SUPER; confirm with `nvpmodel -q`
sudo jetson_clocks          # lock clocks so DVFS does not ramp mid-sweep
# let the board sit until temperatures settle, then:
cd bench && python bench.py --require-power-mode MAXN
```

The Pi 5 has no `nvpmodel` equivalent. Give it active cooling and check
`pi_throttled` in the report header afterwards; a non-zero bitfield means the
firmware capped the clock at some point during the run.

```bash
python bench.py --format engine        # one format only
python bench.py --precisions 32 16     # skip INT8
python bench.py --repeat 5 --seed 7    # more passes, different shuffle
python bench.py --warmup-seconds 60    # longer ramp before timing
python bench.py --no-precision-filter  # reproduce the archived behaviour
```

`bench/` is self-contained and is what gets copied to the device: `bench.py`,
`best.pt`, and `result/`. It imports nothing from the rest of the repo, so the
board needs only that folder plus the dataset. `--data` defaults to
`../data/data.yaml`, which resolves inside the checkout; point it elsewhere on a
device where only `bench/` was copied.

**What the re-run has to demonstrate** before its numbers are quotable:

1. Both Jetsons report the same power mode and locked clocks in `device_state`,
   and the same TensorRT version in `software`.
2. TensorRT FP16 shows a distinct `artifact_sha`, a smaller engine and
   `precision_applied: FP16` sourced from the builder log. If FP16 still matches
   FP32 byte for byte, the run fails rather than emitting two rows.
3. `suppressed` is either empty or contains only pairs that are then absent from
   the paper's table.
4. `spread_x` is small enough that the differences being reported exceed it.

---

## 6. Known limitations

- **The archived sweep cannot be repaired, only replaced.** Nothing in it records
  the operating state, so the §2.1 hypothesis cannot be tested against the
  existing files.
- **The suppression check is one-sided.** An artifact hash that *differs* proves
  the flag changed the model; it does not prove the change was the requested
  precision. Only TensorRT states its precision in a log. For other formats a
  differing hash plus a plausible size change is the strongest available
  evidence.
- **`--repeat` bounds noise, it does not remove drift.** Shuffling makes a
  position effect measurable through `pass_index`; it does not correct one. A
  sweep whose thermal reading moved materially between `before` and `after`
  should be rerun with better cooling, not averaged.
- **The mAP column stays a `benchmark()` validation**, not a full test
  evaluation, for the reason in §1. It is fit for comparing formats and unfit
  for the paper's accuracy claims.
- **Vendor figures are vendor figures.** The §2.1 anchor comes from Ultralytics'
  device guides for stock YOLO26n, not from this checkpoint. It supports a claim
  about the *ratio* between two boards and nothing more.

---

## 7. References

Ultralytics benchmark mode: <https://docs.ultralytics.com/modes/benchmark>.

Published device latencies quoted in §2.1 come from the Ultralytics NVIDIA
Jetson and Raspberry Pi guides, fetched 2026-08-22 and recorded in
[`model_selection.md` §9](model_selection.md). Vendor documentation, not
peer-reviewed; cited for measured device latencies only.

Per-format `valid_args` and the TensorRT builder's precision line are read from
the installed Ultralytics package (`ultralytics.engine.exporter.export_formats`
and `ultralytics.utils.export.engine.onnx2engine`), so they track the version
actually on the board rather than a hardcoded copy.
