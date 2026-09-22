# Edge benchmark protocol, and why the 2026-08-24 sweep was withdrawn

**The archived sweep in `bench/result/` must not be quoted.** It contains two
independent defects, neither of which was visible in the output it produced: the
Orin NX was not in an operating state comparable with the Orin Nano, and the
FP32 / FP16 / INT8 axis never took effect on any of the three boards. Both
defects reached the paper. `bench.py` has been rebuilt around controls that make
each of them either impossible or loud.

> **The replacement sweep has since been run** -- Orin NX 2026-09-18, Orin Nano
> 2026-09-18, Raspberry Pi 5 2026-09-19, all from checkpoint
> `model_md5 7dc03b7f...`. Those three reports are the source of record.
> [§5.1](#51-how-the-2026-09-18-19-sweep-scored) checks them against the
> acceptance criteria this document set in advance, including the two it does
> not fully meet.

> **Harness rebuilt 2026-09-21.** `bench.py` now measures **end-to-end** latency
> (preprocess + inference + NMS) over repeated passes, with between-pass
> dispersion, tail percentiles, a real warmup, energy from the module rails, a
> thermal gate, a dataset fingerprint and (as of 2026-09-21 only) a cross-board
> stack lock. The protocol and the literature behind each control are in
> [`research.md`](research.md); §4 and §5 below are the operating instructions
> for the harness as it now is.
>
> **The three 2026-09-18/19 reports predate it.** Their latency column is
> inference-only, single-pass and carries no dispersion -- measured against the
> current harness on the same board, that column understates end-to-end cost by
> 27% (ONNX, 78.4 ms reported against 107.2 ms) to 46% (TorchScript, 18.6 against
> 27.1 ms). They also mix two NMS paths in one mAP column (§6). They remain the
> source of record for *accuracy* and for the precision axis; **no latency,
> throughput or energy figure from them is quotable** until the boards are re-run.

> **Stack-lock enforcement removed, 2026-09-22.** The 2026-09-21 harness refused
> to run a board whose package versions did not match the first board's. That
> assumes the boards in the comparison *can* share a stack; they cannot. A
> Jetson's torch/torchvision/tensorflow come from NVIDIA's JetPack, version-locked
> to that JetPack release, while a Pi installs current upstream PyPI wheels --
> Ultralytics' own Raspberry Pi guide pins no versions and just says
> `pip install ultralytics`. Forcing one board onto the other's versions would
> test a configuration neither vendor supports, not close a confound. `bench.py`
> still records the full stack in every report (`software`, and the `Stack:` line
> in each board's `.md`) so a version difference is visible and citable; it no
> longer blocks a run or writes `stack.lock.json`. `--stack-lock` and
> `--allow-stack-drift` are gone.

> **What this document is not.** It is not a results section. No latency figure
> *in this document* is quotable, including the ones in the evidence tables:
> they are printed to show why they cannot be trusted. Quotable numbers live in
> the three board reports under `result/`.

Source of record: `bench/result/orin-nano.md`, `orin-nx.md` and
`raspberry-pi-5.md`, produced 2026-08-24, all three from checkpoint md5
`c9048a710db9f2c1277726720fed1d12`. The control measurement in
[§2.4](#24-a-control-on-known-good-hardware) was taken on the training box
(RTX 2080 Ti, Ultralytics 8.4.60, TensorRT 10.16.1.11) on 2026-08-25.

---

## 1. Protocol

The **baseline-recipe** checkpoint is exported to every format Ultralytics can
build on the board, and each export is scored on the **held-out test split** (229
images, 467 instances) at batch size 1 and 640x640 input.

The checkpoint is the baseline recipe resolved from `train/train.yaml`, the same
arm `kfold_train.py` and LOSO train, because this stage is the last link in the
chain `loso.yaml` names: baseline benchmark -> k-fold validation -> LOSO -> edge
benchmark. Every stage has to validate one model or the tables cannot be read
together. Until 2026-09-16 this folder carried `run/tune/`'s trial 27 instead --
a tuned checkpoint from a search later shown indistinguishable from random
reordering (p = 0.20), and outside the chain. Every archived report predates the
swap and its mAP column is that other model's.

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
7. **Pair order is shuffled** and `pass_index` is recorded, so a residual
   position-in-sweep effect is measurable instead of being read as a
   quantization result. Closes §2.3.
8. **Each (format, precision) pair runs in its own subprocess.** This is what
   makes shuffling safe: TensorFlow, MNN and PaddlePaddle contend over protobuf
   and CPU thread pools when they share an interpreter, so a fixed in-process
   order was itself a confound. It also retires the old "no subprocess
   isolation" caveat, since a segfault is now one failed row rather than a lost
   sweep.
9. **`--repeat` defaults to 3** and the report gives median with min, max and
   spread. One pass from this harness cannot separate a result from noise, per
   the NCNN figures in §2.1. **Each pair is exported once and validated
   `--repeat` times on that one artifact.** The table is about inference and the
   builder is not part of it, so a three-repeat TensorRT INT8 pair no longer
   spends three builder runs to produce three latency numbers. The consequence to
   read the table with: `ms_min`, `ms_max` and `spread_x` describe inference
   variance on a fixed export and do not carry export-to-export variance. The
   JSON records which protocol produced a file in
   `settings.repeats_share_export`.
10. **`--warmup-seconds` runs the checkpoint before timing**, so a DVFS ramp does
    not land on whichever format happened to go first.
11. **`backend_device` records where a row actually ran.** `--device cuda:0` is
    what was requested; ONNX without a CUDA execution provider, and every
    TensorFlow, MNN, NCNN and OpenVINO build, run on the CPU regardless. The
    archived table labelled those rows `cuda:0`, inviting a reader to compare a
    CPU number against a TensorRT number as if both used the GPU.
12. **A CPU-only format is benchmarked on the CPU.** `benchmark()` asserts each
    format's own capability flag against the device it is handed, so
    `--device cuda:0` makes it refuse OpenVINO, LiteRT and ExecuTorch outright
    with `inference not supported on GPU`. The archived NX sweep lost OpenVINO
    and ExecuTorch exactly that way while the Pi, on `--device cpu`, measured
    both — so the two boards were compared over different sets of backends, and
    the reason was in the `.log` and nowhere else. Each pair now runs on the
    device its format can use, and `--device` is the preference rather than the
    instruction.
13. **INT8 is not calibrated on the split it is scored on.** The exporter takes
    calibration images from the same yaml `benchmark()` validates against, and
    §1 rewrote that yaml's `val:` to the test split, so the default quantized the
    model against the images its own mAP is measured on. `--calib-split`
    (default `train`) names the calibration set, and `--calib-split == --split`
    is refused.
14. **Deployability is measured rather than inferred.** `Inference time` excludes
    preprocessing and NMS, so `FPS_median` is an upper bound on what a deployed
    pipeline reaches. After each successful pass the export is driven end to end
    over real frames for `--power-seconds`, which gives `sustained_fps` beside
    board watts, millijoules per frame and resident memory. Power is read from
    the board's INA rails and is absent, not estimated, where there are none.
    `sustained_frames_real` on each row counts the real frames used, because
    "real frames" was not true before 2026-09-18: `sample_images()` resolved a
    split path without the `../` retry Ultralytics applies, so on a Roboflow
    layout it silently returned nothing and the loop ran on a blank `np.zeros`
    array with no detections in it. Every `sustained_fps`, `power_w_mean` and
    `mj_per_frame` measured before that fix excluded the postprocessing the
    column exists to capture, and read roughly a third high.
15. **The operating state is checked, not only recorded.**
    `--require-locked-clocks` refuses a board whose min and max frequencies
    differ: MAXN with unlocked clocks is what the archived NX ran, at 306 of 918
    GPU MHz, and `--require-power-mode` alone passes that board. Throttling
    during the sweep, a large thermal rise, unverifiable precisions and formats
    that produced nothing are collected into a `warnings` section in both
    outputs, and an invalidating condition sets a non-zero exit code.
16. **A pass cannot hang the sweep, and a dead format is not retried.** Each pass
    has `--timeout` seconds. About half the formats in the table cannot run on a
    Pi or a Jetson at all, so a pair that fails once is not attempted again
    unless `--retry-failed` says so, and formats that declare neither CPU nor GPU
    inference are never attempted. Every export is deleted before the next pass,
    so no hash can describe a file an earlier pass produced — which also fixes
    `<stem>.tflite`, a path that never existed, having been hashed in place of
    the real `<stem>_saved_model/<stem>_float32.tflite`.
17. **The packages a sweep needs are asserted before it starts.** `--no-preflight`
    turns it off. It checks what each requested pair actually depends on: that
    `nvidia-modelopt` is present when a quantized TensorRT engine is wanted, that
    a listed `CUDAExecutionProvider` can execute a node on this GPU rather than
    merely being listed, that the `--calib-split` resolves to images, and that the
    scored split does too. The 2026-09-18 Orin NX sweep is the case for it: two
    hours of measurement that lost TensorRT FP16, TensorRT INT8 and all three
    ONNX precisions to a missing package and a wheel with no SM 8.7 kernels, both
    knowable in the first second.
18. **A smoke pass runs before the sweep commits.** `--no-smoke` turns it off. It
    drives the one export-free pair through the real worker, the real subprocess
    plumbing and the rewritten data yaml, so a broken split path, an unloadable
    checkpoint or a wrong device string costs a minute instead of an hour.
19. **A sweep resumes where it stopped.** `--no-resume` turns it off. Finished
    pairs are appended to `result/<board>.partial.jsonl` as they complete, and a
    re-run continues from there; the file carries a signature covering weights,
    imgsz, split, device, precisions and repeat, and a run that does not match it
    is archived rather than merged, because two experiments in one table is a
    worse outcome than a lost partial. It is deleted once a sweep writes its
    report, so a completed run never resumes into the next one.

---

## 4. Output

Three files per board, named after the detected board rather than timestamped, so
one stem is one device.

```
result/<board>.json    source of record
result/<board>.md      the same content laid out to be read
result/<board>.log     every worker's Ultralytics output, verbatim
```

The JSON top level is `board`, `slug`, `date`, `model`, `model_md5`, `data`,
`dataset`, `settings`, `software`, `device_state` (`before` / `after`) and
`rows`.

`dataset` carries the SHA-256 of every image and label in the scored split with
their counts, so two boards can be *shown* to have measured the same data rather
than assumed to have. `software` carries this board's own package versions --
not compared against another board's, since a Jetson and a Pi cannot honestly
run the same ones (see the 2026-09-22 note above).

`rows` holds one entry per (format, precision) pair. Beyond the columns
`benchmark()` returns, each row carries:

| Key | What it is |
|---|---|
| `nms_path`, `output_shape` | which NMS produced the mAP beside it -- see §6 |
| `latency` | the whole timing record: every pass, plus the aggregates |
| `val_speed_ms` | the validator's own preprocess / inference / postprocess split |
| `precision_requested`, `precision_applied` | what was asked for, and what TensorRT actually built |
| `backend_device` | where the row really executed |
| `peak_rss_mb` | peak RSS of the worker and anything it forked |
| `cooldown` | entry temperature, and how long the pair waited for it |

`latency` holds `end_to_end_ms_mean`, `end_to_end_ms_sd_between_passes`,
`end_to_end_p50_ms` / `_p90_ms` / `_p95_ms`, the `preprocess` / `inference` /
`nms` component means, `fps_end_to_end`, `power_rail`, `power_w_mean`,
`mj_per_frame`, `fps_per_watt`, `temp_c_after_pass`, and a `passes` list holding
each pass individually -- so a later question about dispersion or pass order does
not require re-running the sweep.

The Markdown report lays the same content out as three tables: deployment
results, accuracy detail (carrying the `nms_path` warning), and the
Ultralytics-reported inference time kept only so the new reports can be lined up
against the archived ones.

---

## 5. Reproducing

Board setup is part of the measurement, not preparation for it. Every board in a
multi-device table has to run in the same mode.

```bash
sudo nvpmodel -m 0          # MAXN / MAXN SUPER; confirm with `nvpmodel -q`
sudo jetson_clocks          # lock clocks so DVFS does not ramp mid-sweep
# let the board sit until temperatures settle, then:
cd bench && python bench.py --repeats 3
```

`bench.py` **records** the power mode, governors and clocks it finds; it does not
enforce them. Read `device_state.before` in the report and re-run if the board was
not where you meant it to be. The Orin Nano's CPU fell from 1728 to 806 MHz
between the before and after readings of the 2026-09-18 sweep, which is visible in
that report and was not caught while it ran.

The Pi 5 has no `nvpmodel` equivalent. Give it active cooling and put it on the
`performance` governor, so it is not being compared against the Jetsons while on
`ondemand`. The 2026-09-19 Pi sweep rose from 56.2 to 72.7 C with no cooldown
between pairs; that is what `--cooldown-temp` now gates.

**Record the stack per board, don't force it to match.** Each board runs
whatever ultralytics / torch / numpy versions it naturally installs -- a Jetson's
from JetPack, a Pi's from upstream PyPI -- and every report's `software` field
and `Stack:` line say exactly what that was. Read it before comparing boards: it
is what would have surfaced the 8.4.126 (Nano) / 8.4.129 (NX) / 8.4.145 (Pi)
split, the difference that made the Pi export no end2end branch and so score
0.452 where the Jetsons scored 0.4298. A version difference is a fact about the
comparison to report, not something to paper over by forcing one board onto
another's versions.

```bash
python bench.py --formats engine onnx         # a chosen subset
python bench.py --precisions 32 16            # skip INT8
python bench.py --repeats 5                   # more passes; use this for CPU backends
python bench.py --repeats 0                   # accuracy only, skip the timing harness
python bench.py --warmup 100 --latency-frames 128
python bench.py --conf 0.25                   # deployment operating point for timing
python bench.py --cooldown-temp 0             # disable the thermal gate
python bench.py --skip-pair saved_model:8     # leave out a pair no board can run
python bench.py --out result/diag             # write somewhere other than result/
```

A full three-precision sweep is 30-odd pairs and takes 2 to 4 hours on a Jetson at
the defaults, dominated by TensorRT engine builds and the cooldown waits.
`--formats` cuts it to the backends the paper actually reports. An interrupted
sweep can simply be re-run: it resumes from `result/<board>.partial.jsonl` and
re-measures only the pairs that had not finished. The partial is archived rather
than reused when the model, dataset, device or pair list differ.

`bench/` is self-contained and is what gets copied to the device: `bench.py`,
`best.pt`, and `result/`. It imports nothing from the rest of the repo, so the
board needs only that folder plus the dataset. `--data` defaults to
`../data/data.yaml`, which resolves inside the checkout; point it elsewhere on a
device where only `bench/` was copied.

The measurement protocol these commands implement, its threats-to-validity table
and the literature behind each control are in [`research.md`](research.md).

**What a re-run has to demonstrate** before its numbers are quotable:

1. `dataset.sha256` is identical across the three reports, and each report's
   `software` field is checked against the others so a version difference is
   named rather than assumed away.
2. Both Jetsons report a locked power mode held across the sweep and the same
   TensorRT version in `software`. If the modes differ, say which question is
   being asked before quoting a cross-board delta.
3. TensorRT FP16 shows `precision_applied: FP16` and a smaller engine than its
   FP32 row.
4. `e2e_sd` is small enough that the differences being reported exceed it. Any
   ordering claim closer together than the spread is not supported by the run.
5. Every mAP comparison is made within one `nms_path`. Two rows on different
   paths differ by roughly 0.022 for that reason alone -- see §6.
6. Pairs that produced no row carry a reason, and each is a platform limitation
   rather than a measurement failure.

### 5.1 How the 2026-09-18/19 sweep scored

A historical record, kept as written. It scores that sweep against the four
criteria **as they stood in 2026-09**, some of which named fields (`spread_x`,
`suppressed`, `artifact_sha`) that the harness of the day did not in fact emit;
the criteria in §5 above supersede them. Read this as the account of a sweep, not
as a check anyone can re-run.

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
   or cross-format ordering is asserted -- see the NCNN instability in
   `result/README.md`, which is precisely the failure mode repeats detect.

Two rows also want a sentence in any write-up rather than silence: OpenVINO INT8
on the Nano at 347.63 ms, a five-fold regression against its own FP32 at 71.75
ms, and the `saved_model:8` OOM kill.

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
- **`--repeats` bounds noise, it does not remove drift.** A sweep whose thermal
  reading moved materially between `before` and `after` should be rerun with
  better cooling, not averaged. `--cooldown-temp` gates each pass on the board
  returning to idle, and `temp_c_after_pass` records where each one ended, but a
  board that cannot reach its gate within `--cooldown-max` runs hot and says so
  rather than refusing. Repeats measure inference noise only: the export happens
  once per pair, so they say nothing about export reproducibility.
- **The mAP column stays a `benchmark()` validation**, not a full test
  evaluation, for the reason in §1. It is fit for comparing formats and unfit
  for the paper's accuracy claims.
- **The mAP column is scored through whichever head the export baked in, and
  that is not the same head for every format.** This checkpoint is an end2end
  model (`model.end2end is True`), so a format that can compile the NMS into its
  graph does, and a format that cannot falls back to the raw one2many head, which
  Ultralytics then post-processes itself at conf=0.001. The two paths do not
  score the same:

  | Path | Output shape | Recall | mAP50-95 | Postprocess |
  |---|---|---|---|---|
  | In-graph end2end NMS | `(1, 300, 6)` | 0.717-0.721 | 0.4298 | ~0.4 ms |
  | Raw head + Ultralytics NMS | `(1, 7, 8400)` | 0.748-0.754 | 0.4520 | ~1.4 ms |

  The in-graph NMS truncates low-confidence detections the mAP protocol wants
  kept, costing ~0.035 recall and ~0.022 mAP50-95 -- which is the ~0.023 gap
  against the k-fold headline, now attributable to a mechanism rather than to the
  head alone. **It varies by format and by board.** On both Jetsons, NCNN and
  ExecuTorch log `does not support end2end models, disabling end2end branch` and
  land on the raw head while every other format takes the in-graph path; on the
  Pi 5, *no* format took the in-graph path, which is why every Pi row reads ~0.452
  and the Jetsons read ~0.4298 for one checkpoint on one split. Each row now
  records `nms_path` and `output_shape`, and **a mAP is comparable only to another
  mAP on the same path.** In-graph NMS is also a genuine deployment trade-off --
  3.5x faster postprocessing for 0.035 recall -- and worth reporting as one.
- **`fps_end_to_end` is single-stream and batch=1.** It is `predict()` in a loop
  on one process, which is the shape of the deployed pipeline here. It is not a
  claim about batched or multi-stream throughput, and it includes Python-side
  preprocessing that a C++ deployment would not pay. It is measured on frames
  already decoded in memory, so it excludes image decode and camera capture.
- **`power_w_mean` is board power, not model power.** It is the `VDD_IN` module
  rail sampled during the timed passes, so it includes the idle draw of everything
  else on the board. Compare rows within a board. A Pi exposes no rail at all, and
  `latency.power_note` records that as the reason those columns are empty rather
  than leaving them silently blank -- which also means **there is no cross-board
  energy comparison** until the Pi is instrumented with an external meter.
- **`backend_device` is inferred for TensorFlow.** SavedModel and GraphDef are
  recorded as CPU rows because the Jetson TF wheels benchmarked here have no GPU
  delegate; TF chooses its own placement regardless of what `device=` said.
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
