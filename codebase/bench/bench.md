# Edge benchmark procedure

How to run the edge benchmark on a deployment board, what `bench.py` does
during a sweep, and what to check in a report before quoting it.

This document contains no results. Board reports are under `result/`, and
[`result/README.md`](result/README.md) says which of them can be quoted and why.
The measurement protocol and the literature behind each control are in
[`research.md`](research.md).

---

## 1. What is measured

The **baseline-recipe** checkpoint (`best.pt`) is exported to every format
Ultralytics can build on the board, at every precision the format accepts
(FP32, FP16, INT8). Each (format, precision) pair then goes through two
measurements:

- **Accuracy.** Ultralytics `benchmark()` scores the export on the
  **held-out test split** at batch 1, 640x640, conf=0.001.
- **Deployment latency and energy.** `bench.py` times the same exported model
  **end to end** (preprocess + inference + NMS) at batch 1, at the deployment
  confidence threshold, over repeated independent passes. On boards that have
  module power rails, it also samples board power.

The checkpoint is the baseline recipe resolved from `train/train.yaml`, the same
arm that `kfold_train.py` and LOSO train. This stage is the last link in the
chain `loso.yaml` names (baseline benchmark -> k-fold validation -> LOSO -> edge
benchmark), and every stage has to validate one model or the tables cannot be
read together. Use a different checkpoint here and the edge table leaves that
chain.

---

## 2. Prepare the board

Board setup is part of the measurement. Every board in a multi-device table has
to be prepared the same way.

### 2.1 Copy the folder

`bench/` is self-contained and is what gets copied to the device: `bench.py`,
`best.pt` and `result/`. It imports nothing from the rest of the repo. The board
also needs the dataset. `--data` defaults to `../data/data.yaml`, which resolves
inside a full checkout; on a device where only `bench/` was copied, point
`--data` at the dataset yaml.

### 2.2 Install the stack first

Install every runtime you intend to benchmark **before** the sweep. `bench.py`
runs each worker with `YOLO_AUTOINSTALL=false`, so a missing package fails that
row with the name of what to install, and the sweep does not install anything
while it runs. Install what the board's vendor supports, and do not try to make
the boards match:

- **Jetson:** torch / torchvision / TensorRT from the JetPack release on the
  board. A quantized TensorRT engine also needs `nvidia-modelopt`. Check that any
  `onnxruntime-gpu` wheel has kernels for the board's GPU; otherwise leave it
  out, so ONNX runs on the CPU and is recorded as a CPU row.
- **Raspberry Pi 5:** current upstream PyPI wheels (`pip install ultralytics`
  plus the runtimes you want).

Every report records the versions it ran with, so a difference between boards
is visible there.

### 2.3 Operating state

**Jetson (Orin Nano, Orin NX)**

```bash
sudo nvpmodel -m 0          # MAXN / MAXN SUPER; confirm with `nvpmodel -q`
sudo jetson_clocks          # pin the rails (bench.py will also do this for you)
```

`bench.py` checks the pin itself: it reads `min_freq == max_freq` on the devfreq
nodes, not the governor name, which stays `nvhost_podgov` either way. If the
rails are loose it runs `jetson_clocks` under sudo (you are asked for your
password once). If they are still loose after that, it refuses to start.

Set the same power mode on every Jetson you intend to compare, or decide in
advance which question the comparison answers. Each board at its own maximum
answers a deployment question. The same mode on every board answers a silicon
question.

**Raspberry Pi 5**

Fit active cooling. There is no `jetson_clocks` on a Pi, so `bench.py` pins
the CPU itself: it sets the `performance` governor on every cpufreq policy and
raises `scaling_min_freq` to `scaling_max_freq`, under sudo (you are asked for
your password once). As on a Jetson, it checks the pin by reading the
frequencies back and refuses to start if they still float. The setting lasts
until reboot.

Firmware thermal and under-voltage throttling happen below cpufreq, so pinning
cannot prevent them. `bench.py` records `vcgencmd get_throttled` as `throttled`
in the board state before and after the sweep. Anything other than `0x0` means
the Pi was capped at some point since boot.

**Every board: make it quiet**

Stop the desktop session and anything that watches the board, then run over SSH
or a console:

```bash
sudo systemctl isolate multi-user.target   # stops the GUI
pkill -f jtop ; pkill -f vncserver
```

`bench.py` measures idle load before it starts and refuses if more than
`--max-idle-load` percent (default 10) of all cores are already busy. CPU
backends run one thread per core and sync at every layer, so a single worker
that the OS deschedules stalls the whole iteration. That stall shows up in p90
and in the spread between passes, and nothing in the report marks it as a
failure.

Let the board sit until its temperatures settle before you start. The idle
temperature read at startup becomes the cooldown target (§3).

---

## 3. Run the sweep

```bash
cd bench && python bench.py
```

The defaults are all formats, FP32 + FP16 + INT8, scored on the test split,
INT8 calibrated on train, 3 timed passes of 64 frames after 50 warmup frames,
timing at conf 0.25, and power sampling where rails exist.

### 3.1 What happens at startup

In order:

1. **Clocks** are checked and pinned on a Jetson or a Pi (§2.3). This happens
   first because pinning raises the idle temperature and changes the clocks
   that the "before" board state should describe.
2. **Idle load** is measured, and the sweep refuses to start above the limit.
3. **The software stack and board state** are recorded: power mode, GPU and
   CPU0 clocks and governors, the clock-pin summary, every thermal zone,
   `get_throttled` on a Pi, and the versions of Python, CUDA and the packages
   that can move a latency number. Board state is read again after the sweep.
4. **The cooldown threshold** is resolved. With `--cooldown-temp auto` it is
   the idle temperature plus `--cooldown-margin` (default 3 C).
5. **The scored split is hashed.** The SHA-256 of every image and label goes in
   the report, so two boards can be shown to have scored the same data.
6. **Power rails** are discovered (INA3221 via hwmon on a Jetson; none on a Pi).
7. **The pair list is built.** A precision is offered only if the format
   declares it to the exporter, because Ultralytics silently drops a flag it
   does not accept, which would produce an FP32 model labelled INT8. Formats that
   declare neither CPU nor GPU inference are dropped, and so are pairs named in
   `--skip-pair`.
8. **Resume.** If `result/<board>.partial.jsonl` exists and its signature
   matches this run, finished pairs are kept and only the rest are run (§3.3).

The data yaml is rewritten to `result/<board>.data-test.yaml` with its `val:`
key pointing at the test images. `benchmark()` has no `split=` argument (its
`**kwargs` go to `export()`, not `val()`), so rewriting the yaml is the only way
to make it score test instead of val.

### 3.2 What happens for each pair

1. **Cooldown.** Wait until the hottest thermal zone is at or below the
   threshold, for at most `--cooldown-max` seconds. If the board cannot reach
   the threshold in that time, the pair runs anyway and the entry temperature is
   recorded.
2. **Subprocess.** The pair runs in its own Python process with a
   `--timeout` (default 3600 s). A crash, an OOM kill or a hung TensorRT build
   costs that one row, not the sweep, and TensorFlow / MNN / Paddle do not share
   protobuf or thread pools across pairs.
3. **Device.** A GPU-capable format gets `--device`. A CPU-only format
   (OpenVINO, LiteRT, ExecuTorch and similar) gets `cpu`, because `benchmark()`
   refuses a CPU-only format outright when handed `cuda:0`. The row records
   `backend_device`, where it really ran: ONNX is a GPU row only when
   onnxruntime has a working CUDA provider, and NCNN, MNN and TensorFlow are
   recorded as CPU.
4. **Export and accuracy.** `benchmark()` exports the checkpoint and validates
   it on the test split. For INT8 the calibration images come from
   `--calib-split` (default train). Running with `--calib-split` equal to
   `--split` is refused, because the model would be quantized on the images it
   is scored on.
5. **Observed precision.** For TensorRT, the builder's own `building FP16
   engine` line is read from the log into `precision_applied`. No other format
   states the precision it built, so for those `precision_applied` is empty.
6. **NMS path.** The end2end head is requested with `nms=False` on every
   version (§5.2). The exporter's output shape and messages then decide
   `nms_path`, and the PyTorch row is labelled from its checkpoint's head.
7. **Latency.** The model that was just scored is warmed up for `--warmup`
   frames and then timed for `--repeats` independent passes over
   `--latency-frames` frames. The frames are drawn evenly from the scored split
   and decoded into memory beforehand. Every pass, the first included, waits
   for its own cooldown and then re-warms for 5 frames before timing starts.
   Without that, validation and the warmup heat the board just before pass 1.
   Each pass records its entry temperature and cooldown wait, end-to-end
   wall-clock time per frame, the preprocess / inference / NMS split, board
   power, and `foreign_cpu_pct` (CPU used by other processes during the pass).
8. **Checkpoint.** The row is appended to `result/<board>.partial.jsonl`.

### 3.3 Interruptions

An interrupted sweep can simply be re-run. It resumes from the partial file and
measures only the pairs that had not finished. The partial carries a signature
covering the model md5, dataset hash, imgsz, split, calibration split, device,
format and precision lists, repeats, warmup, frames and conf. A partial that
does not match is archived rather than merged, because two experiments in one
table are worse than a lost partial. The partial is deleted once the report is
written. `--no-resume` starts over.

A worker killed by a signal is recorded as such, and the error message suggests
the matching `--skip-pair`. This is almost always the OOM killer: the TFLite
INT8 conversion (`saved_model:8`) peaks near 12 GB, which an 8 GB Orin Nano or
a Pi 5 cannot reach. Exclude such a pair on **every** board so that all boards
report the same set of pairs.

### 3.4 Options

| Option | Default | Use |
|---|---|---|
| `--formats FMT ...` | all | a subset, e.g. `engine onnx` (`-` is PyTorch) |
| `--skip FMT ...` | none | leave out whole formats |
| `--skip-pair FMT:BITS ...` | none | leave out one pair on every board, e.g. `saved_model:8` |
| `--precisions 32 16 8` | all three | e.g. `32 16` to skip INT8 |
| `--repeats N` | 3 | timed passes per pair; use 5 for CPU backends; `0` = accuracy only |
| `--warmup N` | 50 | frames discarded before timing |
| `--latency-frames N` | 64 | frames per timed pass; more costs RAM on small boards |
| `--conf X` | 0.25 | threshold the timed passes run at (accuracy is always 0.001) |
| `--cooldown-temp C` | `auto` | thermal gate before each pair and pass; `0` disables |
| `--cooldown-margin C` | 3 | degrees above idle for `auto` |
| `--cooldown-max S` | 180 | longest wait before running anyway |
| `--timeout S` | 3600 | seconds before a pair is killed |
| `--split` | `test` | split the mAP is scored on |
| `--calib-split` | `train` | INT8 calibration images; must differ from `--split` |
| `--device` | `cuda:0` on Jetson, else `cpu` | preferred device; CPU-only formats still run on CPU |
| `--no-pin-clocks` | off | do not pin or check clocks (Jetson or Pi); the report says so |
| `--no-load-check` | off | do not refuse a busy board; the report says so |
| `--max-idle-load PCT` | 10 | idle-load limit |
| `--no-power` | off | skip power-rail sampling |
| `--no-resume` | off | discard any partial and start over |
| `--model`, `--data`, `--imgsz`, `--out` | `best.pt`, `../data/data.yaml`, 640, `result/` | inputs and output location |

A full three-precision sweep is 30-odd pairs and takes 2 to 4 hours on a Jetson
at the defaults, most of it TensorRT engine builds and cooldown waits. Use
`--formats` to cut it to the backends the paper reports.

---

## 4. Output

Three files per board, named after the detected board rather than a timestamp,
so a re-run replaces that board's report:

```
result/<board>.json    source of record
result/<board>.md      the same content laid out to be read
result/<board>.log     every worker's Ultralytics output, verbatim
```

The JSON top level holds `board`, `slug`, `date`, `model`, `model_md5`, `data`,
`dataset` (split SHA-256 and counts), `settings` (every option the run used),
`software`, `clocks` (pin state and policy), `idle_load`, `device_state`
(`before` / `after`) and `rows`.

Each row in `rows` holds the columns `benchmark()` returns plus:

| Key | What it is |
|---|---|
| `precision_requested`, `precision_applied` | what was asked for, and what TensorRT reported building |
| `calibration_split` | INT8 calibration source |
| `backend_device` | where the row actually executed |
| `nms_path`, `output_shape` | which NMS produced the mAP beside it (§5.2) |
| `precision(B)`, `recall(B)`, `metrics/mAP50(B)` | read from the validator's summary line |
| `val_speed_ms` | the validator's own preprocess / inference / postprocess split |
| `latency` | the full timing record (below) |
| `peak_rss_mb` | peak resident memory of the worker and its children |
| `cooldown` | entry temperature, and how long the pair waited for it |
| `error`, `latency_error` | why a pair produced no row, or no timing |

`latency` holds `end_to_end_ms_mean`, `end_to_end_ms_sd_between_passes`,
`end_to_end_p50_ms` / `_p90_ms` / `_p95_ms`, the `preprocess` / `inference` /
`nms` component means, `fps_end_to_end`, `power_rail`, `power_w_mean`,
`mj_per_frame`, `fps_per_watt`, `power_note`, `temp_c_after_pass`,
`foreign_cpu_pct_max`, and a `passes` list with each pass recorded individually,
so a later question about dispersion or pass order can be answered without
re-running the sweep.

The Markdown report has a header (model, dataset hash, protocol, clocks, idle
load, cooldown, excluded pairs, stack), a before/after board-state table, the
deployment results table, an accuracy-detail table, the Ultralytics-reported
inference time (kept only for lining up against older reports), and the pairs
that produced no row.

---

## 5. Reading a report

### 5.1 Checks before quoting

A report's numbers can be quoted only when all of these hold:

1. **Same model and data.** `model_md5` and `dataset.sha256` are identical
   across every report in the comparison.
2. **Stack named.** Each board's `software` has been read against the others,
   and any version difference that could move the result (Ultralytics, TensorRT,
   torch) is stated beside the comparison.
3. **Operating state held.** The `clocks` policy shows the rails pinned (or the
   decision not to pin is stated), `device_state.after` matches `before` on
   power mode and clocks, and on a Pi `throttled` is `0x0` after the sweep. Clocks that moved
   during the sweep invalidate the rows that depend on them.
4. **Quiet board.** `idle_load` was enforced, and `foreign_cpu_pct` is near zero
   on the CPU rows being compared.
5. **Precision real.** TensorRT FP16 / INT8 rows show the matching
   `precision_applied` and a smaller engine than the FP32 row. For other formats,
   a precision row whose size and mAP are identical to FP32 is the same model
   under a different label and must not be reported as a precision result.
6. **Differences exceed the spread.** Two latencies closer together than their
   `e2e_sd` are not distinguishable by the run, so do not claim an ordering
   between them.
7. **mAP compared within one `nms_path`** (§5.2).
8. **Missing pairs explained.** Every pair with no row has a reason, and each
   one is a platform limitation or an exclusion applied to all boards, not a
   measurement failure.

### 5.2 Reading the mAP column

- **It is a `benchmark()` validation, not a full test evaluation.** It runs at
  batch 1 and conf=0.001 through whichever head the export baked in, and it
  sits slightly below the published test figure for every format including
  PyTorch. Compare formats against each other and against the PyTorch row of the
  same report, never against the paper's accuracy table.
- **Two NMS paths exist, and they do not score the same.** The checkpoint is an
  end2end model. A format that can compile NMS into its graph does so and emits
  `(1, 300, 6)`. A format that cannot (NCNN and ExecuTorch log `does not support
  end2end models`) falls back to the raw head, `(1, 7, 8400)`, which Ultralytics
  post-processes itself. The in-graph NMS truncates low-confidence detections
  that the mAP protocol keeps, so it scores lower recall and lower mAP50-95, and
  its postprocessing is several times faster. **Compare a mAP only with another
  mAP on the same `nms_path`**, and report the path difference as the deployment
  trade-off it is.
- **The head is requested explicitly, because the Ultralytics default moved.**
  Up to about 8.4.126, `nms: False` was the default and kept the end2end branch.
  By 8.4.145 the default is `nms: None` ("external NMS"), which exports the raw
  head from every format. `bench.py` passes `nms=False` (`HEAD_KWARGS`, recorded
  as `settings.head`) to the export, to `benchmark()`'s validation and to the
  timed passes. That way every board and version scores and times the end2end
  head wherever the format can carry it. A report without `settings.head`
  predates this and may have scored the raw head throughout.
- **The PyTorch row is not identical across versions.** It runs the native
  one-to-one head, and 8.4.145 applies `max_det` / `agnostic_nms` to that head
  while 8.4.126 does not. The same checkpoint scores 0.4289 on 8.4.126 and
  0.4298 on 8.4.145. The exported formats agree exactly across the two
  versions.

### 5.3 Reading the latency and energy columns

- **`e2e_ms` is the number to quote.** The Ultralytics `Inference time` column
  leaves out preprocessing and NMS, is a single pass, and has no dispersion.
- **`e2e_sd` is the spread between pass means**, the figure that decides
  whether two rows differ. `p90` / `p95` are the worst pass's percentiles
  (MLPerf single-stream convention).
- **Repeats share one export.** Each pair is exported once and timed `--repeats`
  times, so the spread covers inference variance and says nothing about
  export-to-export variance.
- **`fps_e2e` is single-stream at batch 1**, from `predict()` in a loop on
  frames already decoded in memory. It includes Python-side preprocessing and
  excludes image decode and camera capture. It is not a batched or multi-stream
  figure.
- **`power_w` is board power, not model power.** It comes from the `VDD_IN`
  module rail and includes everything else on the board. Compare it within a
  board. A Pi has no rail, so `power_note` records why the column is empty, and
  there is no cross-board energy comparison until the Pi is measured with an
  external meter.
- **`backend_device` is inferred for TensorFlow.** SavedModel and GraphDef are
  recorded as CPU because the Jetson TF wheels have no GPU delegate. TF chooses
  its own placement whatever `device=` says.
- **`--repeats` bounds noise and does not remove drift.** If a sweep's thermal
  readings moved materially between `before` and `after`, or if many pairs ran
  after the cooldown gave up, re-run it with better cooling rather than
  averaging.

---

## 6. References

Ultralytics benchmark mode: <https://docs.ultralytics.com/modes/benchmark>.

Per-format precision support and the TensorRT builder's precision line are read
from the installed Ultralytics package (`ultralytics.engine.exporter` and its
`export_formats()`), so they follow the version actually on the board.

Protocol, threats to validity and literature: [`research.md`](research.md).
History of past sweeps and why the 2026-08-24 sweep was withdrawn:
[`result/README.md`](result/README.md).
