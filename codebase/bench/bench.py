#!/usr/bin/env python3
"""Benchmark export formats on the deployment device, for the paper's edge table.

Run this ON the target board, Raspberry Pi 5 or Jetson Orin Nano/NX, not on the
training machine. It validates every export format Ultralytics can build there
and writes one JSON record plus one Markdown report per run.

    python bench.py                                  # FP32 + FP16 + INT8
    python bench.py --precisions 32 8                # skip FP16
    python bench.py --formats engine onnx ncnn       # a chosen subset
    python bench.py --repeat 5 --warmup-seconds 60
    python bench.py --require-power-mode MAXN --require-locked-clocks

THIS FOLDER IS WHAT YOU COPY TO THE BOARD
-----------------------------------------
    bench.py                    this script
    best.pt                     the BASELINE-RECIPE checkpoint, from run/recipe/
    result/                     JSON + Markdown + build log, PER BOARD

WHICH CHECKPOINT, AND WHY IT IS NOT THE TUNED ONE
-------------------------------------------------
`loso.yaml` states the chain this stage closes:

    baseline benchmark  ->  k-fold validation  ->  LOSO  ->  edge benchmark

and the rule that makes it a chain: "the pipeline only chains if every stage
validates one model. A LOSO stage on a tuned recipe would report a different
model from the one the k-fold stage put an error bar on, and the two tables
could not be read together." The same applies here, at the end of it.

So this is the baseline recipe resolved from `train/train.yaml`, exactly as
`kfold_train.py` and LOSO resolve it -- NOT `run/tune/`'s trial 27, which is
what this folder carried until 2026-09-16 and what produced every archived
report. Trial 27 came from the genetic tuner, whose search was later shown
indistinguishable from a random reordering of its own trials (p = 0.20), and the
tuning round's own terminal verdict was that no accuracy gain was demonstrated
and that hyperparameter search is out of scope. An edge table whose mAP column
came from it could not be read beside the k-fold headline.

The hyperparameters themselves are deliberately NOT copied here. What lr0 or
mosaic the recipe settled on cannot change an export's size or its latency, so
it would be a file nobody reads; `model_md5` in each report ties the numbers to
the exact weights instead.

It has no imports from the rest of the repo, deliberately: a Pi or an Orin gets
this directory and the dataset, and nothing else. `--data` defaults to
`../data/data.yaml`, which resolves inside the checkout; on a board where you
copied only this folder, point it at wherever the images landed.

RESULTS ARE NAMED BY BOARD, NOT BY TIMESTAMP
--------------------------------------------
`result/raspberry-pi-5.json`, `result/orin-nano.json`, one stem per device, so a
re-run on the same board replaces that board's report rather than accumulating
directories nobody prunes. A previous file is moved to `result/archive/` first;
an edge sweep is slow enough that silently overwriting one would hurt.

Each run writes three files. The JSON is the source of record and carries
everything, including the per-pass rows the table has no room for, so a later
question about dispersion or pass order does not need the sweep re-run. The
Markdown is the same content laid out to be read. The log is every worker's
Ultralytics output, which is where the TensorRT builder states the precision it
actually built.

WHAT THIS SCRIPT ADDS TO `benchmark()`
--------------------------------------
Ultralytics' own benchmark() loops export formats, wraps each in try/except and
returns Format / Status / Size / mAP50-95 / Inference time / FPS. Everything
below exists because the 2026-08-24 sweep produced two results that were wrong
in ways benchmark() cannot detect, and neither was visible in its output.

1. THE BOARD'S OPERATING STATE IS RECORDED (`device_state`). That sweep put the
   Orin Nano at 9.58 ms on TensorRT and the Orin NX at 19.86 ms, which is
   backwards. Splitting the archived rows by the processor each backend really
   uses separates perfectly: every GPU backend (TensorRT, TorchScript) favoured
   the Nano, every CPU backend (ONNX, MNN, TensorFlow) favoured the NX, exactly
   as the two CPUs' specifications predict. A healthy CPU beside a slow GPU is a
   GPU clock symptom, that is, nvpmodel power mode or jetson_clocks, and nothing
   in the old output recorded either. Latency attributed to the wrong power mode
   is worse than no latency figure.

2. A PRECISION IS ONLY REPORTED IF THE EXPORTER ACCEPTED IT. Ultralytics
   declares per-format `valid_args`; NCNN lists only `half`, so `int8=True` was
   silently dropped, and ExecuTorch and TensorFlow GraphDef list neither. The old
   script labelled the row by the flag it REQUESTED. The archived proof is that
   those rows carry identical mAP and identical export size across all three
   passes: the same file, measured three times, under three different labels.
   Formats are now filtered against `valid_args` before the pass runs, and the
   exported artifact is hashed so a flag that was accepted but changed nothing is
   caught as well.

3. RUN ORDER IS NOT PRECISION. The old loop was FP32, then FP16, then INT8, once,
   in one process. On the Pi the third pass came out 30 to 55 percent faster than
   the first for every exported format while the artifact was provably identical,
   so the whole INT8 column measured position in the sweep. Pair order is now
   shuffled and `pass_index` is recorded, so any residual drift is measurable
   instead of being read as a quantization result.

4. EACH (FORMAT, PRECISION) PAIR RUNS IN ITS OWN SUBPROCESS. This is what makes
   shuffling safe: TensorFlow, MNN and PaddlePaddle fight over protobuf and over
   CPU thread pools when they share an interpreter, so in-process ordering was
   itself a confound. It also retires the old "no subprocess isolation" caveat,
   since a segfault is now one failed row rather than a lost sweep.

5. REPEATS AND DISPERSION (`--repeat`, default 3). One measurement from this
   harness cannot distinguish a real 2x from noise: NCNN on the NX returned
   214.79, 67.03 and 252.78 ms for a byte-identical model, a 3.8x spread wider
   than the Nano-versus-NX gap it was being used to argue about. The Markdown
   report shows the median with min and max; the JSON keeps every pass.

   The repeats measure INFERENCE, not export. Each pair is exported once and then
   validated `--repeat` times on that one artifact, because what the report is
   for is a real-time claim and the builder is not part of it. `benchmark()`
   rebuilds unconditionally, so a three-repeat TensorRT INT8 pair used to spend
   three builder runs to produce three latency numbers. `spread_x` therefore now
   describes inference variance on a fixed artifact, which is the narrower and
   more useful number; `settings.repeats_share_export` records this in the JSON
   so a reader can tell the two protocols apart.

5a. THE SWEEP RESUMES (on by default, `--no-resume` to disable). Rows are
   checkpointed to `<board>.partial.jsonl` after every pair, so an interrupted
   run continues where it stopped instead of starting over. The checkpoint
   carries a signature -- weights, imgsz, split, device, precisions, repeat -- and
   a run that does not match it is archived rather than merged, because two
   experiments in one table is worse than a lost partial. The file is deleted
   once a sweep writes its report.

5b. THE PIECES ARE CHECKED BEFORE THE HOURS ARE SPENT. A preflight
   (`--no-preflight`) asserts the packages each requested pair actually needs,
   and a smoke pass (`--no-smoke`) runs the one export-free pair end to end
   through the real worker. The 2026-09-18 Orin NX sweep is why: it ran for two
   hours and lost TensorRT FP16, TensorRT INT8 and all three ONNX precisions to
   a missing `nvidia-modelopt` and an `onnxruntime-gpu` wheel with no kernels for
   the board's GPU. Both were knowable in the first second.

6. THE SOFTWARE STACK IS RECORDED. The three archived runs used Ultralytics
   8.4.125, 8.4.126 and 8.4.127 and nobody knew, because the header printed only
   that one version. TensorRT, torch, CUDA, cuDNN and the active onnxruntime
   execution providers are recorded too; two boards on different TensorRT builds
   are not comparable.

7. `--require-power-mode` REFUSES TO START on a mis-configured board. This is the
   one check that would have caught the NX result while the board was still on
   the bench.

8. The results are tagged with the board, written as JSON and Markdown, and all
   paths resolve relative to this file so it runs from any cwd.

9. A CPU-ONLY FORMAT IS BENCHMARKED ON THE CPU. benchmark() asserts each format's
   own capability flag against the device it is given, so `--device cuda:0` makes
   it refuse OpenVINO, LiteRT and ExecuTorch outright with `inference not
   supported on GPU`. The archived Orin NX sweep lost OpenVINO and ExecuTorch
   that way while the Pi, on `--device cpu`, measured both, so the boards were
   being compared over different sets of backends and the reason appeared only in
   the log. Each pair now gets the device its format can actually use.

10. INT8 IS NOT CALIBRATED ON THE SPLIT IT IS SCORED ON. The exporter draws
    calibration images from the same yaml benchmark() validates with, and that
    yaml has had `val:` rewritten to the test split, so the default would quantize
    the model against the exact images its mAP is then measured on. `--calib-split`
    (default `train`) names the calibration set explicitly, and equal --split and
    --calib-split is refused.

11. DEPLOYABILITY IS MEASURED, NOT INFERRED. benchmark()'s latency excludes
    preprocessing and NMS, so `FPS_median` is an upper bound on what a deployed
    pipeline reaches. After each successful pass the export is driven end to end
    over real frames for `--power-seconds`, giving `sustained_fps` beside board
    watts, millijoules per frame and resident memory. Power comes from the board's
    own INA rails and is simply absent where there are none, as on a Pi.

12. THE OPERATING STATE IS CHECKED, NOT ONLY RECORDED. `--require-locked-clocks`
    refuses a board whose min and max frequencies differ; MAXN with unlocked
    clocks is what the archived NX actually ran, at 306 of 918 GPU MHz. Throttling
    during the sweep, a large thermal rise, unverifiable precisions and formats
    that produced nothing are collected into a `warnings` section in both outputs,
    and a condition that invalidates the comparison sets a non-zero exit code.

13. A PASS CANNOT HANG THE SWEEP, AND A DEAD FORMAT IS NOT RETRIED. Each pass has
    `--timeout` seconds; roughly half the formats in the table cannot run on a Pi
    or a Jetson at all, so a pair that fails once is not attempted again unless
    `--retry-failed` says so. Every export is deleted before the next pass, so no
    hash can describe a file an earlier pass produced.

READING THE NUMBERS
-------------------
"Inference time (ms/im)" is model inference only: preprocessing and
postprocessing are excluded. That matters when comparing YOLO26 against the
others, since its NMS-free head means its postprocessing is about 0.1 ms where
the YOLO families spend 1.2 to 1.6 ms, and that difference does not appear in
this column. `sustained_fps` is the end-to-end figure measured on the same
export, preprocessing and NMS included; it is the one a real-time claim rests on,
and `FPS_median` is always the more flattering of the two.

The `backend_device` column, not `device`, says where a row actually ran.
`--device cuda:0` is the device REQUESTED; ONNX without a CUDA execution
provider, and every TensorFlow, MNN, NCNN and OpenVINO build, run on the CPU
regardless. The archived table labelled those rows `cuda:0`, which invited the
reader to compare a CPU number against a TensorRT number as if both used the GPU.

WHAT THE mAP COLUMN IS
----------------------
NOT a full test evaluation, and NOT the head the paper quotes.

benchmark() validates at batch=1 conf=0.001 through whichever head the export
baked in, and for YOLO26 that is the NMS-FREE one2one head. Measured on this
checkpoint 2026-09-16: the PyTorch row here reads 0.4289, which is its one2one
test score (0.42894) to four decimals, while the same weights score 0.45227
through the one2many/NMS head -- and one2many is what `train.py` reports and what
the k-fold headline quotes. The ~0.023 between them is a head, not a harness
offset and not a quantization loss.

So compare formats against each other and against the PyTorch row in the same
report, which is the same weights through the same head. Do not read any of them
against `result/kfold_results.md` without saying which head each is.

The paper's headline is the k-fold mean over this recipe, not this checkpoint's
own test score: one checkpoint trained on one split cannot carry an error bar.
For the record, this checkpoint scores test mAP50-95 0.4523 (one2many) against
the k-fold mean of 0.4487, 95% CI [0.4193, 0.4782].

Method reference: https://docs.ultralytics.com/modes/benchmark
"""

import argparse
import hashlib
import json
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

# Ultralytics' AutoBackend calls check_requirements(("onnx", "onnxruntime-gpu" if cuda
# else "onnxruntime")) when it loads an ONNX model, and check_requirements pip-installs
# whatever is missing unless YOLO_AUTOINSTALL is false. A sweep that installs packages
# into its own venv mid-run is not reproducible: the stack banner is written once at the
# start and would no longer describe the interpreter that produced the later rows. On
# this Orin it is also actively wrong -- the PyPI aarch64 onnxruntime-gpu wheels carry no
# sm_87 cubins and no PTX, so the install succeeds and then every CUDA kernel launch
# fails with cudaErrorNoKernelImageForDevice. Pinned before any ultralytics import,
# including in the workers, which inherit this environment.
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')

HERE = Path(__file__).resolve().parent      # codebase/bench, copied to the board whole
# The checkpoint sits beside this script, so the default needs no repo layout.
DEFAULT_MODEL = 'best.pt'
# One level up, inside the checkout. Overridden with --data on a board that only has
# this folder plus an image tree.
DEFAULT_DATA = '../data/data.yaml'

# Ultralytics 8.4.x replaced the two boolean precision flags with one `quantize=`
# scheme: `half=True` becomes `quantize=16`, `int8=True` becomes `quantize=8`, and
# FP32 is `quantize=None`. The old flags still work -- cfg._handle_deprecation()
# forwards them onto `quantize` -- but they no longer appear anywhere in the export
# table, which is what silently broke precision_supported(). Both spellings are kept
# so one bench.py reads either release; quantize_api() decides which is live.
PRECISIONS_QUANTIZE = {32: {}, 16: {'quantize': 16}, 8: {'quantize': 8}}
PRECISIONS_LEGACY = {32: {}, 16: {'half': True}, 8: {'int8': True}}
# The `valid_args` entry a format must declare for the precision to reach the
# exporter at all, on releases that predate `quantize`. FP32 needs nothing, which is
# why it has no entry here. On `quantize` releases every format declares the single
# `quantize` argument and the per-precision authority moves to the exporter's
# FP16_FORMATS / INT8_FORMATS sets instead; see precision_supported().
PRECISION_ARG = {16: 'half', 8: 'int8'}


def quantize_api():
    """Does this Ultralytics release take `quantize=`, or the legacy `half=`/`int8=`?

    Read from benchmark()'s own signature rather than from a version number, because
    the version is a proxy and the signature is the thing actually being called.
    """
    import inspect
    from ultralytics.utils.benchmarks import benchmark
    return 'quantize' in inspect.signature(benchmark).parameters


def precision_kwargs(bits):
    """The benchmark()/predict() keyword arguments that select `bits`."""
    return (PRECISIONS_QUANTIZE if quantize_api() else PRECISIONS_LEGACY)[bits]

# The line onnx2engine() logs immediately before builder.build_serialized_network().
# It is the only place TensorRT states the precision it actually built, so it is the
# difference between a reported FP16 row and an observed one.
TRT_PRECISION_RE = re.compile(r'building (INT8|FP16|FP32) engine')
# The exporter's closing banner names the file it actually wrote. Read rather than
# reconstructed from the model stem, because the stem-plus-suffix guess is wrong for
# the whole TFLite family: `tflite` is written to `<stem>_saved_model/<stem>_float32
# .tflite` (or _float16 / _int8), not to `<stem>.tflite`, so the guess hashed a path
# that never exists and the precision evidence for LiteRT was silently unavailable.
EXPORT_PATH_RE = re.compile(r'yolo predict task=\S+ model=(\S+)')
# benchmark() catches its own exceptions and reports them through LOGGER.error, so
# without this the reason a format failed exists only in the .log. Twenty-four rows
# of the archived Orin NX sweep failed with `inference not supported on GPU` and the
# JSON recorded no reason at all.
BENCH_FAIL_RE = re.compile(r'Benchmark failure for [^:]+: (.+)')
# Marker the worker uses to hand its one row back to the parent over stdout, so the
# rest of Ultralytics' very chatty output can go to the log untouched.
ROW_MARKER = '@@BENCH_ROW@@'


def label(bits):
    """'INT8' / 'FP16' / 'FP32' from the integer the CLI takes."""
    return 'INT8' if bits == 8 else f'FP{bits}'


# --------------------------------------------------------------------------- board


def detect_board():
    """Identify the board so a results file can be attributed to hardware.

    Pi and Jetson both expose a device-tree model string; everything else falls
    back to the hostname. Without this, a report from an Orin Nano and one from
    a Pi 5 are indistinguishable once they leave the machine that made them.
    """
    for path in ('/proc/device-tree/model', '/sys/firmware/devicetree/base/model'):
        try:
            return Path(path).read_text(errors='ignore').strip('\x00\n ')
        except OSError:
            pass
    return platform.node()


def board_slug(board):
    """Short, filename-safe tag: 'Raspberry Pi 5 Model B' -> 'raspberry-pi-5'."""
    value = board.lower()
    if 'orin nano' in value:
        return 'orin-nano'
    if 'orin nx' in value:
        return 'orin-nx'
    if 'jetson' in value or Path('/etc/nv_tegra_release').exists():
        return 'jetson'
    if 'raspberry pi 5' in value:
        return 'raspberry-pi-5'
    if 'raspberry pi' in value:
        return 'raspberry-pi'
    return ''.join(c if c.isalnum() else '-' for c in value)[:24].strip('-') or 'unknown'


def resolve(path):
    """Resolve a relative path against this script, not the cwd."""
    p = Path(path)
    return p if p.is_absolute() else (HERE / p).resolve()


def _read(path):
    """First line of a sysfs file, or None. Never raises: this is all best effort."""
    try:
        return Path(path).read_text(errors='ignore').strip('\x00\n ') or None
    except OSError:
        return None


def _sh(argv, timeout=15):
    """Run a command and return its combined output, or None if it is not there.

    Every caller is optional diagnostics, so a missing binary, a permission error
    or a hang must degrade to a blank field rather than end the sweep.
    """
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return (p.stdout + p.stderr).strip() or None


def power_mode():
    """(name, id) from `nvpmodel -q`, or (None, None) off a Jetson.

    Output is two lines, 'NV Power Mode: MAXN' then the mode number. This is the
    single field whose absence made the archived Orin NX run unusable.
    """
    out = _sh(['nvpmodel', '-q'])
    if not out:
        return None, None
    name = mode_id = None
    for line in out.splitlines():
        line = line.strip()
        if 'power mode' in line.lower() and ':' in line:
            name = line.split(':', 1)[1].strip()
        elif line.isdigit() and name is not None and mode_id is None:
            mode_id = line
    return name, mode_id


def _gpu_freq():
    """(current, min, max, governor) for the integrated GPU, in MHz, or Nones.

    Orin exposes the GPU as a devfreq node named after its bus address. Globbing
    for '*.gpu' keeps this working across Orin variants and JetPack releases
    rather than hardcoding 17000000.gpu.

    `min` is read because it, not `cur`, is what says whether the clocks are
    locked: `jetson_clocks` works by raising min_freq to max_freq. The archived
    Orin NX sweep passed `--require-power-mode MAXN` and then ran with the GPU at
    306 of 918 MHz, which no field in that report made visible.
    """
    for base in sorted(Path('/sys/class/devfreq').glob('*.gpu')):
        cur, mn = _read(base / 'cur_freq'), _read(base / 'min_freq')
        mx, gov = _read(base / 'max_freq'), _read(base / 'governor')
        if cur:
            mhz = lambda v: int(v) // 1_000_000 if v else None      # noqa: E731
            return mhz(cur), mhz(mn), mhz(mx), gov
    return None, None, None, None


def _cpu_state():
    """(online cores, min observed MHz, max observed MHz, governor, locked).

    Reported per sweep phase because a board that drops cores or downclocks
    between the first and last format produces a table whose rows are not
    comparable with each other, let alone with another board's. `locked` compares
    every core's scaling_min_freq against its scaling_max_freq, which is what
    `jetson_clocks` and the Pi's `performance` governor both produce.
    """
    online = _read('/sys/devices/system/cpu/online')
    gov = _read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor')
    freqs, bounds = [], []
    root = Path('/sys/devices/system/cpu')
    for f in sorted(root.glob('cpu[0-9]*/cpufreq/scaling_cur_freq')):
        value = _read(f)
        if value:
            freqs.append(int(value) // 1000)
    for d in sorted(root.glob('cpu[0-9]*/cpufreq')):
        lo, hi = _read(d / 'scaling_min_freq'), _read(d / 'scaling_max_freq')
        if lo and hi:
            bounds.append(lo == hi)
    locked = all(bounds) if bounds else None
    return (online, (min(freqs) if freqs else None), (max(freqs) if freqs else None),
            gov, locked)


def _temps():
    """'cpu-thermal 48.2C; gpu-thermal 51.0C' across every named thermal zone.

    Taken before and after the sweep. A board that starts cool and ends throttled
    produces early rows that are faster than late ones for reasons that have
    nothing to do with the format being measured.
    """
    parts = []
    for zone in sorted(Path('/sys/class/thermal').glob('thermal_zone*')):
        kind, milli = _read(zone / 'type'), _read(zone / 'temp')
        if kind and milli:
            try:
                parts.append(f'{kind} {int(milli) / 1000:.1f}C')
            except ValueError:
                pass
    return '; '.join(parts) or None


def device_state():
    """Everything about how the board is configured right now, as flat strings.

    Called before and after the sweep. The fields that cannot drift (JetPack
    version) are printed once in the header; the ones that can (clocks, temps)
    are printed for both phases so throttling during a long run is visible.
    """
    state = {}
    name, mode_id = power_mode()
    if name:
        state['power_mode'] = f'{name} (id {mode_id})' if mode_id else name
    cur, gmin, mx, gov = _gpu_freq()
    if cur is not None:
        state['gpu_mhz'] = f'{cur} of {mx} max' if mx else str(cur)
        if gmin is not None and mx is not None:
            state['gpu_locked'] = 'yes' if gmin == mx else f'no (min {gmin} of {mx})'
        if gov:
            state['gpu_governor'] = gov
    online, lo, hi, cgov, clocked = _cpu_state()
    if online:
        state['cpu_online'] = online
    if hi is not None:
        state['cpu_mhz'] = f'{lo} to {hi}' if lo != hi else str(hi)
    if cgov:
        state['cpu_governor'] = cgov
    if clocked is not None:
        state['cpu_locked'] = 'yes' if clocked else 'no'
    temps = _temps()
    if temps:
        state['thermal'] = temps
    watts = read_power_w(power_rails())
    if watts is not None:
        state['board_watts'] = f'{watts:.2f}'
    # jetson_clocks --show prints the machine name first and the clock state after,
    # so the old `splitlines()[0]` recorded 'SOC family:tegra234' -- true, and silent
    # about the only thing the field exists to answer. Keep the lines that name a
    # clock instead. Needs root on some releases; a permission error is itself worth
    # recording, because it means nobody verified the clocks.
    clocks = _sh(['jetson_clocks', '--show'])
    if clocks:
        wanted = [ln.strip() for ln in clocks.splitlines()
                  if any(k in ln for k in ('GPU', 'MinFreq', 'MaxFreq', 'Online'))]
        state['jetson_clocks'] = ' | '.join(wanted)[:400] or clocks.splitlines()[0][:120]
    tegra = _read('/etc/nv_tegra_release')
    if tegra:
        state['tegra_release'] = tegra.splitlines()[0][:120]
    jetpack = _sh(['dpkg-query', '-W', "-f=${Version}", 'nvidia-jetpack'])
    if jetpack and not jetpack.lower().startswith('dpkg-query:'):
        state['jetpack'] = jetpack
    # Pi 5 equivalents. get_throttled is a bitfield; a non-zero value means the
    # firmware capped the clock at some point during the run.
    temp = _sh(['vcgencmd', 'measure_temp'])
    if temp and 'temp=' in temp:
        state['pi_temp'] = temp.split('temp=', 1)[1]
    throttled = _sh(['vcgencmd', 'get_throttled'])
    if throttled and 'throttled=' in throttled:
        state['pi_throttled'] = throttled.split('throttled=', 1)[1]
    arm = _sh(['vcgencmd', 'measure_clock', 'arm'])
    if arm and '=' in arm:
        try:
            state['pi_arm_mhz'] = str(int(arm.split('=', 1)[1]) // 1_000_000)
        except ValueError:
            pass
    return state


def _version(*dists):
    """First installed version among candidate distribution names, or None.

    Uses package metadata rather than importing, so recording that TensorRT is
    present costs nothing and cannot perturb the process the sweep runs in.
    """
    from importlib.metadata import PackageNotFoundError, version
    for dist in dists:
        if dist.endswith('*'):                  # CUDA-suffixed family, see below
            found = _version_globbed(dist[:-1])
            if found:
                return found
            continue
        try:
            return version(dist)
        except PackageNotFoundError:
            continue
    return None


def _version_globbed(prefix):
    """Version of the first installed distribution whose name starts with `prefix`.

    NVIDIA renames its wheels per CUDA major -- TensorRT has shipped as `tensorrt`,
    `tensorrt-cu12` and now `tensorrt_cu13` -- so a fixed candidate list goes stale
    on the next toolkit and reports a present TensorRT as absent. That is a silent
    provenance hole rather than a crash: the run still happens, and the banner
    understates what built the engine. Matching the family by prefix survives the
    rename. Names are compared with '-' and '_' folded, because both spellings occur.
    """
    from importlib.metadata import distributions
    norm = prefix.replace('-', '_').lower()
    for dist in distributions():
        name = (dist.metadata['Name'] or '').replace('-', '_').lower()
        # Skip the split-out `_bindings` / `_libs` payload wheels: they carry the
        # same version as the umbrella package but are not what `import` resolves.
        if name.startswith(norm) and not name.endswith(('_bindings', '_libs')):
            return dist.version
    return None


def software_stack():
    """Versions of everything that can change a latency number.

    The archived runs recorded only ultralytics, and were 8.4.125 / 8.4.126 /
    8.4.127 across the three boards. A TensorRT minor version differing between
    two Jetsons is enough to explain a 2x gap, and nothing in the old output
    would have shown it.
    """
    stack = {'python': platform.python_version()}
    for key, dists in (
        ('ultralytics', ('ultralytics',)),
        ('torch', ('torch',)),
        ('torchvision', ('torchvision',)),
        ('tensorrt', ('tensorrt', 'tensorrt-cu*', 'tensorrt_lean')),
        ('onnxruntime', ('onnxruntime-gpu', 'onnxruntime')),
        ('openvino', ('openvino',)),
        ('mnn', ('MNN',)),
        ('ncnn', ('ncnn',)),
        ('tensorflow', ('tensorflow', 'tensorflow-cpu')),
        ('numpy', ('numpy',)),
        ('opencv', ('opencv-python', 'opencv-python-headless')),
    ):
        found = _version(*dists)
        if found:
            stack[key] = found
    try:
        import torch
        stack['cuda'] = torch.version.cuda or 'none'
        stack['cudnn'] = str(torch.backends.cudnn.version() or 'none')
        stack['torch_cuda_available'] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            stack['gpu'] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return stack


def onnx_providers():
    """Execution providers onnxruntime will actually use, or None if absent.

    This decides whether an ONNX row is a GPU measurement or a CPU one. On both
    archived Jetsons ONNX ran at 92 to 120 ms against TensorRT's 10 to 20 ms,
    which is the CPU provider, yet the report recorded the row as cuda:0.
    """
    try:
        import onnxruntime
        return onnxruntime.get_available_providers()
    except Exception:
        return None


# --------------------------------------------------------------------------- power


def power_rails():
    """{rail label: (kind, path, path)} for every board power rail sysfs exposes.

    A latency table on its own does not establish that a model is deployable on a
    battery or a PoE budget, so the board's own INA monitors are read. JetPack 5
    and 6 expose them through hwmon as `in<N>_label` with `in<N>_input` (mV) and
    `curr<N>_input` (mA); JetPack 4 exposes them through iio as `rail_name_<N>`
    with `in_power<N>_input` (mW). A Raspberry Pi has no equivalent rail, so this
    returns {} there and every power field is simply absent from that board's
    report rather than guessed at.
    """
    rails = {}
    for base in sorted(Path('/sys/class/hwmon').glob('hwmon*')):
        for label_file in sorted(base.glob('in*_label')):
            idx = label_file.name[2:-6]                     # 'in3_label' -> '3'
            label = _read(label_file)
            if not (label and idx.isdigit()):
                continue
            volt, curr = base / f'in{idx}_input', base / f'curr{idx}_input'
            watt = base / f'power{idx}_input'
            if volt.exists() and curr.exists():
                rails[label] = ('mv_ma', volt, curr)
            elif watt.exists():
                rails[label] = ('uw', watt, None)
    for base in sorted(Path('/sys/bus/i2c/drivers').glob('ina3221x/*/iio:device0')):
        for name_file in sorted(base.glob('rail_name_*')):
            idx = name_file.name.rsplit('_', 1)[-1]
            label, watt = _read(name_file), base / f'in_power{idx}_input'
            if label and watt.exists():
                rails[label] = ('mw', watt, None)
    return rails


def read_power_w(rails):
    """Board power in watts right now, or None where no rail is exposed.

    A rail whose label names the board input (VDD_IN, POM_5V_IN) already totals
    the others, so it is used alone; adding it to its own children would double
    count. Without such a rail the individual rails are summed, which is the
    closest available figure for board draw.
    """
    values = {}
    for label, (kind, a, b) in rails.items():
        try:
            if kind == 'mv_ma':
                values[label] = int(_read(a)) * int(_read(b)) / 1e6
            elif kind == 'mw':
                values[label] = int(_read(a)) / 1e3
            else:
                values[label] = int(_read(a)) / 1e6
        except (TypeError, ValueError):
            continue
    if not values:
        return None
    for label, watts in values.items():
        if '_IN' in label.upper():
            return watts
    return sum(values.values())


class PowerSampler:
    """Mean and peak board watts over a timed region, sampled in a thread.

    Used only around the steady-state inference loop, never around an export: a
    figure that averaged a TensorRT build together with inference would describe
    neither. Degrades to empty when the board exposes no rail.
    """

    def __init__(self, interval=0.25):
        self.rails = power_rails()
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        if self.rails:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def _loop(self):
        while not self._stop.is_set():
            watts = read_power_w(self.rails)
            if watts is not None:
                self.samples.append(watts)
            self._stop.wait(self.interval)

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        return False

    def result(self):
        if not self.samples:
            return {}
        return {'power_w_mean': round(statistics.mean(self.samples), 2),
                'power_w_max': round(max(self.samples), 2),
                'power_samples': len(self.samples)}


def peak_rss_mb():
    """This process's high-water RSS in MB, or None off Linux.

    Recorded per pass because a format that is fast and does not fit is not
    deployable. VmHWM covers the export too, which is the peak the board has to
    survive; the steady-state figure is taken separately during inference.

    Repeats of a pair now share one process, and VmHWM never falls, so every
    repeat of a pair reports the same peak -- still the export-inclusive peak it
    always meant, with the run-to-run scatter gone. `rss_mb` from sustained() is
    the per-repeat steady-state figure and is unaffected.
    """
    value = _read('/proc/self/status')
    for line in (value or '').splitlines():
        if line.startswith('VmHWM:'):
            try:
                return round(int(line.split()[1]) / 1024, 1)
            except (IndexError, ValueError):
                return None
    return None


def rss_mb():
    """This process's resident set right now, in MB, or None off Linux."""
    for line in (_read('/proc/self/status') or '').splitlines():
        if line.startswith('VmRSS:'):
            try:
                return round(int(line.split()[1]) / 1024, 1)
            except (IndexError, ValueError):
                return None
    return None


# ------------------------------------------------------------------- format table


# Columns export_formats() must provide. Named, not positional: see export_table().
FORMAT_COLUMNS = ('Format', 'Argument', 'Suffix', 'CPU', 'GPU', 'Arguments')
# Columns benchmark() must return. Everything downstream keys off these exact
# strings -- `'✅' in row['Status❔']` decides what reaches the summary at all -- so a
# renamed column would empty the table rather than error. Checked in the worker.
ROW_COLUMNS = ('Format', 'Status❔', 'Size (MB)', 'Inference time (ms/im)')


def export_table():
    """{format argument: {name, suffix, valid_args, cpu, gpu}} from Ultralytics.

    Read rather than hardcoded, because `valid_args` is the authority on which
    precisions a format can even receive, and it changes between releases.

    Columns are taken BY NAME. An earlier version unpacked the dict positionally
    (`name, arg, suffix, cpu, gpu, valid_args, *_`), which is only correct while
    Ultralytics keeps `Arguments` sixth. Key order is not part of that API: 8.4.60
    returns Format/Argument/Suffix/CPU/GPU/Arguments/Env, and one column inserted
    ahead of `Arguments` silently binds valid_args to the wrong list, at which
    point `precision_supported()` answers False for every format and the sweep
    quietly degrades to FP32 with a skip line as its only trace. That is what
    produced the FP32-only archived sweeps. A missing column now aborts.
    """
    from ultralytics.engine.exporter import export_formats
    formats = export_formats()
    missing = [c for c in FORMAT_COLUMNS if c not in formats]
    if missing:
        raise SystemExit(
            f'export_formats() is missing {missing}; it returned {list(formats)}. '
            f'This Ultralytics release changed the schema bench.py reads, so the '
            f'per-format precision support cannot be determined. Update '
            f'FORMAT_COLUMNS rather than letting the sweep run without it.')
    cols = {c: list(formats[c]) for c in FORMAT_COLUMNS}
    table = {}
    for i, arg in enumerate(cols['Argument']):
        table[arg] = {'arg': arg, 'name': cols['Format'][i],
                      'suffix': cols['Suffix'][i],
                      'valid_args': list(cols['Arguments'][i]),
                      'cpu': bool(cols['CPU'][i]), 'gpu': bool(cols['GPU'][i])}
    return table


def quantize_format_sets():
    """{16: FP16_FORMATS, 8: INT8_FORMATS} on releases that have them, else None.

    On a `quantize=` release these frozensets are the exporter's own answer to "can
    this format be built at this precision", and validate_args() asserts against
    exactly them. `valid_args` cannot answer it any more: every quantizable format
    declares the one `quantize` argument whether it supports FP16, INT8 or both.
    """
    from ultralytics.engine import exporter
    sets = {16: getattr(exporter, 'FP16_FORMATS', None),
            8: getattr(exporter, 'INT8_FORMATS', None)}
    return None if None in sets.values() else sets


def precision_supported(entry, bits):
    """Can this format receive this precision flag at all?

    FP32 is always available. Anything else must be declared by the exporter,
    otherwise Ultralytics either drops the flag without a word -- leaving an FP32
    model wearing another label -- or fails the export on an assert. PyTorch
    declares no export arguments at all, so it is an FP32 reference row and nothing
    more.

    The authority moved in 8.4.x: pre-`quantize` releases name `half`/`int8` in each
    format's `valid_args`, `quantize` releases keep per-precision format sets on the
    exporter module. Ask whichever one this release provides.
    """
    if bits == 32:
        return True
    sets = quantize_format_sets()
    if sets is not None:
        return entry['arg'] in sets[bits]
    return PRECISION_ARG[bits] in entry['valid_args']


def runnable(entry):
    """Can `benchmark()` run inference on this format on this machine at all?

    A format that declares neither CPU nor GPU inference (RKNN, Axelera, DEEPX,
    Qualcomm QNN) fails the same capability assert whichever device it is given,
    so every pass it is offered costs a full Ultralytics import to produce a row
    that was never obtainable. Skipping them is what keeps a three-precision
    sweep inside a working afternoon on a Pi.
    """
    return bool(entry['cpu'] or entry['gpu'])


def worker_device(entry, device):
    """The device to hand the worker for this format, which is not always --device.

    benchmark() asserts the format's own capability flag against the device it is
    given: with device=cuda it raises `inference not supported on GPU` for every
    CPU-only format. On the archived Orin NX sweep that removed OpenVINO and
    ExecuTorch -- both of which exported and ran fine on the Pi -- so the Jetson
    tables were missing exactly the CPU backends the Pi table had, and the reason
    appeared only in the log. A CPU-only format is now benchmarked on the CPU,
    which is where it would run in deployment regardless of what --device said.
    """
    if device.startswith('cpu'):
        return device
    if entry['gpu']:
        return device
    return 'cpu' if entry['cpu'] else device


def backend_device(arg, device, providers):
    """Where the row will really execute, as opposed to what --device asked for.

    Only TorchScript, TensorRT and eager PyTorch reach the GPU on these boards.
    ONNX does so only when onnxruntime exposes a CUDA provider, which the Jetson
    aarch64 wheels usually do not. Everything else is a CPU runtime whatever
    device= was passed to it.
    """
    if device.startswith('cpu'):
        return 'cpu'
    if arg in {'-', 'torchscript', 'engine'}:
        return device
    if arg == 'onnx':
        if providers and any('CUDA' in p or 'Tensorrt' in p for p in providers):
            return device
        return 'cpu'
    return 'cpu'


def artifact_path(model, suffix):
    """Fallback guess at where Ultralytics puts the export for a given suffix.

    Suffixes are either a real extension ('.engine') or a directory tag
    ('_ncnn_model'), so this cannot use with_suffix() alone. It is a guess and
    not the authority: the TFLite family writes into the SavedModel directory
    under a precision-dependent name, so `export_path()` reads the exporter's own
    banner first and falls back here only when there is none.
    """
    return Path(str(Path(model).with_suffix('')) + suffix)


def export_path(log_text, model, suffix):
    """The file the exporter says it wrote, or the stem-plus-suffix guess.

    `<stem>.tflite` never exists -- the real artifact is `<stem>_saved_model/
    <stem>_float32.tflite`, `_float16` or `_int8` -- so hashing the guess made the
    precision evidence for LiteRT permanently empty and its cells permanently
    `FP16?`. The banner names the actual path for every format that can be
    re-loaded, which is every format benchmarked here.
    """
    found = EXPORT_PATH_RE.search(log_text)
    if found:
        path = Path(found.group(1))
        if path.exists():
            return path
    return artifact_path(model, suffix)


# Everything beside the checkpoint that a pass may leave behind is deleted before
# the next one starts, so these are the extensions it must never touch.
KEEP_SUFFIXES = {'.pt', '.py', '.yaml', '.yml', '.md', '.json', '.log', '.txt'}


def clean_artifacts(model, table):
    """Delete every export beside the checkpoint before a pass runs.

    Three defects need this. A failed export leaves the previous pass's file in
    place, so a hash taken afterwards reports an older precision as this one's
    evidence. The TFLite family writes into `<stem>_saved_model/`, which
    `digest()` hashes whole, so a LiteRT pass changes the SavedModel artifact's
    hash and -- with pair order shuffled -- SavedModel's own FP32 baseline stops
    being reproducible between repeats. And several exporters encode the
    precision in the filename (`<stem>_int8.onnx`, `<stem>_float16.tflite`), so a
    name-per-suffix sweep would leave them behind entirely.

    Matching is therefore by stem prefix, minus the extensions a working
    directory is expected to hold. benchmark() re-exports unconditionally, so
    every pass starting from the checkpoint alone costs disk churn and nothing
    else.
    """
    model = Path(model)
    for path in sorted(model.parent.glob(model.stem + '*')):
        if path == model or (path.is_file() and path.suffix.lower() in KEEP_SUFFIXES):
            continue
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        except OSError:
            pass                                    # read-only or in use: the hash
                                                    # still identifies what was built


def digest(path):
    """Short content hash of an export, directory or file, '' if it is missing.

    This is what catches a precision flag that was accepted and then changed
    nothing. Two rows labelled FP32 and FP16 whose artifacts hash the same are
    one measurement reported twice, which is exactly what the archived MNN, NCNN,
    OpenVINO and ExecuTorch rows turned out to be.
    """
    path = Path(path)
    if not path.exists():
        return ''
    h = hashlib.sha256()
    files = sorted(p for p in path.rglob('*') if p.is_file()) if path.is_dir() else [path]
    for f in files:
        h.update(f.name.encode())
        try:
            with open(f, 'rb') as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b''):
                    h.update(chunk)
        except OSError:
            return ''
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------- inputs


def data_for_split(data, split, out_dir, slug):
    """Return a data yaml that makes `benchmark()` evaluate on `split`.

    benchmark() cannot be told which split to use. Its validation call is a fixed
    argument list:

        results = exported_model.val(data=data, batch=1, imgsz=imgsz, plots=False,
                                     device=device, half=half, int8=int8,
                                     verbose=False, conf=0.001)

    with no split= and no **kwargs (its own **kwargs go to export(), not val()), so
    val() falls back to default.yaml's `split: val`. Passing split= to benchmark()
    silently forwards it to the EXPORTER and changes nothing about what is scored.

    The only lever left is the yaml itself, so for a non-val split we write a copy whose
    `val:` key points at that split's images. This matters because the paper reports the
    held-out test split: without it, the edge table's mAP column would be validation
    while the accuracy table is test, an inconsistency worse than either alone.

    `path:` is set to the original yaml's directory so the relative image paths
    (`../test/images`) still resolve from the rewritten copy's new location.
    """
    if split == 'val':
        return data
    import yaml
    cfg = yaml.safe_load(Path(data).read_text(encoding='utf-8'))
    if split not in cfg:
        raise SystemExit(f'{data} has no `{split}:` key (has {sorted(cfg)})')
    cfg['val'] = cfg[split]          # what val() will actually load
    cfg['path'] = str(Path(data).parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f'{slug}.data-{split}.yaml'
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    return out


IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp'}


def split_folder(data, split):
    """Resolve one split key of a data yaml the way Ultralytics resolves it.

    The `../` fallback is not a nicety, it is the whole reason this function
    exists. Ultralytics' check_det_dataset() resolves `train: ../train/images`
    against `path:`, and when that does not exist it retries with the `../`
    stripped. Roboflow writes exactly that layout, so on this dataset the plain
    resolution points at `codebase/train/images`, which is not there, and the
    real images are at `codebase/data/train/images`, which the retry finds.

    Without the retry, sample_images() below returned [] for every split of this
    dataset and said nothing about it: warmup() and sustained() then ran on a
    blank np.zeros frame instead of real images, so every `sustained_fps`,
    `power_w_mean` and `mj_per_frame` in the reports produced before this fix was
    measured on a frame with no detections in it -- the postprocessing cost a
    deployability number exists to capture was the one thing excluded.
    """
    import yaml
    cfg = yaml.safe_load(Path(data).read_text(encoding='utf-8'))
    root = Path(cfg.get('path') or Path(data).parent)
    raw = cfg[split]
    target = Path(raw)
    if target.is_absolute():
        return target
    folder = (root / target).resolve()
    if not folder.exists() and str(raw).startswith('../'):
        folder = (root / str(raw)[3:]).resolve()
    return folder


def split_images(data, split):
    """Image files behind one split key of a data yaml, [] if it cannot be read."""
    try:
        return sorted(f for f in split_folder(data, split).iterdir()
                      if f.suffix.lower() in IMAGE_SUFFIXES)
    except Exception:
        return []


def sample_images(data, count):
    """A few real images from the yaml's scored split, for warmup and power.

    Real frames, not a blank array: NMS cost scales with the number of detections
    a frame produces, and a deployability figure taken on an empty image
    understates the postprocessing the deployed pipeline actually pays. Returns
    [] when the tree cannot be read; the callers fall back to a blank frame and
    now say so rather than reporting the substitution as a measurement.
    """
    return split_images(data, 'val')[:count]


def warmup(model, imgsz, device, seconds, data):
    """Run the checkpoint until the board's clocks have finished ramping.

    Jetson's GPU governor scales on demand, and a batch=1 validation loop with
    Python preprocessing between inferences is bursty enough that the first
    format measured can be scored at a lower clock than the last. Burning a fixed
    interval first puts every format on the same side of that ramp.

    Runs as its own process for the same reason the pairs do: warming up in the
    parent would leave a CUDA context alive in it for the whole sweep, competing
    for memory with every TensorRT build that follows on an 8 GB Nano.
    """
    from ultralytics import YOLO
    import numpy as np
    before = _gpu_freq()[0], _cpu_state()[2]
    net = YOLO(str(model))
    frames = [str(f) for f in sample_images(data, 16)] or [
        np.zeros((imgsz, imgsz, 3), dtype='uint8')]
    end, passes = time.time() + seconds, 0
    while time.time() < end:
        net.predict(frames[passes % len(frames)], imgsz=imgsz, device=device,
                    verbose=False)
        passes += 1
    after = _gpu_freq()[0], _cpu_state()[2]
    print(f'Warmup: {passes} passes in {seconds}s | GPU MHz {before[0]} -> {after[0]} '
          f'| CPU MHz {before[1]} -> {after[1]}', flush=True)


def sustained(artifact, task, frames, imgsz, device, bits, seconds):
    """End-to-end FPS, board watts and steady-state RSS for one exported artifact.

    `benchmark()`'s "Inference time" is model inference only, which is the right
    number for comparing backends and the wrong one for a deployability claim: it
    excludes the preprocessing and NMS the deployed pipeline pays, and it says
    nothing about power or memory. This runs the export the way it would actually
    be used -- predict() over real frames, back to back, after its own short
    warmup -- and reports frames per second, mean board watts, millijoules per
    frame and resident memory beside it.

    Failure is not an error: several formats export and validate but cannot be
    re-loaded through AutoBackend on this board, and a missing power figure is
    better than a fabricated one.
    """
    try:
        from ultralytics import YOLO
        net = YOLO(str(artifact), task=task)
        # predict() takes the same precision spelling as export on both APIs, but
        # only FP16 is a runtime choice: an INT8 artifact carries its quantization,
        # so the FP32 default is what a deployed pipeline would pass.
        kw = dict(imgsz=imgsz, device=device, verbose=False,
                  **(precision_kwargs(bits) if bits == 16 else {}))
        for i in range(8):                                  # settle the backend
            net.predict(frames[i % len(frames)], **kw)
        count, end = 0, time.time() + seconds
        with PowerSampler() as sampler:
            start = time.time()
            while time.time() < end:
                net.predict(frames[count % len(frames)], **kw)
                count += 1
            elapsed = time.time() - start
        out = {'sustained_fps': round(count / elapsed, 2) if elapsed else '',
               'sustained_frames': count,
               'rss_mb': rss_mb()}
        out.update(sampler.result())
        if out.get('power_w_mean') and out['sustained_fps']:
            out['mj_per_frame'] = round(
                out['power_w_mean'] / out['sustained_fps'] * 1000, 1)
        return out
    except Exception as e:
        return {'sustained_error': f'{type(e).__name__}: {e}'[:200]}


# -------------------------------------------------------------------------- worker


def metric_key(task):
    """benchmark()'s own mAP column name for this task.

    Read from Ultralytics' table rather than hardcoded, because `revalidate()`
    below has to produce the exact column `aggregate()` and the archived reports
    key off, and that name is task-dependent.
    """
    from ultralytics.utils.benchmarks import TASK2METRIC
    return TASK2METRIC[task]


def revalidate(artifact, task, data, imgsz, device, bits, eps=1e-3):
    """Re-time an export that is already on disk, without rebuilding it.

    This is the repeat pass. `benchmark()` exports unconditionally (see
    clean_artifacts), so asking it for a second measurement of the same pair
    rebuilds the artifact first -- on TensorRT INT8 that is minutes of builder
    per repeat, and it is time spent measuring the exporter rather than the
    thing being reported. What the paper quotes is inference, so only inference
    is repeated: the artifact pass 1 built is loaded again and validated again.

    The call is benchmark()'s own validation call, argument for argument
    (batch=1, conf=0.001, plots off), so `Inference time (ms/im)` and the mAP
    column mean exactly what they mean in a pass-1 row and the two are poolable
    in the same median. Diverge from it here and the repeats stop being repeats.

    One consequence worth stating: repeats of a pair now run back to back inside
    one process on one export, so `spread_x` measures inference variance and no
    longer carries export-to-export variance. That is the narrower number, and
    it is the one a real-time claim rests on.
    """
    from ultralytics import YOLO
    from ultralytics.utils import ASSETS
    from ultralytics.utils.files import file_size
    net = YOLO(str(artifact), task=task)
    kw = precision_kwargs(bits)
    # Settle the backend the way benchmark() does before its own val(), on the
    # same asset it uses, so the first timed batch is not paying lazy allocation
    # that the pass-1 row never paid.
    net.predict(ASSETS / 'bus.jpg', imgsz=imgsz, device=device, verbose=False, **kw)
    results = net.val(data=str(data), batch=1, imgsz=imgsz, plots=False,
                      device=device, verbose=False, conf=0.001, **kw)
    speed = results.speed['inference']
    key = metric_key(task)
    # Stringified to match a pass-1 row exactly. benchmark() returns its frame
    # through `pl.all().cast(pl.String)`, so every measurement column arrives from
    # it as text; emitting floats here would leave `runs` holding two types for
    # one column, and anything reading the JSON without a float() around it would
    # work on repeat 1 and raise on repeat 2.
    return {'Status❔': '✅',
            'Size (MB)': str(round(file_size(artifact), 1)),
            key: str(round(results.results_dict[key], 4)),
            'Inference time (ms/im)': str(round(speed, 2)),
            'FPS': str(round(1000 / (speed + eps), 2))}


def worker(args):
    """Benchmark one (format, precision) pair and print one JSON row per repeat.

    Runs as its own process, which is what lets the parent shuffle pair order
    without TensorFlow, MNN and PaddlePaddle contaminating each other's protobuf
    and thread pools, and what turns a segfaulting export into a failed row
    instead of a lost sweep.

    `--worker-repeat` is handled here rather than by the parent so the export is
    built once and measured N times. See revalidate().
    """
    import io
    import logging
    from ultralytics.utils import LOGGER
    from ultralytics.utils.benchmarks import benchmark

    bits = args.worker_precision
    table = export_table()
    entry = table[args.worker_format]

    # Start from the checkpoint alone, so nothing this pass reports can have been
    # produced by an earlier one. See clean_artifacts().
    clean_artifacts(args.model, table)

    # INT8 needs calibration images, and benchmark() hands the exporter the same
    # yaml it scores on. That yaml has had `val:` rewritten to the TEST split (see
    # data_for_split), so the default would calibrate the quantized model on the
    # very images its mAP is then measured on. `split=` is the exporter's own
    # selector for the calibration set and reaches it through benchmark's **kwargs,
    # so the calibration set is named explicitly and is not the scored split.
    extra = ({'split': args.calib_split, 'fraction': args.calib_fraction}
             if bits == 8 else {})

    # Tap the Ultralytics logger so the TensorRT builder's own precision line can
    # be read back. It is the only place the applied precision is stated, and a
    # reported precision that nobody observed is what put the archived table wrong.
    # The tap also carries the exporter's artifact path and benchmark()'s own
    # failure line, neither of which is returned to the caller.
    tap = io.StringIO()
    handler = logging.StreamHandler(tap)
    handler.setLevel(logging.INFO)
    LOGGER.addHandler(handler)
    row = {}
    try:
        df = benchmark(model=Path(args.model), data=str(args.data), imgsz=args.imgsz,
                       device=args.device, format=args.worker_format,
                       **precision_kwargs(bits), **extra)
        records = df.to_dicts()
        row = records[0] if records else {}
        row.pop(' ', None)          # per-call row number, meaningless once merged
        absent = [c for c in ROW_COLUMNS if c not in row]
        if absent:
            row['schema_error'] = (
                f'benchmark() did not return {absent}; it returned {sorted(row)}. '
                f'Every status and latency downstream is keyed off those exact '
                f'column names, so this Ultralytics release would produce an empty '
                f'table rather than an error.')
    except Exception as e:
        row = {'Format': entry['name'], 'Status❔': '❌',
               'error': f'{type(e).__name__}: {e}'}
    finally:
        LOGGER.removeHandler(handler)

    logged = tap.getvalue()
    applied = TRT_PRECISION_RE.search(logged)
    row['precision_requested'] = label(bits)
    row['calibration_split'] = args.calib_split if bits == 8 else ''
    # For TensorRT the builder states what it built, so that is what gets recorded.
    # For everything else the artifact hash below is the only available evidence.
    row['precision_applied'] = applied.group(1) if applied else ''
    # benchmark() swallows its own exceptions and reports them through LOGGER.error,
    # so without this the reason a format failed is in the .log and nowhere else.
    if not row.get('error'):
        failure = BENCH_FAIL_RE.search(logged)
        if failure:
            row['error'] = failure.group(1).strip()[:300]
    # Only hash an export this pass actually produced, and hash the path the
    # exporter says it wrote rather than a reconstruction of it.
    status = str(row.get('Status❔', ''))
    built = export_path(logged, args.model, entry['suffix'])
    row['artifact'] = str(built.name)
    row['artifact_sha'] = (digest(built) if ('✅' in status or '❎' in status) else '')

    # Steady-state deployability: end-to-end FPS, board watts and resident memory
    # for the artifact that was just measured. Only for rows that validated, since
    # anything else has no artifact worth loading.
    from ultralytics import YOLO
    import numpy as np
    task = YOLO(str(args.model)).task
    real = sample_images(args.data, 16)
    frames = [str(f) for f in real] or [
        np.zeros((args.imgsz, args.imgsz, 3), dtype='uint8')]

    def finish(r, rep):
        """Attach the deployability block and hand one repeat back to the parent."""
        if '✅' in str(r.get('Status❔', '')) and args.power_seconds:
            r.update(sustained(built, task, frames, args.imgsz,
                               args.device, bits, args.power_seconds))
            # A blank frame produces no detections, so NMS does almost nothing and
            # the end-to-end number stops being end-to-end. Silently substituting
            # it is how every sustained_fps before this fix came to be measured on
            # an empty image; the substitution is now carried on the row.
            r['sustained_frames_real'] = len(real)
        r['peak_rss_mb'] = peak_rss_mb()
        r['repeat'] = rep
        print(ROW_MARKER + json.dumps(r), flush=True)

    finish(row, 1)

    # Repeats 2..N re-time the artifact pass 1 built. A pair that did not reach a
    # usable artifact has nothing to re-time, so it is reported once and dropped
    # rather than retried N times -- the same reasoning that made the parent's
    # `dead` set skip a failed pair on later repeats, applied one level down.
    if '✅' not in status:
        return
    for rep in range(2, max(1, args.worker_repeat) + 1):
        static = {k: v for k, v in row.items()
                  if k in ('Format', 'precision_requested', 'calibration_split',
                           'precision_applied', 'artifact', 'artifact_sha')}
        try:
            static.update(revalidate(built, task, args.data, args.imgsz,
                                     args.device, bits))
        except Exception as e:
            # A repeat that dies leaves the pass-1 row standing rather than
            # taking the pair with it; aggregate() medians whatever survived and
            # records `n`, so a short group is visible in the report.
            static.update({'Status❔': '❌',
                           'error': f'repeat {rep}: {type(e).__name__}: {e}'[:300]})
        finish(static, rep)


# ------------------------------------------------------------------------ preflight


def _dist_installed(name):
    """Is this distribution installed, by its packaging name?"""
    from importlib.metadata import PackageNotFoundError, version
    try:
        version(name)
        return True
    except PackageNotFoundError:
        return False


def _onnxruntime_cuda_works():
    """(ok, detail) for onnxruntime's CUDA provider, by actually running on it.

    `get_available_providers()` listing CUDAExecutionProvider means the wheel was
    built with CUDA support, not that it carries kernels for THIS GPU. The
    2026-09-18 Orin NX sweep lost all three ONNX rows to exactly that gap: the
    provider was listed, `backend_device()` therefore routed ONNX to cuda:0, and
    every pass died in the first Mul with
    `cudaErrorNoKernelImageForDevice: no kernel image is available for execution
    on the device` -- an onnxruntime-gpu wheel with no SM 8.7 (Orin) kernels.
    Nothing short of executing a node detects this, so a two-node model is built
    and executed here, in about a second.
    """
    try:
        import numpy as np
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper
    except Exception as e:
        return True, f'not checked ({type(e).__name__})'
    if 'CUDAExecutionProvider' not in (ort.get_available_providers() or []):
        return True, 'no CUDA provider listed; ONNX will be measured on the CPU'
    try:
        node = helper.make_node('Mul', ['x', 'x'], ['y'])
        graph = helper.make_graph(
            [node], 'probe',
            [helper.make_tensor_value_info('x', TensorProto.FLOAT, [2, 2])],
            [helper.make_tensor_value_info('y', TensorProto.FLOAT, [2, 2])])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
        sess = ort.InferenceSession(model.SerializeToString(),
                                    providers=['CUDAExecutionProvider'])
        if 'CUDAExecutionProvider' not in sess.get_providers():
            return True, 'CUDA provider listed but not selected; ONNX falls back to CPU'
        sess.run(None, {'x': np.ones((2, 2), dtype='float32')})
        return True, 'CUDA provider executes'
    except Exception as e:
        return False, f'{type(e).__name__}: {e}'[:200]


def preflight(args, table, stack):
    """Package and environment checks that run before the sweep commits hours.

    Every check here is one that a completed sweep already paid for. The
    2026-09-18 Orin NX run produced fourteen good rows and lost five -- TensorRT
    FP16, TensorRT INT8 and all three ONNX precisions -- to two conditions that
    were both knowable in the first second: `nvidia-modelopt` was not installed,
    and `onnxruntime-gpu` was installed without kernels for the board's GPU. Two
    hours of sweep produced a table missing its headline row.

    Returns a list of (blocking, message). Blocking entries abort; the rest print
    and continue.
    """
    wanted = set(args.formats) if args.formats else set(table)
    quant = [b for b in args.precisions if b != 32]
    out = []

    # TensorRT quantized export. Ultralytics routes FP16 and INT8 engine builds
    # through nvidia-modelopt on TensorRT 10.9+; without it the export raises
    # `No module named 'modelopt'` and the pair is recorded as a board
    # limitation, which it is not.
    if 'engine' in wanted and quant and stack.get('tensorrt'):
        if not _dist_installed('nvidia-modelopt'):
            out.append((True,
                        f'nvidia-modelopt is not installed, so TensorRT '
                        f'{"/".join(label(b) for b in quant)} will fail to export on '
                        f'tensorrt {stack["tensorrt"]} and this sweep would report the '
                        f'fastest backend at FP32 only. Fix: `pip install '
                        f'nvidia-modelopt`. Bypass: --precisions 32, or --skip engine.'))

    # Two onnxruntime distributions in one environment is not merely untidy: they
    # share the `onnxruntime` import name, so which one answers
    # get_available_providers() decides whether ONNX is measured on the GPU or the
    # CPU, and therefore whether this board's ONNX rows are comparable with
    # another board's at all.
    if 'onnx' in wanted:
        both = [d for d in ('onnxruntime', 'onnxruntime-gpu') if _dist_installed(d)]
        if len(both) > 1:
            out.append((False,
                        f'both {" and ".join(both)} are installed and share the '
                        f'`onnxruntime` import name. Whichever wins decides whether '
                        f'ONNX is a GPU row or a CPU row here.'))
        ok, detail = _onnxruntime_cuda_works()
        if not ok:
            out.append((True,
                        f'onnxruntime lists CUDAExecutionProvider but cannot execute '
                        f'on this GPU ({detail}). backend_device() would route every '
                        f'ONNX pair to {args.device} and every one would fail. Fix: '
                        f'`pip uninstall onnxruntime-gpu` to measure ONNX on the CPU '
                        f'as the other boards do, or install a wheel built for this '
                        f'GPU. Bypass: --skip onnx.'))
        else:
            out.append((False, f'onnxruntime: {detail}'))

    # INT8 needs calibration images, and a silently empty calibration set produces
    # a quantized artifact whose mAP is a surprise rather than a measurement.
    if 8 in args.precisions:
        # Read the ORIGINAL yaml, not the one data_for_split() rewrote: that one
        # has `val:` pointed at the scored split, so asking it about `train` would
        # answer about `test` and the check would pass on an empty calibration set.
        found = split_images(args.data, args.calib_split)
        if not found:
            out.append((True,
                        f'--precisions includes INT8 but the `{args.calib_split}` split '
                        f'named by --calib-split resolves to no images under '
                        f'{args.data}. The INT8 rows would be calibrated on whatever '
                        f'the exporter falls back to, which is not a recorded input.'))
        else:
            out.append((False, f'INT8 calibration: {len(found)} image(s) in the '
                               f'`{args.calib_split}` split'))

    if not _dist_installed('nvidia-modelopt') and 'engine' in wanted and not quant:
        out.append((False, 'nvidia-modelopt absent; TensorRT FP32 does not need it.'))

    # The deployability block drives predict() over frames from the scored split.
    # When that split resolves to nothing the code falls back to a blank array,
    # which produces no detections and therefore almost no NMS -- so sustained_fps
    # and mj_per_frame would be measured on an empty image and reported as if they
    # were not. Not blocking when the power window is off, since nothing reads them.
    if args.power_seconds:
        scored = split_images(args.data, args.split)
        if not scored:
            out.append((True,
                        f'the `{args.split}` split resolves to no images under '
                        f'{args.data}, so sustained_fps, power_w_mean and '
                        f'mj_per_frame would be measured on a blank frame with no '
                        f'detections in it. Fix the data yaml, or pass '
                        f'--power-seconds 0 to drop those columns honestly.'))
        else:
            out.append((False, f'deployability frames: {len(scored)} image(s) in the '
                               f'`{args.split}` split'))
    return out


def run_preflight(args, table, stack):
    """Print the preflight findings and stop on a blocking one."""
    findings = preflight(args, table, stack)
    print('\nPreflight:')
    if not findings:
        print('  all checks passed')
    for blocking, message in findings:
        print(f'  {"BLOCKING" if blocking else "note"}: {message}')
    if any(b for b, _ in findings):
        raise SystemExit(
            '\npreflight failed. Every blocking item above would have produced a '
            'missing row hours from now rather than an error now. Fix them, or pass '
            '--no-preflight to sweep anyway.')


# ---------------------------------------------------------------------------- smoke


def smoke_test(args, model, data, table, out_dir):
    """Run one cheap pair end to end before the real sweep starts.

    The preflight above checks that the pieces are installed; this checks that
    they fit together. It runs the PyTorch pair -- the one format that needs no
    export, so it costs a validation pass and not a builder -- through the same
    worker, the same subprocess plumbing, the same rewritten data yaml and the
    same row marker the sweep will use. If the split yaml points at nothing, the
    device string is wrong, the checkpoint is not loadable, or the worker cannot
    hand a row back, it surfaces in about a minute instead of after the first
    TensorRT build.

    Deliberately not a rehearsal of every pair: exporting all of them twice would
    cost more than the sweep it is protecting.
    """
    arg = '-' if '-' in table else sorted(table)[0]
    entry = table[arg]
    device = worker_device(entry, args.device)
    print(f'\nSmoke test: {entry["name"]} FP32 on {device} (no export, no warmup, '
          f'no power window)', flush=True)
    argv = [sys.executable, str(Path(__file__).resolve()),
            '--worker-format', arg, '--worker-precision', '32',
            '--worker-repeat', '1',
            '--model', str(model), '--data', str(data),
            '--imgsz', str(args.imgsz), '--device', device,
            '--calib-split', args.calib_split,
            '--calib-fraction', str(args.calib_fraction),
            '--power-seconds', '0']
    try:
        proc = subprocess.run(argv, capture_output=True, text=True,
                              cwd=str(out_dir), timeout=args.timeout)
    except subprocess.TimeoutExpired:
        raise SystemExit(
            f'smoke test timed out after {args.timeout}s on the one pair that needs '
            f'no export. Something is wrong with the model, the data yaml or the '
            f'device before the sweep has measured anything.')
    rows = [json.loads(l[len(ROW_MARKER):]) for l in proc.stdout.splitlines()
            if l.startswith(ROW_MARKER)]
    (out_dir / 'smoke.log').write_text(proc.stdout + proc.stderr, encoding='utf-8')
    if not rows or '✅' not in str(rows[0].get('Status❔', '')):
        reason = (rows[0].get('error') if rows else
                  f'worker exited {proc.returncode} with no row')
        raise SystemExit(
            f'smoke test failed: {reason}\n'
            f'Full output in {out_dir / "smoke.log"}. The sweep would have spent '
            f'hours reaching the same failure. Fix it, or pass --no-smoke.')
    row = rows[0]
    print(f'  ok: {row.get("Inference time (ms/im)")} ms/im, '
          f'mAP50-95 {row.get("metrics/mAP50-95(B)")}, '
          f'{row.get("Size (MB)")} MB -- pipeline works, starting the sweep',
          flush=True)


# -------------------------------------------------------------------------- resume


def resume_path(log_path):
    """Where the in-progress sweep is checkpointed, beside its log."""
    return log_path.with_name(log_path.stem + '.partial.jsonl')


def resume_signature(args, model):
    """Everything that must match for a partial sweep to be safe to continue.

    A resume that silently accepts different weights, a different split or a
    different image size would merge two experiments into one table, which is a
    worse failure than losing the partial run: the merged rows would be
    individually valid and collectively meaningless. So the signature covers
    every input that changes what a row means, and a mismatch archives the
    partial instead of continuing it.

    `--repeat` is in here too. Repeats now share one export, so a pair measured
    three times and a pair measured once are not the same measurement and their
    `n` columns should not be pooled.
    """
    return {
        'model_md5': model_md5(model),
        'imgsz': args.imgsz,
        'split': args.split,
        'calib_split': args.calib_split,
        'calib_fraction': args.calib_fraction,
        'device': args.device,
        'precisions': sorted(args.precisions),
        'repeat': args.repeat,
        'power_seconds': args.power_seconds,
        'formats': sorted(args.formats),
        'skip': sorted(args.skip),
    }


def resume_state(args, log_path, model):
    """(pairs already measured, their rows) from a previous interrupted sweep.

    Resume is on by default. A full sweep is hours, an export can wedge, and a
    board can be power-cycled out from under it; before this, any of those threw
    away every pair that had already been measured. `--no-resume` restores the
    old behaviour, and the partial file is deleted once a sweep finishes, so a
    completed run never resumes into the next one.
    """
    path = resume_path(log_path)
    want = resume_signature(args, model)
    if not args.resume:
        if path.exists():
            moved = _archive(path)
            print(f'--no-resume: previous partial sweep archived to {moved}')
        return set(), []
    if not path.exists():
        return set(), []

    try:
        lines = [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
        head, rows = lines[0]['__resume__'], lines[1:]
    except Exception as e:
        print(f'partial sweep at {path} is unreadable ({type(e).__name__}); starting fresh')
        _archive(path)
        return set(), []

    differs = [k for k, v in want.items() if head.get(k) != v]
    if differs:
        moved = _archive(path)
        print(f'partial sweep at {path} does not match this run ({", ".join(differs)} '
              f'differ); archived to {moved} and starting fresh')
        return set(), []

    by_pair = {}
    for r in rows:
        by_pair.setdefault((r.get('format_arg'), r.get('precision_requested')), []).append(r)
    # A pair that failed is `done` unless --retry-failed asks for another attempt.
    # That is the same bargain the old cross-repeat `dead` set struck: a format
    # this board cannot run fails identically every time, and re-attempting it on
    # resume would make an interrupted sweep slower than a fresh one.
    done, keep = set(), []
    for key, members in by_pair.items():
        failed = all('✅' not in str(m.get('Status❔', '')) for m in members)
        if failed and args.retry_failed:
            continue
        done.add(key)
        keep.extend(members)
    retried = len(by_pair) - len(done)
    if retried:
        # Rewrite the checkpoint without the attempts being retried. Left in
        # place, a second interruption would resume a file holding both the old
        # failure and the new measurement for one pair, and the report would
        # carry a stale ❌ row beside the ✅ that replaced it.
        with path.open('w', encoding='utf-8') as fh:
            fh.write(json.dumps({'__resume__': want}) + '\n')
            for r in keep:
                fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'resuming: {len(done)} pair(s) already measured in {path}'
          + (f', {retried} failed pair(s) will be retried' if retried else ''))
    return done, keep


def checkpoint(args, log_path, rows):
    """Append one finished pair's rows to the partial file, header first.

    Written after every pair rather than at the end, because the whole point is
    to survive the interruption that never reaches the end.
    """
    if not args.resume or not rows:
        return
    path = resume_path(log_path)
    with path.open('a', encoding='utf-8') as fh:
        if path.stat().st_size == 0:
            fh.write(json.dumps({'__resume__': resume_signature(args, args.model)}) + '\n')
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')


# --------------------------------------------------------------------------- sweep


def run(args, model, data, table, providers, log_path):
    """Run every valid (format, precision) pair once, in shuffled order.

    Returns one raw row per pair per repeat. The repeats happen inside the worker
    on a single export (see revalidate), so this loop launches one process per
    pair and `pass_index` records that pair's position in the sweep -- the
    position-in-sweep effect that produced the archived Pi INT8 column stays
    measurable rather than being mistaken for a result.
    """
    wanted = list(args.formats) if args.formats else list(table)
    pairs = []
    for arg in wanted:
        entry = table[arg]
        if arg in args.skip:
            print(f'  skip {entry["name"]}: --skip', flush=True)
            continue
        # A format that declares neither CPU nor GPU inference fails the same
        # capability assert on either device, so every pass it is offered buys a
        # full Ultralytics import and a row that was never obtainable.
        if not runnable(entry):
            print(f'  skip {entry["name"]}: declares no CPU or GPU inference, so '
                  f'benchmark() cannot run it on any device', flush=True)
            continue
        for bits in args.precisions:
            if args.precision_filter and not precision_supported(entry, bits):
                why = ('the exporter does not list it as a '
                       f'{label(bits)} format' if quantize_format_sets() is not None
                       else f'format declares {entry["valid_args"] or "no export arguments"}')
                print(f'  skip {entry["name"]} {label(bits)}: {why}', flush=True)
                continue
            pairs.append((arg, bits))

    # A requested precision that survived for NO format is a read failure, not a
    # capability gap: TensorRT, ONNX and OpenVINO all declare `half`, and TensorRT,
    # ONNX, OpenVINO and MNN all declare `int8`, on every release this script
    # supports. If none of them did, `valid_args` came back wrong and the sweep is
    # about to produce an FP32-only table under a three-precision heading, which is
    # what the withdrawn sweeps did. Say so and stop, rather than filling result/
    # with rows whose defect is invisible in the output.
    if args.precision_filter and not args.formats:
        for bits in args.precisions:
            if bits != 32 and not any(b == bits for _, b in pairs):
                sets = quantize_format_sets()
                if sets is not None:
                    read = (f'the exporter\'s {label(bits)} format set came back as '
                            f'{sorted(sets[bits]) or "empty"}')
                else:
                    declared = sorted({a for e in table.values()
                                       for a in e['valid_args']})
                    read = (f'the arguments read back were '
                            f'{declared or "empty for every format"}')
                raise SystemExit(
                    f'--precisions asked for {label(bits)} but not one of '
                    f'{len(table)} formats supports it. This is a read failure, not '
                    f'a capability gap: TensorRT, ONNX and OpenVINO support FP16, '
                    f'and those three plus MNN support INT8, on every release this '
                    f'script handles. Here {read}. Fix export_table() / '
                    f'precision_supported() -- note that 8.4.x moved the authority '
                    f'from each format\'s valid_args to the exporter\'s '
                    f'FP16_FORMATS and INT8_FORMATS sets -- or pass '
                    f'--no-precision-filter to sweep anyway and rely on the artifact '
                    f'hash to catch a flag that did nothing.')

    # One shuffle over pairs, not one per repeat: repeats now happen inside the
    # worker on a single export (see revalidate), so there is one process per pair
    # and `pass_index` is that pair's position in the sweep. The shuffle still
    # exists for the reason it always did -- it keeps position-in-sweep from being
    # read as a quantization result, which is what put the archived Pi INT8 column
    # 30 to 55 percent ahead of a byte-identical FP32 artifact.
    order = list(pairs)
    random.Random(args.seed).shuffle(order)

    done, resumed = resume_state(args, log_path, model)
    if resumed:
        order = [(a, b) for a, b in order if (a, label(b)) not in done]

    total = len(order)
    print(f'\n{total} pair(s) x {args.repeat} repeat(s), one export each '
          f'= {total} worker run(s)', flush=True)

    # Continue the numbering the interrupted sweep stopped at rather than
    # restarting at 1. `pass_index` is a position in the sweep, and two pairs
    # sharing position 1 would make the drift it exists to expose unreadable.
    rows = list(resumed)
    index = max((r.get('pass_index') or 0 for r in rows), default=0)
    first = index
    log = log_path.open('a' if resumed else 'w', encoding='utf-8')
    try:
        for arg, bits in order:
            entry = table[arg]
            index += 1
            device = worker_device(entry, args.device)
            head = f'[{index - first}/{total}] {entry["name"]} {label(bits)}'
            print(f'\n=== {head} | imgsz={args.imgsz} | device={device} '
                  f'| split={args.split} | x{args.repeat} ===', flush=True)
            log.write(f'\n===== {head} (device={device}) =====\n')
            started = time.time()
            argv = [sys.executable, str(Path(__file__).resolve()),
                    '--worker-format', arg, '--worker-precision', str(bits),
                    '--worker-repeat', str(args.repeat),
                    '--model', str(model), '--data', str(data),
                    '--imgsz', str(args.imgsz), '--device', device,
                    '--calib-split', args.calib_split,
                    '--calib-fraction', str(args.calib_fraction),
                    '--power-seconds', str(args.power_seconds)]
            timed_out = False
            try:
                proc = subprocess.run(argv, capture_output=True, text=True,
                                      cwd=str(log_path.parent),
                                      timeout=args.timeout)
                stdout, stderr, code = proc.stdout, proc.stderr, proc.returncode
            except subprocess.TimeoutExpired as e:
                # Without this a TensorRT INT8 build that wedges takes the whole
                # sweep with it, hours after the operator stopped watching.
                # TimeoutExpired carries bytes even when run() was given text=True,
                # so what the worker had printed before the kill has to be decoded
                # here or the handler dies on the pass it was meant to rescue.
                timed_out = True
                def _text(raw):
                    if isinstance(raw, bytes):
                        return raw.decode('utf-8', 'replace')
                    return raw or ''
                stdout = _text(e.stdout)
                stderr = _text(e.stderr) + f'\nTIMEOUT after {args.timeout}s\n'
                code = None
            log.write(stdout)
            log.write(stderr)
            log.flush()

            # Every marker line, not the last one: the worker now prints one row
            # per repeat. Taking only the last would silently report a three-repeat
            # pair as a single measurement.
            found = [json.loads(line[len(ROW_MARKER):]) for line in stdout.splitlines()
                     if line.startswith(ROW_MARKER)]
            if not found:
                # No marker means the worker died before it could report, which
                # is the segfault case the old in-process sweep could not survive.
                reason = (f'worker timed out after {args.timeout}s' if timed_out
                          else f'worker exited {code} with no row')
                found = [{'Format': entry['name'], 'Status❔': '❌',
                          'precision_requested': label(bits), 'precision_applied': '',
                          'artifact_sha': '', 'error': reason, 'repeat': 1}]
            wall = round(time.time() - started, 1)
            produced = []
            for row in found:
                if row.get('schema_error'):
                    # Every status and latency downstream keys off benchmark()'s exact
                    # column names, so a renamed column empties the table instead of
                    # raising. Stop while that is still visible.
                    raise SystemExit(row['schema_error'])
                row.update({
                    'format_arg': arg,
                    'repeat': row.get('repeat', 1),
                    'pass_index': index,
                    'device_requested': args.device,
                    'device': device,
                    'backend_device': backend_device(arg, device, providers),
                    'imgsz': args.imgsz,
                    'split': args.split,
                    # Wall time is the whole worker -- one export plus every
                    # repeat -- so it is recorded once, on the pass that paid for
                    # the export, and left empty on the repeats that did not.
                    'wall_s': wall if row.get('repeat') == 1 else '',
                })
                status = str(row.get('Status❔', ''))
                extra = (f' | {row["sustained_fps"]} FPS end-to-end'
                         if row.get('sustained_fps') else '')
                extra += (f' | {row["power_w_mean"]} W'
                          if row.get('power_w_mean') else '')
                print(f'  rep {row.get("repeat", 1)} {status} '
                      f'{row.get("Inference time (ms/im)", "-")} ms/im{extra}',
                      flush=True)
                if row.get('error'):
                    print(f'  reason: {row["error"][:160]}', flush=True)
                produced.append(row)
            print(f'  pair done in {wall}s', flush=True)
            rows.extend(produced)
            checkpoint(args, log_path, produced)
    finally:
        log.close()
    return rows


def mark_ineffective(rows):
    """Flag every row whose artifact is byte-identical to that format's FP32 export.

    A flag the exporter accepted but that changed no bytes produced no model, so
    the row is a repeat measurement of FP32 under a different name. Those rows
    stay under `runs` in the JSON, because the evidence matters, and are kept out
    of the summary the paper reads. Returns the suppressed (format, precision)
    pairs so the caller can report them and exit non-zero.
    """
    baseline = {}
    for r in rows:
        if r.get('precision_requested') == 'FP32' and r.get('artifact_sha'):
            baseline.setdefault(r.get('format_arg'), r['artifact_sha'])
    suppressed = set()
    for r in rows:
        requested = r.get('precision_requested')
        if '✅' not in str(r.get('Status❔', '')):
            r['precision_effective'] = '-'
            continue
        sha, ref = r.get('artifact_sha'), baseline.get(r.get('format_arg'))
        same = bool(sha) and sha == ref and requested != 'FP32'
        if same:
            r['precision_effective'] = 'no'
        elif requested == 'FP32':
            r['precision_effective'] = '-'
        else:
            # No FP32 artifact for this format means there is nothing to compare
            # against, so 'yes' would be an assertion rather than a finding. Says
            # so instead, matching the `FP16?` the same absence produces below.
            r['precision_effective'] = 'yes' if ref else '?'
        if same:
            # The builder log, where there is one, outranks the request.
            r['precision_applied'] = r.get('precision_applied') or 'FP32'
            suppressed.add((r.get('Format'), requested))
        elif not r.get('precision_applied'):
            # Only TensorRT states its precision in the build log. For every other
            # format the evidence is the artifact itself: a different hash from the
            # FP32 export means the flag reached the exporter and changed the model.
            # Without either kind of evidence the cell says so rather than echoing
            # the request, which is the mistake that produced the archived table.
            evidence = bool(sha) and bool(ref) and sha != ref
            r['precision_applied'] = requested if (evidence or requested == 'FP32') \
                else f'{requested}?'
    return sorted(suppressed)


def aggregate(rows):
    """Median, min and max latency per (format, precision), excluding dead rows.

    A single measurement from this harness is not a result: the archived NX
    returned a 3.8x spread on one backend for an unchanged model. The paper
    quotes the median and the table carries the range beside it.
    """
    groups = {}
    for r in rows:
        if '✅' not in str(r.get('Status❔', '')):
            continue
        if r.get('precision_effective') == 'no':
            continue
        key = (r.get('Format'), r.get('precision_requested'))
        groups.setdefault(key, []).append(r)

    out = []
    for (fmt, prec), members in groups.items():
        times = [float(m['Inference time (ms/im)']) for m in members
                 if _isnum(m.get('Inference time (ms/im)'))]
        # Exactly the mAP50-95 column. A prefix match would silently take the
        # median across two different metrics the day benchmark() reports more
        # than one `metrics/` field.
        maps = [float(m[k]) for m in members for k in m
                if k.startswith('metrics/mAP50-95') and _isnum(m[k])]
        if not times:
            continue
        median = statistics.median(times)
        first = members[0]
        cell = {
            'Format': fmt,
            'precision': prec,
            'precision_applied': first.get('precision_applied', ''),
            'backend_device': first.get('backend_device', ''),
            'Size (MB)': first.get('Size (MB)', ''),
            'mAP50-95': round(statistics.median(maps), 4) if maps else '',
            'ms_median': round(median, 2),
            'ms_min': round(min(times), 2),
            'ms_max': round(max(times), 2),
            'spread_x': round(max(times) / min(times), 2) if min(times) else '',
            'FPS_median': round(1000 / median, 2) if median else '',
            'n': len(times),
        }
        # Deployability, as opposed to backend comparison: end-to-end throughput
        # with preprocessing and NMS included, what the board draws while doing it,
        # and what it costs per frame. FPS_median above is the reciprocal of
        # inference-only latency and is always the more flattering of the two.
        for key, digits in (('sustained_fps', 2), ('power_w_mean', 2),
                            ('mj_per_frame', 1), ('rss_mb', 1), ('peak_rss_mb', 1)):
            values = [float(m[key]) for m in members if _isnum(m.get(key))]
            cell[key] = round(statistics.median(values), digits) if values else ''
        out.append(cell)
    order = {'FP32': 0, 'FP16': 1, 'INT8': 2}
    out.sort(key=lambda r: (r['ms_median'], order.get(r['precision'], 9)))
    return out


def _isnum(value):
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _max_temp(state):
    """Hottest thermal zone in a device_state dict, as a float, or None."""
    hottest = None
    for part in (state.get('thermal') or '').split(';'):
        try:
            value = float(part.strip().rsplit(' ', 1)[-1].rstrip('C'))
        except ValueError:
            continue
        hottest = value if hottest is None else max(hottest, value)
    return hottest


def sweep_warnings(before, after, rows, args):
    """(warnings, blocking) for conditions that make the rows less comparable.

    The archived Pi sweep ended at `pi_throttled 0xe0000` and 80C from a 47C
    start, and the archived Orin NX ran the whole sweep with its GPU at 306 of
    918 MHz. Both facts were sitting in the report as ordinary table cells that
    nobody had a reason to read. A condition that invalidates the comparison
    should cost the operator an exit code, the way a suppressed precision does.
    """
    warnings, blocking = [], False
    throttled = after.get('pi_throttled')
    if throttled and throttled.strip() not in {'0x0', '0'}:
        warnings.append(
            f'The Pi firmware capped the clock during this sweep '
            f'(`get_throttled={throttled}`, was {before.get("pi_throttled", "?")}). '
            f'Rows measured before and after that point are not comparable. Add '
            f'cooling and re-run.')
        blocking = True
    for key, what in (('gpu_locked', 'GPU'), ('cpu_locked', 'CPU')):
        if before.get(key, 'yes').startswith('no'):
            warnings.append(
                f'{what} clocks were not locked at the start of the sweep '
                f'({key}={before[key]}). DVFS ramp is then part of every '
                f'measurement; run `sudo jetson_clocks` first, or the '
                f'`performance` governor on a Pi.')
            blocking = True
    hot_before, hot_after = _max_temp(before), _max_temp(after)
    if hot_before is not None and hot_after is not None and hot_after - hot_before > 15:
        warnings.append(
            f'The board heated {hot_after - hot_before:.1f}C during the sweep '
            f'({hot_before:.1f}C to {hot_after:.1f}C). Shuffling makes that '
            f'measurable through `pass_index`; it does not correct it.')
    if 32 not in args.precisions:
        warnings.append(
            'FP32 was not benchmarked, so there is no baseline artifact to hash a '
            'quantized export against. Every non-TensorRT precision in this report '
            'is recorded as unverified (`FP16?` / `INT8?`).')
    unverified = sorted({r.get('Format') for r in rows
                         if str(r.get('precision_applied', '')).endswith('?')})
    if unverified:
        warnings.append(
            f'Precision could not be verified for {", ".join(unverified)}: no '
            f'builder log states it and the artifact hash gave no evidence either '
            f'way. Those cells read `FP16?` / `INT8?` and are claims about the flag '
            f'that was passed, not about the model that was built.')
    if args.power_seconds and not any(r.get('power_w_mean') for r in rows):
        warnings.append(
            'No power figure: this board exposes no INA rail under /sys, so '
            '`power_w_mean` and `mj_per_frame` are empty. A Raspberry Pi needs an '
            'external meter for this number.')
    # Keyed on the (format, precision) PAIR, not the format. Keyed on the format,
    # the 2026-09-18 Orin NX report announced that TensorRT and TensorFlow
    # SavedModel "produced no usable row" while both sat in its results table with
    # three good FP32 rows each -- and the thing that had actually failed, TensorRT
    # FP16 and INT8, was not nameable in the sentence at all.
    good = {(r.get('Format'), r.get('precision_requested')) for r in rows
            if '✅' in str(r.get('Status❔', ''))}
    failed = sorted({f'{r.get("Format")} {r.get("precision_requested")}' for r in rows
                     if '✅' not in str(r.get('Status❔', ''))
                     and (r.get('Format'), r.get('precision_requested')) not in good})
    if failed:
        warnings.append(
            f'{len(failed)} format/precision pair(s) produced no usable row: '
            f'{", ".join(failed)}. Each row carries its own `error`; most are pairs '
            f'this board cannot run rather than defects in the export.')
    return warnings, blocking


# ------------------------------------------------------------------------- outputs


def _archive(path):
    """Move an existing result out of the way instead of overwriting it.

    The filename is the board, so a second run on the same device lands on the same
    files, which is the point, one stem per device. But a full export sweep on a Pi is
    tens of minutes and can be interrupted, so the previous report is worth more than
    the tidiness of not having an archive/ directory. Named by the file's own mtime, not by
    now(), so the copy is stamped when it was PRODUCED.
    """
    if not path.exists():
        return None
    stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime('%Y%m%d-%H%M%S')
    dest = path.parent / 'archive' / f'{path.stem}-{stamp}{path.suffix}'
    dest.parent.mkdir(parents=True, exist_ok=True)
    path.replace(dest)
    return dest


def model_md5(path):
    """md5 of the checkpoint, so a results file can be tied to exact weights."""
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _table(rows, fields):
    """Markdown table body for a list of dicts."""
    out = ['| ' + ' | '.join(fields) + ' |', '|' + '---|' * len(fields)]
    for r in rows:
        out.append('| ' + ' | '.join(str(r.get(k, '')).replace('|', r'\|')
                                     for k in fields) + ' |')
    return out


def write_outputs(raw, summary, suppressed, warnings, out_dir, board, model, data,
                  args, slug, before, after, stack, providers):
    """One JSON source of record and one Markdown report per board.

    JSON carries everything, including the per-pass rows the Markdown has no room
    for, so a later question about dispersion or pass order does not need the
    sweep re-run. Markdown is the same content laid out to be read.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        'board': board,
        'slug': slug,
        'date': datetime.now().isoformat(timespec='seconds'),
        'platform': platform.platform(),
        'machine': platform.machine(),
        'model': str(model),
        # Computed from the file, not copied from a note: a checkpoint that was
        # swapped without anyone saying so is otherwise indistinguishable here, and
        # latency numbers attributed to the wrong weights are worse than none.
        'model_md5': model_md5(model),
        'data': str(data),
        'settings': {
            'imgsz': args.imgsz,
            'split': args.split,
            'calibration_split': args.calib_split,
            'calibration_fraction': args.calib_fraction,
            'repeat': args.repeat,
            'seed': args.seed,
            'warmup_seconds': args.warmup_seconds,
            'power_seconds': args.power_seconds,
            'timeout_s': args.timeout,
            'device_requested': args.device,
            'precisions': [label(b) for b in args.precisions],
            'formats': list(args.formats) or 'all',
            'skipped': list(args.skip),
            'retry_failed': args.retry_failed,
            'precision_filter': args.precision_filter,
            # A reader comparing two reports needs to know whether the repeats
            # behind `spread_x` shared an export or each built their own.
            'exports_per_pair': 1,
            'repeats_share_export': True,
            'preflight': args.preflight,
            'smoke': args.smoke,
            'resume': args.resume,
        },
        'device_state': {'before': before, 'after': after},
        'software': stack,
        'onnx_providers': providers or [],
        'suppressed': [{'format': f, 'precision': p} for f, p in suppressed],
        'warnings': warnings,
        'summary': summary,
        'runs': raw,
    }
    json_path = out_dir / f'{slug}.json'
    archived = _archive(json_path)
    json_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n',
                         encoding='utf-8')

    md = [
        f'# Benchmark — {board}',
        '',
        f'- Date: {record["date"]}',
        f'- Board: {board}',
        f'- Platform: {record["platform"]} / {record["machine"]}',
        f'- Model: {model}',
        f'- Model md5: {record["model_md5"]}',
        f'- Data: {data}',
        f'- imgsz: {args.imgsz} | split: {args.split} | repeats: {args.repeat} '
        f'| seed: {args.seed} | warmup: {args.warmup_seconds}s',
        f'- Device requested: {args.device}',
        f'- Source of record: `{json_path.name}`',
        '',
    ]
    if warnings:
        md += ['## Warnings', '',
               'Conditions that make these rows less comparable than the table '
               'implies. Read them before quoting a number.', '']
        md += [f'- {w}' for w in warnings]
        md += ['']
    md += [
        '## Board state',
        '',
        'Recorded because the archived 2026-08-24 sweep could not be interpreted '
        'without it. Latency here is only comparable across boards that ran in the '
        'same power mode with settled clocks.',
        '',
    ]
    keys = list(dict.fromkeys(list(before) + list(after)))
    md += _table([{'field': k, 'before sweep': before.get(k, ''),
                   'after sweep': after.get(k, '')} for k in keys],
                 ['field', 'before sweep', 'after sweep'])
    md += ['', '## Software stack', '']
    md += _table([{'component': k, 'version': v} for k, v in stack.items()],
                 ['component', 'version'])
    if providers:
        md += ['', f'onnxruntime providers: {", ".join(providers)}']
    md += ['',
           f'INT8 calibration images came from the `{args.calib_split}` split '
           f'(fraction {args.calib_fraction}); mAP is '
           f'scored on `{args.split}`. Those are deliberately different sets: '
           'calibrating on the split being scored would quantize the model against '
           'the images used to judge it.', '',
           '`ms_median` and `FPS_median` are model inference only, which is the '
           'figure to compare backends with. `sustained_fps` is the same export '
           'driven end to end through predict() over real frames, preprocessing and '
           'NMS included, which is the figure a real-time claim rests on. '
           '`power_w_mean` and `mj_per_frame` are board draw measured during that '
           'loop, and are absent on boards with no power rail.', '',
           "The mAP column is benchmark()'s own validation at batch=1 conf=0.001, "
           'which runs slightly under a full test evaluation for every format, '
           'PyTorch included. Compare formats against each other and against the '
           'PyTorch row here.',
           '',
           'Inference time is model inference only: pre/postprocessing excluded. '
           '`backend_device` is where the row actually ran, which is not always the '
           'device that was requested.', '',
           f'Each pair was exported once and then measured {args.repeat} time'
           f'{"s" if args.repeat != 1 else ""} on that one artifact, because what '
           f'this table is for is inference and the builder is not part of it. '
           f'`ms_min`, `ms_max` and `spread_x` therefore describe inference variance '
           f'on a fixed export; they do not carry export-to-export variance, and a '
           f'report that re-exported per repeat is not directly comparable on those '
           f'three columns. `settings.repeats_share_export` in the JSON says which '
           f'protocol produced a given file.', '',
           '## Results (median of '
           f'{args.repeat} repeat{"s" if args.repeat != 1 else ""})', '']
    md += _table(summary, ['Format', 'precision', 'precision_applied', 'backend_device',
                           'Size (MB)', 'mAP50-95', 'ms_median', 'ms_min', 'ms_max',
                           'spread_x', 'FPS_median', 'sustained_fps', 'power_w_mean',
                           'mj_per_frame', 'rss_mb', 'peak_rss_mb', 'n'])
    if suppressed:
        md += ['', '## Suppressed rows', '',
               'These pairs exported an artifact byte-identical to their FP32 export, '
               'so the precision flag changed nothing and the row would have been the '
               'FP32 measurement under another label. They are kept under `runs` in '
               f'`{json_path.name}` and excluded from the table above.', '']
        md += _table([{'Format': f, 'precision': p} for f, p in suppressed],
                     ['Format', 'precision'])
    md_path = out_dir / f'{slug}.md'
    _archive(md_path)
    md_path.write_text('\n'.join(md) + '\n', encoding='utf-8')
    return json_path, md_path, archived


# ----------------------------------------------------------------------------- cli


def main():
    ap = argparse.ArgumentParser(
        description='Benchmark export formats on a Pi / Jetson for the paper.')
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--data', default=DEFAULT_DATA)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--device', default=None,
                    help='default: cuda:0 on Jetson, cpu elsewhere')
    ap.add_argument('--precisions', nargs='+', type=int, default=[32, 16, 8],
                    choices=[32, 16, 8])
    ap.add_argument('--formats', nargs='+', default=[], metavar='FMT',
                    help='formats to benchmark (e.g. engine onnx ncnn); default: all '
                         'that this board can run')
    ap.add_argument('--format', dest='formats', nargs='+', help=argparse.SUPPRESS)
    ap.add_argument('--skip', nargs='+', default=[], metavar='FMT',
                    help='formats to leave out of an otherwise full sweep')
    ap.add_argument('--split', default='test', choices=['test', 'val'],
                    help='split to score mAP on; default test, the held-out set the '
                         'paper reports (best.pt was SELECTED on val)')
    ap.add_argument('--calib-split', default='train', choices=['train', 'val', 'test'],
                    help='split INT8 calibration images come from; default train. It '
                         'must not be --split: calibrating on the split being scored '
                         'quantizes the model against the images used to judge it')
    ap.add_argument('--calib-fraction', type=float, default=1.0,
                    help='fraction of the calibration split to use; default all 977 '
                         'train images. Lower it to shorten an INT8 sweep on a Pi, '
                         'bearing in mind Ultralytics wants >300 images and takes the '
                         'first N of a sorted list rather than a random sample')
    ap.add_argument('--out', default='result',
                    help='output dir; files are named after the detected board')
    ap.add_argument('--repeat', type=int, default=3,
                    help='timed passes per (format, precision); the table reports the '
                         'median. One pass cannot separate a result from noise. The '
                         'pair is exported ONCE and validated this many times on that '
                         'artifact: the repeats measure inference, not the builder.')
    ap.add_argument('--seed', type=int, default=0,
                    help='seed for the shuffle of pair order')
    ap.add_argument('--warmup-seconds', type=int, default=30,
                    help='run the checkpoint this long before timing, so the clock '
                         'ramp does not land on whichever format went first')
    ap.add_argument('--power-seconds', type=int, default=10,
                    help='per pass, drive the export end to end for this long to '
                         'measure sustained FPS, board watts and resident memory; '
                         '0 disables it')
    ap.add_argument('--timeout', type=int, default=1800,
                    help='seconds before a single pass is killed; an INT8 TensorRT '
                         'build that wedges would otherwise take the sweep with it')
    ap.add_argument('--no-resume', dest='resume', action='store_false',
                    help='start the sweep from scratch instead of continuing the '
                         'partial run beside the log. Resume is on by default; the '
                         'partial file is deleted when a sweep completes, and is '
                         'archived rather than reused when the model, split, imgsz, '
                         'device, precisions or repeat count differ')
    ap.add_argument('--no-preflight', dest='preflight', action='store_false',
                    help='skip the package and environment checks. They cost seconds '
                         'and catch the two failures that cost the 2026-09-18 Orin NX '
                         'sweep its TensorRT and ONNX rows')
    ap.add_argument('--no-smoke', dest='smoke', action='store_false',
                    help='skip the smoke pass. It runs one cheap pair end to end '
                         'before the sweep commits hours to the full pair list')
    ap.add_argument('--retry-failed', action='store_true',
                    help='on resume, attempt pairs that failed in the interrupted '
                         'sweep again instead of carrying their failure forward')
    ap.add_argument('--require-power-mode', default='',
                    help='abort unless `nvpmodel -q` reports this mode; the one check '
                         'that would have caught the archived Orin NX run')
    ap.add_argument('--require-locked-clocks', action='store_true',
                    help='abort unless min == max frequency on CPU and GPU. MAXN with '
                         'unlocked clocks is what the archived Orin NX actually ran: '
                         'the right power mode and a GPU sitting at 306 of 918 MHz')
    ap.add_argument('--no-precision-filter', dest='precision_filter',
                    action='store_false',
                    help='benchmark a precision even when the format does not declare '
                         'it in valid_args; for reproducing the archived behaviour')
    ap.add_argument('--worker-format', default='', help=argparse.SUPPRESS)
    ap.add_argument('--worker-precision', type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument('--worker-repeat', type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument('--worker-warmup', action='store_true', help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.calib_split == args.split:
        raise SystemExit(
            f'--calib-split {args.calib_split} is the same split as --split '
            f'{args.split}. INT8 would then be calibrated on the images its mAP is '
            f'scored on, and the quantized rows would flatter themselves.')

    args.model, args.data = resolve(args.model), resolve(args.data)
    if not Path(args.model).is_file():
        raise SystemExit(f'model not found: {args.model}')
    if not Path(args.data).is_file():
        raise SystemExit(f'data yaml not found: {args.data}')

    if args.worker_warmup:
        # Warmup runs as its own process so the parent never initialises CUDA: a
        # context alive in the parent for the whole sweep competes for memory with
        # every TensorRT build that follows on an 8 GB Nano.
        return warmup(args.model, args.imgsz, args.device, args.warmup_seconds,
                      args.data)
    if args.worker_format:
        return worker(args)

    board = detect_board()
    slug = board_slug(board)
    # Jetson has CUDA; Pi does not. Guessing wrong wastes a long run, so the
    # default follows the detected board and can always be overridden.
    args.device = args.device or ('cuda:0' if slug.startswith(('orin', 'jetson')) else 'cpu')

    out_dir = resolve(args.out)
    eval_data = data_for_split(args.data, args.split, out_dir, slug)
    before = device_state()
    stack = software_stack()
    providers = onnx_providers()

    print(f'Board:   {board}  (slug: {slug})')
    print(f'Device:  {args.device}  (onnxruntime: {", ".join(providers or ["absent"])})')
    print(f'Power:   {before.get("power_mode", "unknown")} | GPU {before.get("gpu_mhz", "?")} MHz '
          f'| CPU {before.get("cpu_mhz", "?")} MHz | {before.get("thermal", "no thermal zones")}')
    print(f'Stack:   ultralytics {stack.get("ultralytics", "?")} | torch {stack.get("torch", "?")} '
          f'| tensorrt {stack.get("tensorrt", "absent")} | cuda {stack.get("cuda", "?")}')
    print(f'Output:  {out_dir}/{slug}.json')
    print(f'Model:   {args.model}')
    print(f'Split:   {args.split} (mAP) | INT8 calibration: {args.calib_split} '
          f'| repeats: {args.repeat} | seed: {args.seed}')
    print(f'Formats: {" ".join(args.formats) or "all"} | precisions: {args.precisions} '
          f'| timeout: {args.timeout}s | power window: {args.power_seconds}s')
    print(f'Guards:  preflight {"on" if args.preflight else "OFF"} | smoke '
          f'{"on" if args.smoke else "OFF"} | resume {"on" if args.resume else "OFF"} '
          f'| one export per pair, {args.repeat} timed repeat(s)')

    if args.require_power_mode:
        detected = (before.get('power_mode') or '').split(' (')[0]
        if detected.lower() != args.require_power_mode.lower():
            raise SystemExit(
                f'power mode is {detected or "unreadable"}, --require-power-mode asked '
                f'for {args.require_power_mode}. Set it with `sudo nvpmodel -m <id>` '
                f'and `sudo jetson_clocks`, then re-run. Refusing to produce a sweep '
                f'that cannot be compared with the other boards.')

    if args.require_locked_clocks:
        # The right power mode with unlocked clocks is exactly what the archived
        # Orin NX ran, so the power-mode check alone is not enough.
        loose = [f'{k}={before[k]}' for k in ('gpu_locked', 'cpu_locked')
                 if before.get(k, 'yes').startswith('no')]
        if loose:
            raise SystemExit(
                f'clocks are not locked ({", ".join(loose)}). Run `sudo jetson_clocks` '
                f'on a Jetson, or put the Pi on the `performance` governor, then '
                f're-run. DVFS ramp would otherwise be part of every row.')

    # Validated before the warmup, so a typo costs a second rather than a minute.
    table = export_table()
    unknown = [f for f in list(args.formats) + list(args.skip) if f not in table]
    if unknown:
        raise SystemExit(f'unknown format(s) {unknown}; known: {sorted(table)}')

    if args.preflight:
        run_preflight(args, table, stack)

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        smoke_test(args, args.model, eval_data, table, out_dir)

    if args.warmup_seconds:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker-warmup',
                        '--model', str(args.model), '--data', str(eval_data),
                        '--imgsz', str(args.imgsz), '--device', args.device,
                        '--warmup-seconds', str(args.warmup_seconds)],
                       cwd=str(out_dir))

    log_path = out_dir / f'{slug}.log'
    # A resume appends to the log it is continuing, so the archive only happens
    # when this sweep is actually starting over.
    if not (args.resume and resume_path(log_path).exists()):
        _archive(log_path)
    raw = run(args, args.model, eval_data, table, providers, log_path)
    if not raw:
        raise SystemExit('no results produced')

    suppressed = mark_ineffective(raw)
    summary = aggregate(raw)
    after = device_state()
    warnings, blocking = sweep_warnings(before, after, raw, args)
    json_path, md_path, archived = write_outputs(
        raw, summary, suppressed, warnings, out_dir, board, args.model, args.data,
        args, slug, before, after, stack, providers)

    # The sweep finished and its rows are in the JSON, so the checkpoint has done
    # its job. Leaving it would make the next run resume into a completed sweep.
    resume_path(log_path).unlink(missing_ok=True)

    if archived:
        print(f'\nprevious run archived to {archived}')
    ok = sum(1 for r in raw if '✅' in str(r.get('Status❔', '')))
    print(f'{len(raw)} row(s), {ok} successful, {len(summary)} reportable cell(s)')
    print(f'JSON: {json_path}')
    print(f'MD:   {md_path}')
    print(f'Log:  {log_path}')

    if warnings:
        print('\nWARNINGS (also in the report):')
        for line in warnings:
            print(f'  - {line}')

    if suppressed:
        print('\nSUPPRESSED: the precision flag changed no bytes for these pairs, so '
              'the row was the FP32 export relabelled:')
        for fmt, prec in suppressed:
            print(f'  {fmt} {prec}')
        print('They are under `runs` in the JSON and excluded from the summary. Do '
              'not quote '
              'them as precision results.')
    return 2 if (suppressed or blocking) else 0


if __name__ == '__main__':
    sys.exit(main() or 0)
