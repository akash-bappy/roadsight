#!/usr/bin/env python3
"""Benchmark export formats on the deployment device, for the paper's edge table.

Run this ON the target board, Raspberry Pi 5 or Jetson Orin Nano/NX, not on the
training machine. It validates every export format Ultralytics can build there
and writes one JSON record plus one Markdown report per run.

    python bench.py                                  # FP32 + FP16 + INT8
    python bench.py --precisions 32 8                # skip FP16
    python bench.py --format engine                  # one format only
    python bench.py --repeat 5 --warmup-seconds 60
    python bench.py --require-power-mode MAXN        # refuse a mis-configured board

THIS FOLDER IS WHAT YOU COPY TO THE BOARD
-----------------------------------------
    bench.py                    this script
    best.pt                     the tuned checkpoint, copied from run/tune/
    result/                     JSON + Markdown + build log, PER BOARD

best_hyperparameters.yaml is deliberately NOT here. What lr0 or mosaic the search
settled on cannot change an export's size or its latency, so it would be a file
nobody reads.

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
   so the whole INT8 column measured position in the sweep. Pairs are now
   shuffled per repeat and `pass_index` is recorded, so any residual drift is
   measurable instead of being read as a quantization result.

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

READING THE NUMBERS
-------------------
"Inference time (ms/im)" is model inference only: preprocessing and
postprocessing are excluded. That matters when comparing YOLO26 against the
others, since its NMS-free head means its postprocessing is about 0.1 ms where
the YOLO families spend 1.2 to 1.6 ms, and that difference does not appear in
this column. For an end-to-end latency claim, add the postprocess figure from
validation.

The `backend_device` column, not `device`, says where a row actually ran.
`--device cuda:0` is the device REQUESTED; ONNX without a CUDA execution
provider, and every TensorFlow, MNN, NCNN and OpenVINO build, run on the CPU
regardless. The archived table labelled those rows `cuda:0`, which invited the
reader to compare a CPU number against a TensorRT number as if both used the GPU.

WHAT THE mAP COLUMN IS
----------------------
NOT a full test evaluation. benchmark() validates at batch=1 conf=0.001 through
whichever head the export baked in, which on this checkpoint lands about 0.013
below tune.py's published test figure, for every format including PyTorch. So
compare formats against each other and against the PyTorch row in the same
report; a gap against the paper's accuracy table is that offset, not a
quantization loss.

Method reference: https://docs.ultralytics.com/modes/benchmark
"""

import argparse
import hashlib
import json
import platform
import random
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent      # codebase/bench, copied to the board whole
# The tuned checkpoint sits beside this script, so the default needs no repo layout.
DEFAULT_MODEL = 'best.pt'
# One level up, inside the checkout. Overridden with --data on a board that only has
# this folder plus an image tree.
DEFAULT_DATA = '../data/data.yaml'

# half= and int8= are booleans on benchmark(), so each precision is its own call.
PRECISIONS = {
    32: {},                    # baseline; no quantization flags
    16: {'half': True},
    8: {'int8': True},
}
# The `valid_args` entry a format must declare for the precision to reach the
# exporter at all. FP32 needs nothing, which is why it has no entry here.
PRECISION_ARG = {16: 'half', 8: 'int8'}

# The line onnx2engine() logs immediately before builder.build_serialized_network().
# It is the only place TensorRT states the precision it actually built, so it is the
# difference between a reported FP16 row and an observed one.
TRT_PRECISION_RE = re.compile(r'building (INT8|FP16|FP32) engine')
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
    """(current, max, governor) for the integrated GPU, in MHz, or Nones.

    Orin exposes the GPU as a devfreq node named after its bus address. Globbing
    for '*.gpu' keeps this working across Orin variants and JetPack releases
    rather than hardcoding 17000000.gpu.
    """
    for base in sorted(Path('/sys/class/devfreq').glob('*.gpu')):
        cur, mx = _read(base / 'cur_freq'), _read(base / 'max_freq')
        gov = _read(base / 'governor')
        if cur:
            return (int(cur) // 1_000_000, int(mx) // 1_000_000 if mx else None, gov)
    return None, None, None


def _cpu_state():
    """(online cores, min observed MHz, max observed MHz, governor).

    Reported per sweep phase because a board that drops cores or downclocks
    between the first and last format produces a table whose rows are not
    comparable with each other, let alone with another board's.
    """
    online = _read('/sys/devices/system/cpu/online')
    gov = _read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor')
    freqs = []
    for f in sorted(Path('/sys/devices/system/cpu').glob('cpu[0-9]*/cpufreq/scaling_cur_freq')):
        value = _read(f)
        if value:
            freqs.append(int(value) // 1000)
    return online, (min(freqs) if freqs else None), (max(freqs) if freqs else None), gov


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
    cur, mx, gov = _gpu_freq()
    if cur is not None:
        state['gpu_mhz'] = f'{cur} of {mx} max' if mx else str(cur)
        if gov:
            state['gpu_governor'] = gov
    online, lo, hi, cgov = _cpu_state()
    if online:
        state['cpu_online'] = online
    if hi is not None:
        state['cpu_mhz'] = f'{lo} to {hi}' if lo != hi else str(hi)
    if cgov:
        state['cpu_governor'] = cgov
    temps = _temps()
    if temps:
        state['thermal'] = temps
    # jetson_clocks needs root for --show on some releases; a permission error here
    # is itself worth recording, because it means nobody verified the clocks.
    clocks = _sh(['jetson_clocks', '--show'])
    if clocks:
        state['jetson_clocks'] = clocks.splitlines()[0][:120]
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
        try:
            return version(dist)
        except PackageNotFoundError:
            continue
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
        ('tensorrt', ('tensorrt', 'tensorrt-cu12', 'tensorrt_lean')),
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


# ------------------------------------------------------------------- format table


def export_table():
    """{format argument: {name, suffix, valid_args, cpu, gpu}} from Ultralytics.

    Read rather than hardcoded, because `valid_args` is the authority on which
    precisions a format can even receive, and it changes between releases.
    """
    from ultralytics.engine.exporter import export_formats
    formats = export_formats()
    table = {}
    for name, arg, suffix, cpu, gpu, valid_args, *_ in zip(*formats.values()):
        table[arg] = {'name': name, 'suffix': suffix, 'valid_args': list(valid_args),
                      'cpu': bool(cpu), 'gpu': bool(gpu)}
    return table


def precision_supported(entry, bits):
    """Can this format receive this precision flag at all?

    FP32 is always available. Anything else must appear in the format's own
    `valid_args`, otherwise Ultralytics drops the flag without a word and the
    resulting row is the FP32 model wearing another label. PyTorch declares no
    export arguments at all, so it is an FP32 reference row and nothing more.
    """
    return bits == 32 or PRECISION_ARG[bits] in entry['valid_args']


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
    """Where Ultralytics puts the export for a given suffix.

    Suffixes are either a real extension ('.engine') or a directory tag
    ('_ncnn_model'), so this cannot use with_suffix() alone.
    """
    return Path(str(Path(model).with_suffix('')) + suffix)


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


def warmup(model, imgsz, device, seconds):
    """Run the checkpoint until the board's clocks have finished ramping.

    Jetson's GPU governor scales on demand, and a batch=1 validation loop with
    Python preprocessing between inferences is bursty enough that the first
    format measured can be scored at a lower clock than the last. Burning a fixed
    interval first puts every format on the same side of that ramp.
    """
    from ultralytics import YOLO
    import numpy as np
    before = _gpu_freq()[0], _cpu_state()[2]
    net = YOLO(str(model))
    blank = np.zeros((imgsz, imgsz, 3), dtype='uint8')
    end, passes = time.time() + seconds, 0
    while time.time() < end:
        net.predict(blank, imgsz=imgsz, device=device, verbose=False)
        passes += 1
    after = _gpu_freq()[0], _cpu_state()[2]
    print(f'Warmup: {passes} passes in {seconds}s | GPU MHz {before[0]} -> {after[0]} '
          f'| CPU MHz {before[1]} -> {after[1]}', flush=True)


# -------------------------------------------------------------------------- worker


def worker(args):
    """Benchmark exactly one (format, precision) pair and print one JSON row.

    Runs as its own process, which is what lets the parent shuffle pair order
    without TensorFlow, MNN and PaddlePaddle contaminating each other's protobuf
    and thread pools, and what turns a segfaulting export into a failed row
    instead of a lost sweep.
    """
    import io
    import logging
    from ultralytics.utils import LOGGER
    from ultralytics.utils.benchmarks import benchmark

    bits = args.worker_precision
    table = export_table()
    entry = table[args.worker_format]

    # Tap the Ultralytics logger so the TensorRT builder's own precision line can
    # be read back. It is the only place the applied precision is stated, and a
    # reported precision that nobody observed is what put the archived table wrong.
    tap = io.StringIO()
    handler = logging.StreamHandler(tap)
    handler.setLevel(logging.INFO)
    LOGGER.addHandler(handler)
    row = {}
    try:
        df = benchmark(model=Path(args.model), data=str(args.data), imgsz=args.imgsz,
                       device=args.device, format=args.worker_format,
                       **PRECISIONS[bits])
        records = df.to_dicts()
        row = records[0] if records else {}
        row.pop(' ', None)          # per-call row number, meaningless once merged
    except Exception as e:
        row = {'Format': entry['name'], 'Status❔': '❌',
               'error': f'{type(e).__name__}: {e}'}
    finally:
        LOGGER.removeHandler(handler)

    applied = TRT_PRECISION_RE.search(tap.getvalue())
    row['precision_requested'] = label(bits)
    # For TensorRT the builder states what it built, so that is what gets recorded.
    # For everything else the artifact hash below is the only available evidence.
    row['precision_applied'] = applied.group(1) if applied else ''
    # Only hash an export this pass actually produced. A failed export leaves the
    # previous pass's file sitting there, and hashing that would report the older
    # precision as this one's evidence, which is the failure mode being fixed.
    status = str(row.get('Status❔', ''))
    row['artifact_sha'] = (digest(artifact_path(args.model, entry['suffix']))
                           if ('✅' in status or '❎' in status) else '')
    print(ROW_MARKER + json.dumps(row), flush=True)


# --------------------------------------------------------------------------- sweep


def run(args, model, data, table, providers, log_path):
    """Shuffle every valid (format, precision) pair over `--repeat` passes.

    Returns one raw row per pair per repeat. Order is randomised per repeat and
    `pass_index` is recorded, so the position-in-sweep effect that produced the
    archived Pi INT8 column can be measured rather than mistaken for a result.
    """
    wanted = [args.format] if args.format else list(table)
    pairs = []
    for arg in wanted:
        entry = table[arg]
        for bits in args.precisions:
            if args.precision_filter and not precision_supported(entry, bits):
                print(f'  skip {entry["name"]} {label(bits)}: format declares '
                      f'{entry["valid_args"] or "no export arguments"}', flush=True)
                continue
            pairs.append((arg, bits))

    rows, index = [], 0
    log = log_path.open('w', encoding='utf-8')
    try:
        for rep in range(args.repeat):
            order = list(pairs)
            random.Random(args.seed + rep).shuffle(order)
            for arg, bits in order:
                index += 1
                entry = table[arg]
                head = f'[{index}/{len(pairs) * args.repeat}] {entry["name"]} {label(bits)} rep {rep + 1}'
                print(f'\n=== {head} | imgsz={args.imgsz} | device={args.device} '
                      f'| split={args.split} ===', flush=True)
                log.write(f'\n===== {head} =====\n')
                started = time.time()
                proc = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()),
                     '--worker-format', arg, '--worker-precision', str(bits),
                     '--model', str(model), '--data', str(data),
                     '--imgsz', str(args.imgsz), '--device', args.device],
                    capture_output=True, text=True)
                log.write(proc.stdout)
                log.write(proc.stderr)
                log.flush()

                row = None
                for line in proc.stdout.splitlines():
                    if line.startswith(ROW_MARKER):
                        row = json.loads(line[len(ROW_MARKER):])
                if row is None:
                    # No marker means the worker died before it could report, which
                    # is the segfault case the old in-process sweep could not survive.
                    row = {'Format': entry['name'], 'Status❔': '❌',
                           'precision_requested': label(bits), 'precision_applied': '',
                           'artifact_sha': '',
                           'error': f'worker exited {proc.returncode} with no row'}
                row.update({
                    'format_arg': arg,
                    'repeat': rep + 1,
                    'pass_index': index,
                    'device': args.device,
                    'backend_device': backend_device(arg, args.device, providers),
                    'imgsz': args.imgsz,
                    'split': args.split,
                    'wall_s': round(time.time() - started, 1),
                })
                status = str(row.get('Status❔', ''))
                print(f'  {status} {row.get("Inference time (ms/im)", "-")} ms/im '
                      f'({row["wall_s"]}s)', flush=True)
                rows.append(row)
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
        r['precision_effective'] = 'no' if same else ('yes' if requested != 'FP32' else '-')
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
        maps = [float(m[k]) for m in members for k in m if k.startswith('metrics/')
                and _isnum(m[k])]
        if not times:
            continue
        median = statistics.median(times)
        first = members[0]
        out.append({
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
        })
    order = {'FP32': 0, 'FP16': 1, 'INT8': 2}
    out.sort(key=lambda r: (r['ms_median'], order.get(r['precision'], 9)))
    return out


def _isnum(value):
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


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


def write_outputs(raw, summary, suppressed, out_dir, board, model, data, args, slug,
                  before, after, stack, providers):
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
            'repeat': args.repeat,
            'seed': args.seed,
            'warmup_seconds': args.warmup_seconds,
            'device_requested': args.device,
            'precisions': [label(b) for b in args.precisions],
            'format': args.format or 'all',
            'precision_filter': args.precision_filter,
        },
        'device_state': {'before': before, 'after': after},
        'software': stack,
        'onnx_providers': providers or [],
        'suppressed': [{'format': f, 'precision': p} for f, p in suppressed],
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
           "The mAP column is benchmark()'s own validation at batch=1 conf=0.001, "
           'which runs slightly under a full test evaluation for every format, '
           'PyTorch included. Compare formats against each other and against the '
           'PyTorch row here.',
           '',
           'Inference time is model inference only: pre/postprocessing excluded. '
           '`backend_device` is where the row actually ran, which is not always the '
           'device that was requested.', '',
           '## Results (median of '
           f'{args.repeat} repeat{"s" if args.repeat != 1 else ""})', '']
    md += _table(summary, ['Format', 'precision', 'precision_applied', 'backend_device',
                           'Size (MB)', 'mAP50-95', 'ms_median', 'ms_min', 'ms_max',
                           'spread_x', 'FPS_median', 'n'])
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
    ap.add_argument('--format', default='',
                    help="single format (e.g. onnx, engine, ncnn); default: all")
    ap.add_argument('--split', default='test', choices=['test', 'val'],
                    help='split to score mAP on; default test, the held-out set the '
                         'paper reports (best.pt was SELECTED on val)')
    ap.add_argument('--out', default='result',
                    help='output dir; files are named after the detected board')
    ap.add_argument('--repeat', type=int, default=3,
                    help='timed passes per (format, precision); the table reports the '
                         'median. One pass cannot separate a result from noise.')
    ap.add_argument('--seed', type=int, default=0,
                    help='seed for the per-repeat shuffle of pair order')
    ap.add_argument('--warmup-seconds', type=int, default=30,
                    help='run the checkpoint this long before timing, so the clock '
                         'ramp does not land on whichever format went first')
    ap.add_argument('--require-power-mode', default='',
                    help='abort unless `nvpmodel -q` reports this mode; the one check '
                         'that would have caught the archived Orin NX run')
    ap.add_argument('--no-precision-filter', dest='precision_filter',
                    action='store_false',
                    help='benchmark a precision even when the format does not declare '
                         'it in valid_args; for reproducing the archived behaviour')
    ap.add_argument('--worker-format', default='', help=argparse.SUPPRESS)
    ap.add_argument('--worker-precision', type=int, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args()

    args.model, args.data = resolve(args.model), resolve(args.data)
    if not Path(args.model).is_file():
        raise SystemExit(f'model not found: {args.model}')
    if not Path(args.data).is_file():
        raise SystemExit(f'data yaml not found: {args.data}')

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
    print(f'Split:   {args.split} | repeats: {args.repeat} | seed: {args.seed}')
    print(f'Formats: {args.format or "all"} | precisions: {args.precisions}')

    if args.require_power_mode:
        detected = (before.get('power_mode') or '').split(' (')[0]
        if detected.lower() != args.require_power_mode.lower():
            raise SystemExit(
                f'power mode is {detected or "unreadable"}, --require-power-mode asked '
                f'for {args.require_power_mode}. Set it with `sudo nvpmodel -m <id>` '
                f'and `sudo jetson_clocks`, then re-run. Refusing to produce a sweep '
                f'that cannot be compared with the other boards.')

    if args.warmup_seconds:
        warmup(args.model, args.imgsz, args.device, args.warmup_seconds)

    table = export_table()
    if args.format and args.format not in table:
        raise SystemExit(f'unknown format {args.format!r}; known: {sorted(table)}')

    log_path = out_dir / f'{slug}.log'
    out_dir.mkdir(parents=True, exist_ok=True)
    _archive(log_path)
    raw = run(args, args.model, eval_data, table, providers, log_path)
    if not raw:
        raise SystemExit('no results produced')

    suppressed = mark_ineffective(raw)
    summary = aggregate(raw)
    after = device_state()
    json_path, md_path, archived = write_outputs(
        raw, summary, suppressed, out_dir, board, args.model, args.data, args, slug,
        before, after, stack, providers)

    if archived:
        print(f'\nprevious run archived to {archived}')
    ok = sum(1 for r in raw if '✅' in str(r.get('Status❔', '')))
    print(f'{len(raw)} row(s), {ok} successful, {len(summary)} reportable cell(s)')
    print(f'JSON: {json_path}')
    print(f'MD:   {md_path}')
    print(f'Log:  {log_path}')

    if suppressed:
        print('\nSUPPRESSED: the precision flag changed no bytes for these pairs, so '
              'the row was the FP32 export relabelled:')
        for fmt, prec in suppressed:
            print(f'  {fmt} {prec}')
        print('They are under `runs` in the JSON and excluded from the summary. Do '
              'not quote '
              'them as precision results.')
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
