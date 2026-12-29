#!/usr/bin/env python3
"""Benchmark export formats on the deployment board, for the paper's edge table.

Run this ON the target board (Raspberry Pi 5, Jetson Orin Nano/NX), not on the
training machine. It wraps Ultralytics' stock benchmark mode --
https://docs.ultralytics.com/modes/benchmark -- for export and accuracy, and adds
its own deployment-latency and energy harness on top. One JSON and one Markdown
report are written per board.

    python bench.py                              # FP32 + FP16 + INT8, all formats
    python bench.py --precisions 32              # FP32 only
    python bench.py --formats engine onnx        # a chosen subset
    python bench.py --repeats 5 --latency-frames 128
    python bench.py --no-pin-clocks              # measure the board as it idles

WHAT IS MEASURED, AND WHY IT IS NOT JUST benchmark()

benchmark() reports one number per format: `results.speed["inference"]`, which is
the validation pass's mean *inference* time per image. Three things are wrong with
that number as a deployment claim, and all three are fixed here:

  * IT EXCLUDES PRE- AND POST-PROCESSING. The validator also times letterboxing
    and NMS and then throws both away. At the conf=0.001 the mAP protocol forces,
    NMS is not a rounding error on a CPU board. A pipeline that reports inference
    alone reports an FPS the board cannot actually deliver, so the headline
    latency here is END TO END: preprocess + inference + NMS, wall-clocked around
    each call, with the components recorded beside it.
  * IT IS ONE PASS AND ONE MEAN. A mean over 229 images in a single pass has no
    dispersion attached, so two formats 0.2 ms apart cannot be told from noise --
    which is exactly how an earlier sweep had INT8 beating FP16 on one board and
    losing to it on another. Latency is now measured over --repeats independent
    passes and reported as mean, standard deviation and p50/p90/p95, after a real
    --warmup (benchmark()'s own warmup is a single predict on bus.jpg).
  * IT IGNORES ENERGY. A 25 W board and a 40 W board are only comparable per
    watt. Jetson carries an INA3221 on the module, so power is sampled through
    /sys/class/hwmon during each timed pass and integrated into mJ per frame. A
    board without rails (the Pi) records why the column is empty rather than
    leaving it silently blank.

Everything else this file adds is something benchmark() cannot do for itself:

  * SCORE ON THE TEST SPLIT. benchmark() has no split argument -- its val() call
    is a fixed argument list -- so it always scores `val:`. The paper reports the
    held-out test split, so the yaml is rewritten with `val:` pointing at it.
  * DON'T CALIBRATE INT8 ON THE SCORED IMAGES. The exporter draws calibration
    images from the same yaml, which after the rewrite is the test split, so
    `--calib-split` (default train) names the calibration set explicitly.
  * FINGERPRINT THE DATA, NOT JUST THE MODEL. Three boards hold three copies of
    the dataset at three paths. Hashing the weights while trusting the path is
    how three boards can report three different mAPs for one checkpoint and have
    nothing in the report contradict it, so the scored split is hashed too and
    the digest goes in every record.
  * RECORD THE STACK PER BOARD. Ultralytics, torch and numpy all move mAP and
    latency, so every report states exactly which versions produced it. Boards
    are not made to match: a Jetson gets torch/torchvision/tensorflow from
    NVIDIA's JetPack, version-locked to that JetPack release, while the Pi pulls
    current upstream PyPI wheels -- Ultralytics documents no pinned versions for
    either. There is no shared stack both could honestly run, so the report
    names the one each board actually used instead of forcing an artificial
    match.
  * ONE PAIR PER SUBPROCESS. TensorFlow, MNN and PaddlePaddle fight over protobuf
    and thread pools in a shared interpreter, and a segfault in one export would
    otherwise lose the whole sweep instead of one row. It also gives each pair a
    timeout, so a wedged TensorRT build cannot run all night.
  * ONLY OFFER A PRECISION THE EXPORTER ACCEPTS. Ultralytics silently drops a
    flag a format does not declare, which produces an FP32 model wearing an INT8
    label. TensorRT states the precision it really built, so that is recorded too.
  * RUN CPU-ONLY FORMATS ON THE CPU. benchmark() asserts a format's capability
    flag against the device it is given, so --device cuda:0 makes it refuse
    OpenVINO and ExecuTorch outright rather than running them where they belong.
  * COOL DOWN BETWEEN PAIRS. A sweep run back to back measures its later formats
    on a hotter board than its earlier ones, and the order is deterministic, so
    the bias is systematic. Each pair waits for the board to fall back under
    --cooldown-temp before it starts.
  * RECORD THE BOARD AND THE STACK. Power mode, clocks and temperatures before
    and after, plus the library versions. Two boards on different TensorRT builds
    are not comparable, and a latency attributed to the wrong power mode is worse
    than no latency at all.
  * PIN THE CLOCKS, AND PROVE THEY ARE PINNED. A Jetson left on its default
    governor railgates the GPU down to its floor during each cooldown and ramps
    back up over the first frames of the pass that follows, which turns one pass
    in three into a different measurement and buries the difference in e2e_sd.
    jetson_clocks is run for you (sudo will ask for your password once), and the
    result is verified as min_freq == max_freq on the rails -- not by reading the
    governor's name, which does not change when the rail is pinned. A cuda sweep
    on loose clocks refuses to start. --no-pin-clocks measures the board as the
    OS runs it, and says so in the report.
  * MEASURE ON A QUIET BOARD. Pinned rails are not the same as idle ones. A CPU
    format runs a thread per core and barrier-syncs every layer, so one worker
    descheduled by a desktop session stalls the whole iteration and the slowdown
    far exceeds the CPU actually stolen. Idle load is checked before the sweep
    starts (--max-idle-load, default 10%), and the CPU taken by other processes
    during each timed pass is recorded as `foreign_cpu_pct` beside the number it
    distorts, so a contaminated row cannot pass for a clean one.

Results are named after the board (`result/orin-nx.json`), so a re-run replaces
that board's report rather than accumulating directories nobody prunes.

See the edge-benchmark section of ../readme.md for board setup and how to read a
report.
"""

import argparse
import hashlib
import io
import json
import logging
import os
import platform
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / 'best.pt'
DEFAULT_DATA = HERE.parent / 'data' / 'data.yaml'
ROW_MARKER = '@@BENCH_ROW@@'
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
# The only place TensorRT states the precision it actually built, which is the
# difference between a reported FP16 row and an observed one.
TRT_PRECISION_RE = re.compile(r'building (INT8|FP16|FP32) engine')
# benchmark() catches its own exceptions and reports them through LOGGER.error, so
# without this the reason a format failed exists only in the log.
BENCH_FAIL_RE = re.compile(r'Benchmark failure for [^:]+: (.+)')
# The validator's own summary row: "all <images> <instances> P R mAP50 mAP50-95".
# benchmark() returns only mAP50-95, so precision, recall and mAP50 are measured on
# every pair and then thrown away. They are read back out of the log instead, which
# costs nothing: the validation that produced them has already run.
VAL_SUMMARY_RE = re.compile(
    r'^\s*all\s+\d+\s+\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', re.M)


# Which NMS ran, which is not a detail: `best.pt` is an end2end model, so every
# format that CAN export the in-graph NMS branch does, and every format that
# cannot (NCNN, ExecuTorch) falls back to the raw head scored with Ultralytics'
# own NMS at conf=0.001. The two paths are not the same experiment -- the in-graph
# NMS truncates low-confidence boxes and costs ~0.035 recall and ~0.022 mAP50-95 --
# and until this was recorded, a table could silently mix them. It is what made
# the Jetsons report 0.4298 where the Pi reported 0.4520 for one checkpoint.
END2END_OFF_RE = re.compile(r'does not support end2end models, disabling end2end')
# The head is therefore chosen explicitly rather than left to the default, because
# the default moved. Up to about 8.4.126 `nms: False` was the default and kept the
# end2end branch; by 8.4.145 the default is `nms: None`, meaning "external NMS",
# and the exporter keeps end2end only when `nms is False` is passed. The Jetsons
# (8.4.126) and the Pi (8.4.145) scored different heads for that reason alone.
# Passing nms=False asks every version for the NMS-free head, on export, on
# benchmark()'s own validation and on the timed passes below, so a row is scored
# and timed on one head. A format that cannot carry end2end still falls back to
# the raw head, and nms_path says so.
HEAD_KWARGS = {'nms': False}
OUT_SHAPE_RE = re.compile(r'output shape\(s\)\s+(\([^)]*\))')

ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')


def strip_ansi(text):
    """Ultralytics colours its output; the value regexes need it plain."""
    return ANSI_RE.sub('', text)


def label(bits):
    return 'INT8' if bits == 8 else f'FP{bits}'


def sh(argv):
    """Command stdout, or '' if it is missing, fails or hangs."""
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=15)
        return (p.stdout or p.stderr).strip()
    except (OSError, subprocess.SubprocessError):
        return ''


def read(path):
    try:
        return Path(path).read_text(errors='ignore').strip('\x00\n ')
    except OSError:
        return ''


# ----------------------------------------------------------------- board & stack


def board_name():
    return (read('/proc/device-tree/model') or read('/sys/firmware/devicetree/base/model')
            or platform.node())


def board_slug(board):
    v = board.lower()
    for needle, slug in (('orin nano', 'orin-nano'), ('orin nx', 'orin-nx'),
                         ('raspberry pi 5', 'raspberry-pi-5')):
        if needle in v:
            return slug
    if 'jetson' in v or Path('/etc/nv_tegra_release').exists():
        return 'jetson'
    return ''.join(c if c.isalnum() else '-' for c in v)[:24].strip('-') or 'unknown'


# The versions most likely to move mAP and latency, singled out of software()'s
# full dump so the report's header can show them without listing everything.
PINNED = ('ultralytics', 'torch', 'torchvision', 'tensorrt', 'onnxruntime',
          'openvino', 'MNN', 'ncnn', 'tensorflow', 'numpy')


def software():
    """Versions of everything that can move a latency number."""
    from importlib.metadata import PackageNotFoundError, version
    out = {'python': platform.python_version()}
    for name in PINNED + ('onnxruntime-gpu',):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    try:
        import torch
        out['cuda'] = torch.version.cuda or 'cpu build'
        out['cuda_available'] = str(torch.cuda.is_available())
    except Exception:
        pass
    return out


def device_state():
    """Power mode, clocks and temperatures. Read before and after, so a long sweep
    that throttled says so instead of averaging it into every row."""
    st = {}
    mode = sh(['nvpmodel', '-q'])
    if mode:
        parts = [l.strip() for l in mode.splitlines() if l.strip()]
        st['power_mode'] = ' '.join(parts[-2:]) if len(parts) > 1 else parts[-1]
    for gpu in sorted(Path('/sys/class/devfreq').glob('*gpu*')):
        cur, mx = read(gpu / 'cur_freq'), read(gpu / 'max_freq')
        if cur:
            st['gpu_mhz'] = f'{int(cur) // 1_000_000} of {int(mx) // 1_000_000} max'
            st['gpu_governor'] = read(gpu / 'governor')
        break
    cpu = Path('/sys/devices/system/cpu/cpu0/cpufreq')
    if (cpu / 'scaling_cur_freq').exists():
        st['cpu_mhz'] = str(int(read(cpu / 'scaling_cur_freq')) // 1000)
        st['cpu_governor'] = read(cpu / 'scaling_governor')
    # Recorded next to the governor names because on a Jetson those names say
    # nothing about whether the rails were free to move. See clock_lock().
    st['clocks'] = clock_lock()['summary']
    temps = []
    for zone in sorted(Path('/sys/class/thermal').glob('thermal_zone*')):
        kind, milli = read(zone / 'type'), read(zone / 'temp')
        if kind and milli:
            temps.append(f'{kind} {int(milli) / 1000:.1f}C')
    if temps:
        st['thermal'] = '; '.join(temps)
    # Pi firmware throttling happens below cpufreq, so pinned clocks do not rule
    # it out. Nonzero means under-voltage or thermal capping, now or since boot.
    throttled = sh(['vcgencmd', 'get_throttled'])
    if throttled.startswith('throttled='):
        st['throttled'] = throttled.split('=')[-1]
    return st


# ----------------------------------------------------------------------- clocks

# THE GOVERNOR NAME IS NOT THE THING TO CHECK. jetson_clocks pins a rail by
# writing min_freq = max_freq onto its devfreq node and leaves the governor
# string alone, so an Orin NX reads `nvhost_podgov` both when it is free-running
# between 306 and 1173 MHz and when it is nailed to 1173. Believing the name is
# how the 2026-09-22 NX sweep ran unpinned: the GPU railgated to 306 MHz during
# every cooldown wait and ramped back over the first frames of the pass after
# it, so pass 1 came out clean (TensorRT FP16: 12.77 ms, sd 0.245) and passes 2
# and 3 came out bimodal (16.5 ms, sd 5.9, max 34.6 against a 12.4 ms min). The
# difference between passes then landed in e2e_sd, where it reads as measurement
# noise rather than as the board changing speed underneath the measurement, and
# the finished table had the 40 W NX losing to the 25 W Nano on every GPU row.
# So pinning is verified by frequency, never by name, and a cuda sweep refuses
# to start without it.

JETSON_CLOCKS = '/usr/bin/jetson_clocks'


def gpu_devfreq():
    """The GPU's devfreq node, or None on a board with no such rail."""
    for node in sorted(Path('/sys/class/devfreq').glob('*gpu*')):
        if (node / 'cur_freq').exists():
            return node
    return None


def clock_lock():
    """Which rails are actually pinned. `loose` names each one that is not."""
    mhz = lambda v, d=1_000_000: int(v) // d
    st = {'loose': []}
    gpu = gpu_devfreq()
    if gpu is not None:
        lo, hi, cur = (read(gpu / k) for k in ('min_freq', 'max_freq', 'cur_freq'))
        if lo and hi and cur:
            st['gpu_pinned'] = lo == hi
            st['gpu'] = (f'{mhz(cur)} of {mhz(hi)} max'
                         if lo == hi else
                         f'{mhz(cur)} MHz, free between {mhz(lo)} and {mhz(hi)}')
            if lo != hi:
                st['loose'].append(f'GPU floats {mhz(lo)}-{mhz(hi)} MHz')
        rail = next(Path('/sys/devices/platform').glob(f'*/{gpu.name}/railgate_enable'),
                    None)
        if rail is not None:
            st['railgate'] = read(rail) == '1'
            if st['railgate']:
                st['loose'].append('GPU railgating is on, so the rail powers down '
                                   'during each cooldown and ramps back up inside '
                                   'the pass that follows it')
    cpus = sorted(Path('/sys/devices/system/cpu').glob('cpu[0-9]*/cpufreq'))
    lows = [read(c / 'scaling_min_freq') for c in cpus]
    highs = [read(c / 'scaling_max_freq') for c in cpus]
    if cpus and all(lows) and all(highs):
        st['cpu_pinned'] = all(a == b for a, b in zip(lows, highs))
        lo, hi = min(map(int, lows)), max(map(int, highs))
        st['cpu'] = (f'{mhz(hi, 1000)} MHz on {len(cpus)} core(s)'
                     if st['cpu_pinned'] else
                     f'{mhz(read(cpus[0] / "scaling_cur_freq"), 1000)} MHz, free '
                     f'between {mhz(lo, 1000)} and {mhz(hi, 1000)}')
        if not st['cpu_pinned']:
            st['loose'].append(f'CPU floats {mhz(lo, 1000)}-{mhz(hi, 1000)} MHz')
    st['pinned'] = not st['loose']
    st['summary'] = clock_summary(st)
    return st


def clock_summary(st):
    bits = [f'{k.upper()} {st[k]}' for k in ('gpu', 'cpu') if k in st]
    if st.get('railgate') is not None:
        bits.append('railgate ' + ('ON' if st['railgate'] else 'off'))
    if not bits:
        return 'no scalable rails found'
    return ('pinned -- ' if st['pinned'] else 'NOT PINNED -- ') + '; '.join(bits)


def sudo_ready():
    """True when sudo will run without asking: a cached credential, or NOPASSWD."""
    try:
        return subprocess.run(['sudo', '-n', 'true'], capture_output=True,
                              timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def sudo_run(argv, timeout=300):
    """One privileged command with this terminal left attached to it.

    Output is deliberately NOT captured. sudo writes its password prompt to the
    tty, and a captured prompt is a script that looks hung. The password is typed
    by whoever is running the sweep; it is never read, stored, echoed or passed
    on by this script, and nothing here reads it out of a file or an env var.
    """
    try:
        return subprocess.run(['sudo'] + argv, timeout=timeout).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def pin_clocks():
    """jetson_clocks under sudo. Returns (actions, error).

    The power mode is not set here. This board is left in MAXN_SUPER, and the
    mode it was actually in is read back into the report by device_state(), so a
    sweep that ran on a capped board says so instead of being silently corrected.
    """
    done = []
    if not Path(JETSON_CLOCKS).exists():
        return done, f'{JETSON_CLOCKS} is not installed on this board'
    if not sudo_ready():
        if not sys.stdin.isatty():
            return done, ('root is needed and there is no terminal to ask on. Run '
                          'the sweep from a terminal, or pin the board yourself '
                          'with `sudo jetson_clocks` and pass --no-pin-clocks')
        print('         these need root -- sudo will ask for your password now',
              flush=True)
    if not sudo_run([JETSON_CLOCKS]):
        return done, 'jetson_clocks failed (wrong password, or sudo refused)'
    done.append('jetson_clocks')
    return done, ''


# THE PI HAS NO jetson_clocks, SO bench.py DOES ITS JOB. Raspberry Pi OS boots
# on `ondemand`, which drops the cores to 1.5 GHz whenever load dips -- between
# frames, during every cooldown wait -- and ramps them back inside the pass that
# follows. The 2026-09-22 Pi sweep ran that way. Pinning is the same operation
# jetson_clocks performs on a Jetson's CPU: `performance` on every policy, and
# scaling_min_freq raised to scaling_max_freq, so clock_lock() verifies it by
# frequency exactly as it does on a Jetson. Firmware thermal throttling sits
# below cpufreq and cannot be pinned away; device_state() reads get_throttled
# for that. The setting lasts until reboot.
CPUFREQ_POLICIES = '/sys/devices/system/cpu/cpufreq/policy*'
PIN_CPU_SCRIPT = (f'for p in {CPUFREQ_POLICIES}; do '
                  'echo performance > "$p/scaling_governor" && '
                  'cat "$p/scaling_max_freq" > "$p/scaling_min_freq" || exit 1; done')


def is_pi(slug):
    return slug.startswith('raspberry-pi')


def pin_cpu():
    """Pin the CPU policies under sudo, for a board without jetson_clocks.

    Returns (actions, error), in the shape pin_clocks() does."""
    done = []
    if not sorted(Path('/sys/devices/system/cpu/cpufreq').glob('policy*')):
        return done, 'no cpufreq policies on this board'
    if not sudo_ready():
        if not sys.stdin.isatty():
            return done, ('root is needed and there is no terminal to ask on. Run '
                          'the sweep from a terminal, or pass --no-pin-clocks')
        print('         setting the CPU governor needs root -- sudo will ask for '
              'your password now', flush=True)
    if not sudo_run(['sh', '-c', PIN_CPU_SCRIPT]):
        return done, 'could not set the governor (wrong password, or sudo refused)'
    done.append('governor performance, min = max frequency')
    return done, ''


def is_jetson(slug):
    return Path('/etc/nv_tegra_release').exists() or slug.startswith(('orin', 'jetson'))


def ensure_clocks(args, slug):
    """Pin the board before anything is measured, and refuse a GPU sweep that
    would otherwise be timed on rails free to move underneath it."""
    jetson, pi = is_jetson(slug), is_pi(slug)
    st = clock_lock()
    if not (jetson or pi):
        # Nothing here to pin with, so there is nothing to enforce. The state
        # still goes in the report.
        st['policy'] = 'not a Jetson or a Pi; clocks left to the OS governor'
        print(f'Clocks:  {st["summary"]} ({st["policy"]})')
        return st
    if args.no_pin_clocks:
        st['policy'] = 'left alone by request (--no-pin-clocks)'
    elif st['pinned']:
        st['policy'] = 'already pinned before the sweep started'
    else:
        print('Clocks:  ' + st['summary'], flush=True)
        done, why = pin_clocks() if jetson else pin_cpu()
        st = clock_lock()
        st['policy'] = ('applied ' + ' + '.join(done) if done
                        else 'could not be applied')
        if why:
            st['policy'] += f' -- {why}'
        st['applied'] = done
    print(f'Clocks:  {st["summary"]} ({st["policy"]})')
    if st['loose'] and not args.no_pin_clocks and pi:
        raise SystemExit(
            '\nRefusing to start: ' + '; '.join(st['loose']) + '.\n'
            'A CPU left to its governor slows down between frames and during every\n'
            'cooldown wait, and that lands in e2e_sd as if it were noise.\n\n'
            'Fix it with:\n'
            f"    sudo sh -c '{PIN_CPU_SCRIPT}'\n\n"
            'To measure the board unpinned on purpose, pass --no-pin-clocks.')
    if st['loose'] and not args.no_pin_clocks:
        raise SystemExit(
            '\nRefusing to start: ' + '; '.join(st['loose']) + '.\n'
            'A sweep timed on rails that move between passes reports the board\'s\n'
            'DVFS behaviour as if it were the format\'s latency, and the damage\n'
            'hides in e2e_sd rather than showing up as an obvious failure.\n\n'
            'Fix it with:\n'
            f'    sudo {JETSON_CLOCKS}\n'
            'and check that min_freq == max_freq on /sys/class/devfreq/*gpu*.\n'
            'The governor name stays `nvhost_podgov` either way -- that is expected,\n'
            'and is not what decides this.\n\n'
            'To measure the board unpinned on purpose, pass --no-pin-clocks; the\n'
            'report will then say so on its Clocks line.')
    return st


# ------------------------------------------------------------------- contention

# A PINNED BOARD IS NOT THE SAME AS A QUIET ONE. The clock check above proves the
# rails cannot move; it says nothing about who else is running on them. The
# 2026-09-22 NX sweeps were taken on a board also running a GUI desktop, VS Code,
# a VNC server and four jtop instances, and the formats that manage their own
# thread pool -- NCNN, ONNX Runtime, OpenVINO -- came out 40-110% slower than the
# same board had measured hours earlier, while MNN (2.5% stable) and every cuda
# row were untouched. An 8-thread pool that barrier-syncs every layer is gated by
# its slowest thread, so one descheduled worker stalls the whole iteration: the
# damage is amplified far past the CPU percentage actually stolen, and it lands
# in p90 and in the run-to-run spread rather than anywhere obvious. Repeat
# measurements of one identical configuration spanned 14% that way, which is
# wider than most of the differences such a table is built to resolve.
#
# So the board is measured, not assumed: idle load is checked before the sweep
# starts, and the CPU actually stolen by other processes is recorded during every
# timed pass, next to the number it distorts.


def cpu_times():
    """(total, idle) jiffies across all cores, from /proc/stat."""
    for line in Path('/proc/stat').read_text().splitlines():
        if line.startswith('cpu '):
            v = [int(x) for x in line.split()[1:]]
            return sum(v), v[3] + (v[4] if len(v) > 4 else 0)
    return 0, 0


def self_cpu_jiffies():
    """This process's own user+system jiffies, including reaped children."""
    try:
        f = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
        return sum(int(f[i]) for i in (11, 12, 13, 14))
    except (OSError, IndexError, ValueError):
        return 0


class CpuWitness:
    """How busy the board was, and how much of that was somebody else.

    `foreign_pct` is the figure that matters: CPU consumed by everything other
    than this process while a pass was being timed. On a board that should be
    idle it is near zero, and anything else is contention competing with the
    thread pool whose latency is being recorded.
    """

    def __enter__(self):
        self.t0, self.i0 = cpu_times()
        self.s0 = self_cpu_jiffies()
        return self

    def __exit__(self, *exc):
        self.t1, self.i1 = cpu_times()
        self.s1 = self_cpu_jiffies()
        return False

    def result(self):
        total = self.t1 - self.t0
        if total <= 0:
            return {}
        busy = (total - (self.i1 - self.i0))
        foreign = max(0, busy - (self.s1 - self.s0))
        return {'system_busy_pct': round(100 * busy / total, 1),
                'foreign_pct': round(100 * foreign / total, 1)}


def proc_cpu():
    """{pid: (name, jiffies)} for every process, sampled from /proc."""
    out = {}
    for d in Path('/proc').iterdir():
        if not d.name.isdigit():
            continue
        try:
            head, _, tail = d.joinpath('stat').read_text().partition(') ')
            f = tail.split()
            out[d.name] = (head.partition('(')[2], int(f[11]) + int(f[12]))
        except (OSError, IndexError, ValueError):
            continue          # it exited between listing and reading; not our business
    return out


def idle_load(window_s=3.0):
    """Board-wide CPU use over a short window, plus who is responsible.

    Per-process shares are deltas over the same window, not `ps -eo pcpu`, which
    reports a lifetime average -- on a long-lived desktop that understates what is
    burning CPU right now, and it credits the newly spawned `ps` with 100%.
    """
    t0, i0 = cpu_times()
    before = proc_cpu()
    time.sleep(window_s)
    t1, i1 = cpu_times()
    after = proc_cpu()
    total = max(1, t1 - t0)
    pct = 100 * ((t1 - t0) - (i1 - i0)) / total
    grew = []
    for pid, (name, end) in after.items():
        start = before.get(pid, (name, end))[1]
        share = 100 * (end - start) / total
        if share >= 1.0 and pid != str(os.getpid()):
            grew.append((share, name))
    top = [f'{n} {p:.0f}%' for p, n in sorted(grew, reverse=True)[:5]]
    return {'busy_pct': round(pct, 1), 'window_s': window_s, 'top': top,
            'loadavg': read('/proc/loadavg').split(' ')[0]}


def ensure_quiet(args):
    """Refuse to time a board that something else is already using."""
    st = idle_load()
    who = ('; '.join(st['top'])) or 'nothing above 1%'
    print(f'Quiet:   {st["busy_pct"]}% of all cores busy at idle, '
          f'loadavg {st["loadavg"]} ({who})')
    if args.no_load_check:
        st['policy'] = 'not enforced by request (--no-load-check)'
        return st
    st['policy'] = f'enforced, limit {args.max_idle_load}%'
    if st['busy_pct'] > args.max_idle_load:
        raise SystemExit(
            f'\nRefusing to start: {st["busy_pct"]}% of the board is already busy '
            f'before the sweep begins\n(limit {args.max_idle_load}%). Busiest: {who}.\n\n'
            'CPU formats run a thread per core and barrier-sync every layer, so one\n'
            'descheduled worker stalls the whole iteration -- the slowdown is much\n'
            'larger than the CPU percentage stolen, and it lands in p90 and in the\n'
            'run-to-run spread instead of anywhere that looks like a failure.\n\n'
            'Stop the desktop session and anything watching the board, then re-run\n'
            'over SSH or a console:\n'
            '    sudo systemctl isolate multi-user.target   # stops the GUI\n'
            '    pkill -f jtop ; pkill -f vncserver\n\n'
            'To measure the board as it is, pass --no-load-check, or raise the bar\n'
            'with --max-idle-load N; either choice is named in the report.')
    return st


# ------------------------------------------------------------------- temperature


def hottest_c():
    """The hottest thermal zone in degrees C, or None if the board exposes none.

    The maximum rather than a named zone: `tj-thermal` is the junction temperature
    that matters on Tegra, but the Pi only publishes `cpu-thermal`, and taking the
    maximum gives one number that means the same thing on both.
    """
    vals = []
    for zone in sorted(Path('/sys/class/thermal').glob('thermal_zone*')):
        milli = read(zone / 'temp')
        if milli:
            try:
                vals.append(int(milli) / 1000)
            except ValueError:
                pass
    return max(vals) if vals else None


def resolve_cooldown(spec, margin):
    """Turn --cooldown-temp into a number this board can actually reach.

    A fixed threshold is not portable. An Orin NX idles near 57 C, so a 52 C gate
    can never be satisfied: every pair waits out the full timeout and then runs
    hot anyway, which is worse than not waiting -- it costs an hour a sweep and
    buys nothing. `auto` reads the board's idle temperature before any load and
    adds a margin, so the gate means "back to roughly where this board started"
    on every board in the comparison.
    """
    if str(spec).lower() == 'auto':
        idle = hottest_c()
        if idle is None:
            return 0.0, 'no thermal zones; cooldown disabled'
        return round(idle + margin, 1), f'auto: idle {idle:.1f}C + {margin}C margin'
    try:
        value = float(spec)
    except ValueError:
        raise SystemExit(f'--cooldown-temp wants a number or "auto"; got {spec!r}')
    if value <= 0:
        return 0.0, 'disabled'
    idle = hottest_c()
    if idle is not None and value < idle:
        print(f'  warning: --cooldown-temp {value}C is below this board\'s idle '
              f'{idle:.1f}C; every pair will wait out --cooldown-max and run anyway')
    return value, f'fixed {value}C'


def cooldown(limit_c, max_wait_s, quiet=False):
    """Block until the board is under `limit_c`, or until `max_wait_s` runs out.

    Thermal state is the one board property that carries from one pair to the
    next, and the pair order is fixed, so an uncontrolled sweep gives its later
    formats a systematically hotter board. Benoit-Cattin et al. (2020) measured up
    to 27.7% throughput spread on a Pi 4B from ambient alone; waiting is cheaper
    than explaining that away in review.
    """
    if not limit_c:
        return {'waited_s': 0, 'entry_c': hottest_c(), 'reached_limit': None}
    start, first = time.time(), hottest_c()
    if first is None:
        return {'waited_s': 0, 'entry_c': None, 'reached_limit': None,
                'note': 'board exposes no thermal zones'}
    while True:
        now = hottest_c()
        waited = time.time() - start
        if now is None or now <= limit_c:
            return {'waited_s': round(waited, 1), 'entry_c': round(now or first, 1),
                    'reached_limit': True}
        if waited >= max_wait_s:
            return {'waited_s': round(waited, 1), 'entry_c': round(now, 1),
                    'reached_limit': False,
                    'note': f'still {now:.1f}C after {max_wait_s}s; ran anyway'}
        if not quiet and waited < 1:
            print(f'  cooling: {now:.1f}C, waiting for <={limit_c}C', flush=True)
        time.sleep(2)


# ------------------------------------------------------------------------- power


def find_power_rails():
    """[(rail name, volt file, curr file)] from the module's INA3221, or [].

    Jetson publishes its own rails through hwmon, so energy needs no external
    meter: VDD_IN is the whole module, VDD_CPU_GPU_CV and VDD_SOC split it. A Pi
    has no equivalent and returns [], which the report records as a reason rather
    than an empty column.
    """
    rails = []
    for hw in sorted(Path('/sys/class/hwmon').glob('hwmon*')):
        for label_path in sorted(hw.glob('in*_label')):
            name = read(label_path)
            # "sum of shunt voltages" is a derived channel with no current beside
            # it; the real rails are the ones the module names.
            if not name.upper().startswith(('VDD', 'POM', 'NV')):
                continue
            idx = label_path.name[2:-len('_label')]
            volt, curr = hw / f'in{idx}_input', hw / f'curr{idx}_input'
            if volt.exists() and curr.exists():
                rails.append((name, volt, curr))
    return rails


class PowerSampler:
    """Integrate rail power over a timed window, in a background thread.

    Sampling is rectangular over the real interval between reads rather than the
    nominal period, because a sysfs read on a loaded board is not punctual and
    assuming it was would quietly bias the energy. A window that collects fewer
    than two samples reports nothing instead of a number derived from one point.
    """

    def __init__(self, rails, period=0.05):
        self.rails, self.period = rails, period
        self._stop = threading.Event()
        self._samples = []          # (t, {rail: watts})
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            row = {}
            for name, volt, curr in self.rails:
                mv, ma = read(volt), read(curr)
                if mv and ma:
                    try:
                        row[name] = (int(mv) / 1000) * (int(ma) / 1000)
                    except ValueError:
                        pass
            if row:
                self._samples.append((time.perf_counter(), row))
            self._stop.wait(self.period)

    def __enter__(self):
        if self.rails:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return False

    def result(self, frames):
        """{rail: mean W} plus energy per frame, or a reason there is none."""
        if not self.rails:
            return {'available': False,
                    'reason': 'no INA3221 rails under /sys/class/hwmon; this board '
                              'needs an external meter for energy'}
        if len(self._samples) < 2:
            return {'available': False,
                    'reason': f'only {len(self._samples)} power sample(s) in the '
                              f'window; pass was too short to integrate'}
        names = sorted(self._samples[0][1])
        span = self._samples[-1][0] - self._samples[0][0]
        energy_j, mean_w = {}, {}
        for name in names:
            joules = 0.0
            for (t0, a), (t1, _) in zip(self._samples, self._samples[1:]):
                joules += a.get(name, 0.0) * (t1 - t0)
            energy_j[name] = joules
            mean_w[name] = joules / span if span > 0 else 0.0
        return {'available': True, 'samples': len(self._samples),
                'window_s': round(span, 3),
                'mean_w': {k: round(v, 3) for k, v in mean_w.items()},
                'energy_j': {k: round(v, 4) for k, v in energy_j.items()},
                'mj_per_frame': {k: round(v * 1000 / frames, 2)
                                 for k, v in energy_j.items()} if frames else {}}


def main_rail(power):
    """The rail that stands for the whole board, for the one-number columns."""
    if not power.get('available'):
        return None, None, None
    for pref in ('VDD_IN', 'POM_5V_IN', 'VDD_GPU_SOC'):
        if pref in power['mean_w']:
            return pref, power['mean_w'][pref], power['mj_per_frame'].get(pref)
    name = max(power['mean_w'], key=power['mean_w'].get)
    return name, power['mean_w'][name], power['mj_per_frame'].get(name)


# ------------------------------------------------------------------ formats/data


def export_table():
    """{format argument: {name, cpu, gpu}} from Ultralytics' own table."""
    from ultralytics.engine.exporter import export_formats
    f = export_formats()
    return {arg: {'arg': arg, 'name': f['Format'][i],
                  'cpu': bool(f['CPU'][i]), 'gpu': bool(f['GPU'][i])}
            for i, arg in enumerate(f['Argument'])}


def precision_kwargs(bits):
    """The benchmark() keyword that selects `bits`, on either API generation."""
    import inspect
    from ultralytics.utils.benchmarks import benchmark
    if 'quantize' in inspect.signature(benchmark).parameters:
        return {} if bits == 32 else {'quantize': bits}
    return {} if bits == 32 else ({'half': True} if bits == 16 else {'int8': True})


def precision_supported(arg, bits):
    """Would the exporter accept this precision, or silently drop the flag?"""
    if bits == 32:
        return True
    from ultralytics.engine import exporter
    sets = {16: getattr(exporter, 'FP16_FORMATS', None),
            8: getattr(exporter, 'INT8_FORMATS', None)}
    if sets[bits] is not None:
        return arg in sets[bits]
    from ultralytics.engine.exporter import export_formats
    f = export_formats()
    i = list(f['Argument']).index(arg)
    return ('half' if bits == 16 else 'int8') in list(f['Arguments'])[i]


def pair_device(entry, device):
    """The device to HAND benchmark(), which is not always --device.

    benchmark() asserts a format's own capability flag against the device it is
    given, so --device cuda:0 makes it refuse a CPU-only format outright instead
    of running it where it belongs.
    """
    if device.startswith('cpu') or entry['gpu']:
        return device
    return 'cpu' if entry['cpu'] else device


def onnx_cuda():
    """Does onnxruntime here actually expose a CUDA provider?"""
    try:
        import onnxruntime
        return any('CUDA' in p or 'Tensorrt' in p
                   for p in onnxruntime.get_available_providers())
    except Exception:
        return False


def backend_device(arg, device, cuda_onnx):
    """Where the row REALLY executed, which is not what benchmark() was handed.

    Ultralytics' table marks a format GPU-capable if any build of it can use a
    GPU, so NCNN and MNN arrive claiming cuda while their wheels here are CPU
    runtimes, and ONNX is a GPU row only when onnxruntime has a CUDA provider
    that works. Recording the requested device instead of the real one is how the
    archived sweep came to attribute CPU latencies to the GPU, which made an Orin
    NX look slower than an Orin Nano.
    """
    if device.startswith('cpu'):
        return 'cpu'
    if arg in {'-', 'torchscript', 'engine'}:
        return device
    if arg == 'onnx':
        return device if cuda_onnx else 'cpu'
    return 'cpu'


def split_dir(data, split):
    """The image directory a yaml's `split` key resolves to.

    Resolved the way Ultralytics resolves it, including the `../` fallback:
    check_det_dataset() retries `path/foo` when `path/../foo` does not exist,
    which is the only reason a Roboflow export written as `../test/images` finds
    its images at all. Resolving it any other way here would fingerprint a
    different directory than the one that was scored -- which is exactly the class
    of silent mismatch this function exists to catch.
    """
    import yaml
    cfg = yaml.safe_load(Path(data).read_text(encoding='utf-8'))
    if split not in cfg:
        raise SystemExit(f'{data} has no `{split}:` key (has {sorted(cfg)})')
    entry = cfg[split]
    if isinstance(entry, (list, tuple)):
        raise SystemExit(f'{data} `{split}:` is a list; this harness times one '
                         f'directory, not a concatenation')
    root = Path(cfg.get('path') or Path(data).parent)
    here = (root / entry).resolve()
    if not here.exists() and str(entry).startswith('../'):
        here = (root / str(entry)[3:]).resolve()
    if not here.exists():
        raise SystemExit(f'{data} `{split}: {entry}` resolves to {here}, which does '
                         f'not exist')
    return here


def split_images(data, split, limit=0):
    """Sorted image paths for a split; `limit` takes an evenly spread subset.

    Evenly spread rather than the first N: the images are named in capture order,
    so the first N of a road dataset can be one scene in one light.
    """
    d = split_dir(data, split)
    files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise SystemExit(f'no images under {d}')
    if limit and limit < len(files):
        step = len(files) / limit
        files = [files[int(i * step)] for i in range(limit)]
    return files


def dataset_fingerprint(data, split):
    """A digest of the images and labels a split actually contains.

    signature() hashes the weights so a re-exported best.pt is not mistaken for
    the same model. The dataset had no such check, and the three boards hold three
    copies of it at three different paths -- so three boards could report three
    mAPs for one checkpoint with nothing in the report to contradict it. Content,
    not paths: the paths differ by design.
    """
    d = split_dir(data, split)
    h, n_img, n_lbl = hashlib.sha256(), 0, 0
    for p in sorted(d.iterdir()):
        if p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        h.update(p.name.encode())
        h.update(p.read_bytes())
        n_img += 1
        lbl = Path(str(d).replace('/images', '/labels')) / (p.stem + '.txt')
        if lbl.exists():
            h.update(lbl.read_bytes())
            n_lbl += 1
    return {'sha256': h.hexdigest(), 'images': n_img, 'labels': n_lbl,
            'dir': str(d)}


def data_for_split(data, split, out_dir, slug):
    """A yaml whose `val:` key points at `split`, since benchmark() only scores val."""
    if split == 'val':
        return Path(data)
    import yaml
    cfg = yaml.safe_load(Path(data).read_text(encoding='utf-8'))
    if split not in cfg:
        raise SystemExit(f'{data} has no `{split}:` key (has {sorted(cfg)})')
    cfg['val'] = cfg[split]
    cfg['path'] = str(Path(data).parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f'{slug}.data-{split}.yaml'
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    return out


# --------------------------------------------------------------------- latency


def percentile(values, q):
    """Linear-interpolated percentile of an unsorted list.

    Written out rather than taken from numpy because the boards disagree on the
    numpy major version, and a percentile is not worth a behavioural difference
    between them.
    """
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def stats(values):
    """mean / sd / min / p50 / p90 / p95 / max, all in the input's units."""
    if not values:
        return {}
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    return {'n': n, 'mean': round(mean, 3), 'sd': round(var ** 0.5, 3),
            'min': round(min(values), 3), 'p50': round(percentile(values, 50), 3),
            'p90': round(percentile(values, 90), 3),
            'p95': round(percentile(values, 95), 3), 'max': round(max(values), 3)}


def load_frames(paths):
    """Decode the timing frames into memory once.

    The timed loop runs on decoded arrays, not file paths, so the number it
    produces is the inference pipeline and not the board's storage: a Pi reading
    from an SD card and a Jetson reading from NVMe would otherwise be compared on
    their disks. Frame decode is a real cost in deployment, but it is a *camera*
    cost, and it is not what this table is about.
    """
    import cv2
    frames = []
    for p in paths:
        im = cv2.imread(str(p))
        if im is not None:
            frames.append(im)
    if not frames:
        raise RuntimeError('no timing frames could be decoded')
    return frames


def timed_pass(model, frames, imgsz, device, pk, conf):
    """One pass over the frames: end-to-end ms per frame, plus the components.

    Wall clock around the whole predict call is the deployment number -- what the
    board takes from frame in hand to boxes out. Ultralytics' own per-call speed
    dict is read back beside it so the same row can say how that time divided
    between letterboxing, the network and NMS.
    """
    e2e, pre, inf, post = [], [], [], []
    for frame in frames:
        t0 = time.perf_counter()
        r = model.predict(frame, imgsz=imgsz, device=device, conf=conf,
                          verbose=False, **pk, **HEAD_KWARGS)
        e2e.append((time.perf_counter() - t0) * 1000)
        sp = getattr(r[0], 'speed', None) or {}
        pre.append(sp.get('preprocess') or 0.0)
        inf.append(sp.get('inference') or 0.0)
        post.append(sp.get('postprocess') or 0.0)
    return e2e, pre, inf, post


REWARM_FRAMES = 5   # after each pass's cooldown wait, before its timed frames


def measure_latency(model, frames, imgsz, device, pk, conf, warmup, repeats,
                    rails, cool_c, cool_max):
    """Warm up, then `repeats` independent timed passes with power sampled.

    The passes are independent so the spread between them can be reported: a mean
    with no dispersion cannot separate a real 0.2 ms difference between two
    formats from the noise of a single run, which is how one archived sweep had
    INT8 beating FP16 on one board and losing on the other. Each pass, the first
    included, gets its own cooldown so no pass is simply the hottest.
    """
    # A real warmup. benchmark() predicts one image before validating, which is
    # not enough to ramp DVFS clocks or fill an inference cache on any of these
    # boards -- and the first call also builds the predictor.
    for i in range(warmup):
        model.predict(frames[i % len(frames)], imgsz=imgsz, device=device,
                      conf=conf, verbose=False, **pk, **HEAD_KWARGS)

    # Every pass, pass 1 included, starts from the same thermal state. The per-pair
    # cooldown runs before export and validation, and those plus the warmup above
    # heat the board again before pass 1 begins: on the 2026-09-22 Pi sweep every
    # pair entered pass 1 at 83-86C and passes 2-3 at ~55C, pass 1 ran 8-15%
    # slower under firmware throttling, and that gap was nearly all of e2e_sd.
    # A few frames after the wait put the caches and predictor back where the
    # warmup left them, without heating the board back up.
    passes, thermal = [], []
    for rep in range(repeats):
        cool = cooldown(cool_c, cool_max, quiet=True)
        for i in range(min(REWARM_FRAMES, warmup)):
            model.predict(frames[i % len(frames)], imgsz=imgsz, device=device,
                          conf=conf, verbose=False, **pk, **HEAD_KWARGS)
        with CpuWitness() as witness, PowerSampler(rails) as sampler:
            e2e, pre, inf, post = timed_pass(model, frames, imgsz, device, pk, conf)
        passes.append({
            'pass': rep + 1,
            'frames': len(e2e),
            'end_to_end_ms': stats(e2e),
            'preprocess_ms': stats(pre),
            'inference_ms': stats(inf),
            'nms_ms': stats(post),
            'power': sampler.result(len(e2e)),
            'cpu': witness.result(),
            'entry_c': cool.get('entry_c', hottest_c()),
            'cooldown_s': cool.get('waited_s', 0),
        })
        thermal.append(hottest_c())

    # Across-pass figures. The within-pass percentiles come from the pooled
    # frames, because a percentile of three pass-means is meaningless; the
    # standard deviation that matters for "is this difference real" is the one
    # BETWEEN pass means, so both are reported and named for what they are.
    pass_means = [p['end_to_end_ms']['mean'] for p in passes]
    n = len(pass_means)
    mean = sum(pass_means) / n
    sd = (sum((v - mean) ** 2 for v in pass_means) / (n - 1)) ** 0.5 if n > 1 else 0.0
    watts = [main_rail(p['power'])[1] for p in passes]
    mjs = [main_rail(p['power'])[2] for p in passes]
    watts = [w for w in watts if w is not None]
    mjs = [m for m in mjs if m is not None]
    rail = main_rail(passes[0]['power'])[0]
    return {
        'repeats': n,
        'conf': conf,
        'frames_per_pass': passes[0]['frames'],
        'warmup_frames': warmup,
        'end_to_end_ms_mean': round(mean, 3),
        'end_to_end_ms_sd_between_passes': round(sd, 3),
        'end_to_end_p50_ms': round(sum(p['end_to_end_ms']['p50'] for p in passes) / n, 3),
        'end_to_end_p90_ms': round(max(p['end_to_end_ms']['p90'] for p in passes), 3),
        'end_to_end_p95_ms': round(max(p['end_to_end_ms']['p95'] for p in passes), 3),
        'preprocess_ms_mean': round(sum(p['preprocess_ms']['mean'] for p in passes) / n, 3),
        'inference_ms_mean': round(sum(p['inference_ms']['mean'] for p in passes) / n, 3),
        'nms_ms_mean': round(sum(p['nms_ms']['mean'] for p in passes) / n, 3),
        'fps_end_to_end': round(1000 / mean, 2) if mean else None,
        'power_rail': rail,
        'power_w_mean': round(sum(watts) / len(watts), 3) if watts else None,
        'mj_per_frame': round(sum(mjs) / len(mjs), 2) if mjs else None,
        'fps_per_watt': (round((1000 / mean) / (sum(watts) / len(watts)), 3)
                         if watts and mean else None),
        'power_note': passes[0]['power'].get('reason', ''),
        'temp_c_after_pass': [t for t in thermal if t is not None],
        'foreign_cpu_pct_max': max((p['cpu'].get('foreign_pct', 0) for p in passes),
                                   default=None),
        'passes': passes,
    }


# ------------------------------------------------------------------------ worker


def is_rtdetr(weights):
    """Does this checkpoint end in an RT-DETR decoder (NMS-free, unlike the YOLO heads)?"""
    try:
        import torch
        ckpt = torch.load(weights, map_location='cpu', weights_only=False)
        m = ckpt.get('ema') or ckpt.get('model')
        return type(m.model[-1]).__name__ == 'RTDETRDecoder'
    except Exception:
        return 'rtdetr' in Path(weights).name.lower()


def quantize_sigmoids():
    """Let TensorRT run the sigmoids in INT8 too.

    Ultralytics keeps them in FP32 on INT8 export (its issue #24668), which made INT8
    slower than FP16 on the Orin Nano: result/zoo/orin-nano-int8-profile.
    """
    import inspect
    from ultralytics.utils.export import engine
    rule = '"sigmoid" in layer.name.lower()'
    src = inspect.getsource(engine.onnx2engine)
    if src.count(rule) != 1:
        raise RuntimeError('this Ultralytics version has no FP32 sigmoid rule to lift')
    exec(src.replace(rule, 'False'), engine.__dict__)


def worker(args):
    """Benchmark one (format, precision) pair and print one JSON row."""
    if args.int8_sigmoids and args.worker_format == 'engine' and args.worker_precision == 8:
        quantize_sigmoids()
    from ultralytics.utils import LOGGER
    from ultralytics.utils.benchmarks import benchmark
    from ultralytics.engine.model import Model

    bits = args.worker_precision
    pk = precision_kwargs(bits)
    # INT8 calibration images come from the exporter's own split selector, which
    # reaches it through benchmark's **kwargs. Without this it would calibrate on
    # the very images the mAP is then measured on.
    extra = {'split': args.calib_split} if bits == 8 else {}

    # benchmark() is the only code that knows how to export each of these formats
    # correctly -- the per-format assertions alone run to forty lines -- so it
    # keeps the export and the accuracy pass. What it does NOT do is hand back the
    # exported model or the full speed breakdown; it returns a mAP and one mean.
    # This hook keeps the two objects it drops on the floor, so the latency
    # harness below can run against the very model that was just scored.
    caught = {}
    original_val = Model.val

    def capturing_val(self, *a, **kw):
        res = original_val(self, *a, **kw)
        caught['model'], caught['results'] = self, res
        return res

    Model.val = capturing_val

    tap = io.StringIO()
    handler = logging.StreamHandler(tap)
    LOGGER.addHandler(handler)
    try:
        df = benchmark(model=Path(args.model), data=str(args.data), imgsz=args.imgsz,
                       device=args.device, format=args.worker_format, **pk, **extra,
                       **HEAD_KWARGS)
        rows = df.to_dicts()
        row = rows[0] if rows else {}
        row.pop(' ', None)
    except Exception as e:
        row = {'Status❔': '❌', 'error': f'{type(e).__name__}: {e}'}
    finally:
        Model.val = original_val
        LOGGER.removeHandler(handler)

    logged = tap.getvalue()
    # Peak resident memory of this worker and anything it forked: the footprint the
    # board actually has to have free, which a Size (MB) on disk does not tell you.
    import resource
    peak_kb = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    row['peak_rss_mb'] = round(peak_kb / 1024, 1)
    # Last match: an export validated more than once reports the last one, which is
    # the one benchmark() returned.
    summary = VAL_SUMMARY_RE.findall(strip_ansi(logged))
    if summary:
        prec, rec, map50, _ = summary[-1]
        row['precision(B)'], row['recall(B)'] = prec, rec
        row['metrics/mAP50(B)'] = map50
    # Which NMS produced the mAP beside it. Derived from the exporter's own words
    # rather than guessed from the score, so a row states its path even when the
    # score looks ordinary.
    plain = strip_ansi(logged)
    shape = OUT_SHAPE_RE.search(plain)
    row['output_shape'] = shape.group(1) if shape else ''
    # The PyTorch row is never exported, so it logs no shape. Its head is the one
    # HEAD_KWARGS asked for whenever the checkpoint has a one-to-one branch; the
    # model's own `end2end` flag is no witness, since the validator sets it on a
    # copy.
    native = getattr(caught.get('model'), 'model', None)
    if is_rtdetr(args.model):
        # RT-DETR's decoder emits 300 set predictions with no NMS on any format; the shape
        # test below would otherwise call it "in-graph end2end NMS"
        row['nms_path'] = 'NMS-free (RT-DETR decoder)'
    elif args.worker_format == '-' and native is not None:
        one2one = hasattr(native.model[-1], 'one2one_cv2')
        row['nms_path'] = ('native end2end head' if one2one and HEAD_KWARGS['nms'] is False
                           else 'raw head + ultralytics NMS')
    elif END2END_OFF_RE.search(plain):
        row['nms_path'] = 'raw head + ultralytics NMS (end2end unsupported by format)'
    elif shape and shape.group(1).count(',') == 2 and '300' in shape.group(1):
        row['nms_path'] = 'in-graph end2end NMS'
    else:
        row['nms_path'] = 'raw head + ultralytics NMS'

    applied = TRT_PRECISION_RE.search(logged)
    row['precision_requested'] = label(bits)
    row['precision_applied'] = applied.group(1) if applied else ''
    row['calibration_split'] = args.calib_split if bits == 8 else ''
    row['backend_device'] = args.backend_device or args.device
    if not row.get('error'):
        failed = BENCH_FAIL_RE.search(logged)
        if failed:
            row['error'] = failed.group(1).strip()[:300]

    # The validator's own breakdown of the pass that produced the mAP. Kept
    # alongside the dedicated harness because they answer different questions:
    # this is the cost over all 229 scored images, the harness below is the
    # deployment latency measured properly.
    res = caught.get('results')
    if res is not None and getattr(res, 'speed', None):
        row['val_speed_ms'] = {k: round(v, 3) for k, v in res.speed.items()}

    # ---- deployment latency, energy and dispersion -------------------------
    model = caught.get('model')
    if model is not None and not row.get('error') and args.repeats > 0:
        try:
            frames = load_frames(split_images(args.data, 'val', args.latency_frames))
            row['latency'] = measure_latency(
                model, frames, args.imgsz, args.device, pk, args.conf,
                warmup=args.warmup, repeats=args.repeats,
                rails=([] if args.no_power else find_power_rails()),
                cool_c=args.cooldown_temp, cool_max=args.cooldown_max)
        except Exception as e:
            row['latency_error'] = f'{type(e).__name__}: {e}'
    elif model is None and not row.get('error'):
        row['latency_error'] = 'benchmark() never reached val(); no model to time'

    print(ROW_MARKER + json.dumps(row), flush=True)


# ------------------------------------------------------------------------ report


def flatten(row):
    """Lift the headline latency and power figures to top-level row keys.

    The nested per-pass record stays in the JSON for anyone checking the work; the
    table needs flat columns.
    """
    lat = row.get('latency') or {}
    out = dict(row)
    out.pop('latency', None)
    for src, dst in (('end_to_end_ms_mean', 'e2e_ms'),
                     ('end_to_end_ms_sd_between_passes', 'e2e_sd'),
                     ('end_to_end_p50_ms', 'e2e_p50'),
                     ('end_to_end_p90_ms', 'e2e_p90'),
                     ('end_to_end_p95_ms', 'e2e_p95'),
                     ('preprocess_ms_mean', 'pre_ms'),
                     ('inference_ms_mean', 'infer_ms'),
                     ('nms_ms_mean', 'nms_ms'),
                     ('fps_end_to_end', 'fps_e2e'),
                     ('power_w_mean', 'power_w'),
                     ('mj_per_frame', 'mJ/frame'),
                     ('fps_per_watt', 'FPS/W'),
                     ('foreign_cpu_pct_max', 'foreign_cpu_pct'),
                     ('repeats', 'n_passes')):
        if lat.get(src) is not None:
            out[dst] = lat[src]
    return out


def md_table(rows, columns):
    out = ['| ' + ' | '.join(columns) + ' |', '|' + '---|' * len(columns)]
    for r in rows:
        out.append('| ' + ' | '.join(str(r.get(c, '') or '-') for c in columns) + ' |')
    return out


def signature(args, model, fingerprint):
    """What makes two runs the same experiment.

    A partial file that does not match this is a different sweep, and merging it
    would put two experiments in one table -- worse than losing the partial. The
    weights are hashed rather than named: a re-exported best.pt at the same path
    is not the same model. The dataset is hashed for the same reason, and because
    three boards hold three copies of it.
    """
    return {'model_md5': hashlib.md5(Path(model).read_bytes()).hexdigest(),
            'data_sha256': fingerprint['sha256'],
            'imgsz': args.imgsz, 'split': args.split,
            'calib_split': args.calib_split, 'device': args.device,
            'precisions': sorted(args.precisions),
            'formats': sorted(args.formats), 'skip': sorted(args.skip),
            'skip_pairs': sorted(args.skip_pair),
            'repeats': args.repeats, 'warmup': args.warmup,
            'latency_frames': args.latency_frames, 'conf': args.conf,
            'head': HEAD_KWARGS,
            **({'int8_sigmoids': True} if args.int8_sigmoids else {})}


def load_partial(path, sig):
    """Rows from an interrupted run of this same sweep, or [] for anything else.

    A mismatched or unreadable partial is archived rather than merged or deleted,
    because the one thing worse than re-running a sweep is silently reporting two
    of them as one.
    """
    if not path.exists():
        return []
    rows, head = [], None
    for line in path.read_text(errors='ignore').splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if head is None:
            head = item
        else:
            rows.append(item)
    if head != sig:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
        path.rename(path.with_suffix(f'.{stamp}.jsonl'))
        print('  previous partial was a different sweep; archived it and starting over')
        return []
    return rows


def write_report(args, out_dir, slug, board, rows, before, after, stack, model,
                 data, fingerprint, cool_why='', excluded=(), clocks=None,
                 quiet=None):
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    record = {
        'board': board, 'slug': slug, 'date': stamp,
        'model': str(model), 'model_md5': hashlib.md5(Path(model).read_bytes()).hexdigest(),
        'data': str(data), 'dataset': fingerprint,
        'settings': {'imgsz': args.imgsz, 'split': args.split,
                     'calibration_split': args.calib_split,
                     'device_requested': args.device,
                     'precisions': [label(b) for b in args.precisions],
                     'formats': list(args.formats) or 'all',
                     'skipped': list(args.skip), 'timeout_s': args.timeout,
                     'excluded_pairs': list(excluded),
                     'repeats': args.repeats, 'warmup_frames': args.warmup,
                     'latency_frames': args.latency_frames,
                     'latency_conf': args.conf,
                     'head': HEAD_KWARGS,
                     'int8_sigmoids': args.int8_sigmoids,
                     'cooldown_temp_c': args.cooldown_temp,
                     'cooldown_basis': cool_why,
                     'cooldown_max_s': args.cooldown_max,
                     'power_sampling': 'disabled' if args.no_power else 'INA3221 via hwmon',
                     'protocol': 'export+accuracy via ultralytics benchmark(); latency '
                                 'end-to-end (preprocess+inference+NMS) over --repeats '
                                 'independent passes after --warmup, batch 1, '
                                 f'in-memory frames, conf={args.conf}',
                     'autoinstall': 'disabled (YOLO_AUTOINSTALL=false) so the sweep '
                                    'cannot change its own dependencies mid-run'},
        'software': stack,
        'clocks': clocks or {},
        'idle_load': quiet or {},
        'device_state': {'before': before, 'after': after},
        'rows': rows,
    }
    json_path = out_dir / f'{slug}.json'
    json_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')

    flat = [flatten(r) for r in rows]
    ok = [r for r in flat if '✅' in str(r.get('Status❔', ''))]
    bad = [r for r in flat if r not in ok]
    md = [f'# Edge benchmark: {board}', '', f'- Date: {stamp}',
          f'- Model: `{Path(model).name}` (md5 {record["model_md5"][:12]})',
          f'- Dataset: {fingerprint["images"]} images / {fingerprint["labels"]} labels, '
          f'sha256 {fingerprint["sha256"][:12]}',
          f'- imgsz {args.imgsz} | mAP split: {args.split} | INT8 calibration: '
          f'{args.calib_split} | device: {args.device}',
          f'- Protocol: accuracy from one Ultralytics `benchmark()` validation pass; '
          f'latency end-to-end (preprocess + inference + NMS) at batch 1 over '
          f'{args.repeats} independent pass(es) of {args.latency_frames} in-memory '
          f'frames after {args.warmup} warmup frames, at conf={args.conf} '
          f'(accuracy scored separately at conf=0.001)',
          f'- Power: ' + ('disabled' if args.no_power else
                          'INA3221 module rails sampled during each timed pass'),
          f'- Clocks: {(clocks or {}).get("summary", "not recorded")}'
          + (f' ({clocks["policy"]})' if (clocks or {}).get('policy') else ''),
          (f'- Board idle: {quiet["busy_pct"]}% of all cores busy before the sweep, '
           f'loadavg {quiet["loadavg"]} ({quiet.get("policy", "")}). CPU-format rows '
           f'carry `foreign_cpu_pct`, the CPU other processes took during their '
           f'worst timed pass.' if quiet else '- Board idle: not recorded'),
          (f'- Cooldown: board held under {args.cooldown_temp}C ({cool_why}) before '
           f'each pair and each pass, max {args.cooldown_max}s wait'
           if args.cooldown_temp else f'- Cooldown: disabled ({cool_why})'),
          *([f'- Excluded by request: {", ".join(excluded)}. Not a board limit: '
             f'left out so every board in the comparison reports the same pairs.']
            if excluded else []),
          '- Stack: ' + ' | '.join(f'{k} {v}' for k, v in stack.items()
                                   if k in ('ultralytics', 'torch', 'tensorrt',
                                            'onnxruntime', 'cuda')),
          '', '## Board state', '',
          *md_table([{'field': k, 'before': before.get(k, ''), 'after': after.get(k, '')}
                     for k in sorted(set(before) | set(after))],
                    ['field', 'before', 'after']),
          '', '## Deployment results', '',
          'Latency is end to end at batch 1: preprocess + inference + NMS. `e2e_sd` is',
          'the spread BETWEEN pass means -- two formats closer together than that are',
          'not distinguishable by this run. `p90` follows the MLPerf single-stream',
          'convention and is the worst pass\'s p90. `foreign_cpu_pct` is how much of',
          'the board other processes took during the worst timed pass -- on a quiet',
          'board it is near zero, and a CPU row measured beside real load is not',
          'comparable to one that was not.', '']
    md += md_table(sorted(ok, key=lambda r: float(r.get('e2e_ms') or r.get(
                       'Inference time (ms/im)') or 1e9)),
                   ['Format', 'precision_requested', 'precision_applied',
                    'backend_device', 'Size (MB)', 'peak_rss_mb',
                    'metrics/mAP50(B)', 'metrics/mAP50-95(B)', 'nms_path',
                    'pre_ms', 'infer_ms', 'nms_ms',
                    'e2e_ms', 'e2e_sd', 'e2e_p90', 'fps_e2e',
                    'power_w', 'mJ/frame', 'FPS/W', 'foreign_cpu_pct', 'n_passes'])
    md += ['', '### Accuracy detail', '',
           'A row\'s mAP is only comparable to another row with the SAME `nms_path`.',
           'This checkpoint is an end2end model, so formats that can export the',
           'in-graph NMS branch do, and formats that cannot fall back to the raw head',
           'scored at conf=0.001 -- which keeps low-confidence boxes the in-graph NMS',
           'discards, and scores roughly 0.022 mAP50-95 higher for that reason alone.',
           '',
           *md_table(ok, ['Format', 'precision_requested', 'nms_path', 'output_shape',
                          'precision(B)', 'recall(B)', 'metrics/mAP50(B)',
                          'metrics/mAP50-95(B)', 'calibration_split']),
           '', '### Ultralytics-reported inference time (for comparison)', '',
           'The single-pass mean over the scored split that `benchmark()` returns, kept',
           'so this table can be lined up against the older reports. It excludes',
           'preprocessing and NMS and carries no dispersion; `e2e_ms` above is the',
           'number to quote.', '',
           *md_table(ok, ['Format', 'precision_requested',
                          'Inference time (ms/im)', 'FPS', 'e2e_ms', 'fps_e2e'])]
    if bad:
        md += ['', '## Pairs that produced no row', '',
               *md_table(bad, ['Format', 'precision_requested', 'backend_device',
                               'error', 'latency_error'])]
    md_path = out_dir / f'{slug}.md'
    md_path.write_text('\n'.join(md) + '\n', encoding='utf-8')
    return json_path, md_path


# --------------------------------------------------------------------------- cli


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--model', default=str(DEFAULT_MODEL))
    ap.add_argument('--data', default=str(DEFAULT_DATA))
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--device', default=None, help='default: cuda:0 on Jetson, else cpu')
    ap.add_argument('--no-pin-clocks', action='store_true',
                    help='do not pin clocks (jetson_clocks on a Jetson, the performance '
                         'governor on a Pi), and do not refuse to start on a board '
                         'whose clocks are free to move during the sweep')
    ap.add_argument('--no-load-check', action='store_true',
                    help='do not refuse to start on a board that something else is '
                         'already using; the report says the check was skipped')
    ap.add_argument('--max-idle-load', type=float, default=10.0, metavar='PCT',
                    help='most of the board, in percent of all cores, that may be '
                         'busy before the sweep starts (default 10)')
    ap.add_argument('--precisions', nargs='+', type=int, default=[32, 16, 8],
                    choices=[32, 16, 8])
    ap.add_argument('--formats', nargs='+', default=[], metavar='FMT')
    ap.add_argument('--skip', nargs='+', default=[], metavar='FMT')
    ap.add_argument('--skip-pair', nargs='+', default=[], metavar='FMT:BITS',
                    help='leave out one (format, precision), e.g. saved_model:8. For '
                         'a pair no board in the comparison can run: the TFLite INT8 '
                         'conversion peaks near 12 GB, which an 8 GB Orin Nano or a '
                         'Pi 5 cannot do, so measuring it on a 16 GB board would put '
                         'a row in the table that the other boards can only leave '
                         'blank. Excluded pairs are named in the report.')
    ap.add_argument('--no-resume', dest='resume', action='store_false',
                    help='start from scratch instead of continuing the partial run '
                         'beside the log. Resume is on by default; the partial is '
                         'deleted once a sweep writes its report, and archived rather '
                         'than reused when the model, device or pair list differ')
    ap.add_argument('--split', default='test', choices=['test', 'val'],
                    help='split the mAP column is scored on; default test')
    ap.add_argument('--calib-split', default='train', choices=['train', 'val', 'test'],
                    help='split INT8 calibration images come from; must not be --split')
    ap.add_argument('--int8-sigmoids', action='store_true',
                    help='TensorRT INT8: quantize the sigmoids too, which Ultralytics '
                         'keeps in FP32 (faster, slightly less accurate)')
    ap.add_argument('--out', default=str(HERE / 'result'))
    ap.add_argument('--timeout', type=int, default=3600,
                    help='seconds before one pair is killed')

    lat = ap.add_argument_group('deployment latency')
    lat.add_argument('--repeats', type=int, default=3,
                     help='independent timed passes per pair; the spread between them '
                          'is what says whether two formats really differ. 0 skips the '
                          'latency harness and leaves only benchmark()\'s own mean')
    lat.add_argument('--warmup', type=int, default=50,
                     help='frames pushed through and discarded before timing, to ramp '
                          'clocks and build the predictor. benchmark() does one')
    lat.add_argument('--latency-frames', type=int, default=64,
                     help='frames per timed pass, taken evenly across the scored split '
                          'and held decoded in memory. 64 x 3 passes puts p90 on solid '
                          'ground; raising it costs RAM on the smaller boards')
    lat.add_argument('--conf', type=float, default=0.25,
                     help='confidence threshold the TIMED passes run at, i.e. the '
                          'deployment operating point. Accuracy is scored separately '
                          'at conf=0.001 because that is what the mAP protocol fixes; '
                          'timing at 0.001 would charge deployment for an NMS no '
                          'deployment performs')
    lat.add_argument('--no-power', action='store_true',
                     help='skip INA3221 sampling even on a board that has rails')
    lat.add_argument('--cooldown-temp', default='auto',
                     help='wait for the hottest zone to fall to this (degrees C) before '
                          'each pair and each pass; 0 disables. Default "auto" reads the '
                          'board\'s idle temperature at startup and adds --cooldown-'
                          'margin, because a fixed number that sits below one board\'s '
                          'idle can never be reached. A back-to-back sweep measures its '
                          'later formats on a hotter board, and the order is fixed')
    lat.add_argument('--cooldown-margin', type=float, default=3.0,
                     help='degrees above idle that "auto" settles on')
    lat.add_argument('--cooldown-max', type=int, default=180,
                     help='give up waiting after this many seconds and run anyway')

    ap.add_argument('--worker-format', default='', help=argparse.SUPPRESS)
    ap.add_argument('--worker-precision', type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument('--backend-device', default='', help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.calib_split == args.split:
        raise SystemExit(f'--calib-split {args.calib_split} is the split being scored; '
                         f'INT8 would be calibrated on the images it is judged on.')
    for path in (args.model, args.data):
        if not Path(path).is_file():
            raise SystemExit(f'not found: {path}')
    # workers run with cwd=--out, so a relative path would resolve against the wrong dir
    args.model, args.data = str(Path(args.model).resolve()), str(Path(args.data).resolve())
    if args.worker_format:
        args.cooldown_temp, _ = resolve_cooldown(args.cooldown_temp,
                                                 args.cooldown_margin)
        return worker(args)

    board = board_name()
    slug = board_slug(board)
    args.device = args.device or ('cuda:0' if slug.startswith(('orin', 'jetson')) else 'cpu')
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data = data_for_split(args.data, args.split, out_dir, slug)
    table = export_table()
    unknown = [f for f in list(args.formats) + list(args.skip) if f not in table]
    if unknown:
        raise SystemExit(f'unknown format(s) {unknown}; known: {sorted(table)}')

    print(f'Board:   {board} ({slug})')
    print(f'Device:  {args.device} | imgsz {args.imgsz} | mAP split {args.split} '
          f'| INT8 calibration {args.calib_split}')
    # Pinned before anything else is read: jetson_clocks holds the rails high,
    # which lifts the idle temperature that the cooldown threshold is derived
    # from and changes the clocks the "before" board state is meant to describe.
    clocks = ensure_clocks(args, slug)
    quiet = ensure_quiet(args)
    stack, before = software(), device_state()
    # Resolved before any work heats the board, so "idle" means idle.
    args.cooldown_temp, cool_why = resolve_cooldown(args.cooldown_temp,
                                                    args.cooldown_margin)
    print(f'Power:   {before.get("power_mode", "unknown")} | GPU {before.get("gpu_mhz", "?")} MHz '
          f'| CPU {before.get("cpu_mhz", "?")} MHz')
    print('Stack:   ' + ' | '.join(f'{k} {stack.get(k, "absent")}' for k in
                                   ('ultralytics', 'torch', 'tensorrt', 'onnxruntime', 'cuda')))

    print('Hashing the scored split...', end=' ', flush=True)
    fingerprint = dataset_fingerprint(data, 'val')
    print(f'{fingerprint["images"]} images, sha256 {fingerprint["sha256"][:12]}')
    rails = [] if args.no_power else find_power_rails()
    print(f'Energy:  ' + (', '.join(n for n, _, _ in rails) if rails else
                          'no module rails; this board needs an external meter'))
    print(f'Latency: {args.repeats} pass(es) x {args.latency_frames} frames, '
          f'{args.warmup} warmup, end to end at batch 1, conf {args.conf}')
    print(f'Cooling: ' + (f'hold under {args.cooldown_temp}C ({cool_why}), '
                          f'max {args.cooldown_max}s' if args.cooldown_temp
                          else f'disabled ({cool_why})'))
    print(f'Output:  {out_dir}/{slug}.json')

    cuda_onnx = onnx_cuda()
    excluded = set()
    for item in args.skip_pair:
        fmt, _, bits = item.partition(':')
        if fmt not in table or not bits.isdigit():
            raise SystemExit(f'--skip-pair wants FMT:BITS, e.g. saved_model:8; got {item!r}')
        excluded.add((fmt, int(bits)))
    wanted = [a for a in (args.formats or sorted(table)) if a not in args.skip]
    pairs = [(a, b) for a in wanted for b in sorted(args.precisions, reverse=True)
             if (table[a]['cpu'] or table[a]['gpu']) and precision_supported(a, b)
             and (a, b) not in excluded]
    if excluded:
        print('\nExcluded: ' + ', '.join(f'{table[a]["name"]} {label(b)}'
                                         for a, b in sorted(excluded)))

    # Rows are checkpointed after every pair, so a sweep killed hours in -- by an
    # OOM on one greedy export, or by the terminal it was launched from -- carries
    # on from where it stopped instead of starting over.
    part_path = out_dir / f'{slug}.partial.jsonl'
    sig = signature(args, args.model, fingerprint)
    done_rows = load_partial(part_path, sig) if args.resume else []
    done = {(r.get('format_arg'), r.get('precision_bits')) for r in done_rows}
    if done_rows:
        print(f'Resuming: {len(done_rows)} pair(s) already measured in '
              f'{part_path.name}, {len(pairs) - len(done)} to go')
    if not part_path.exists() or not done_rows:
        part_path.write_text(json.dumps(sig) + '\n', encoding='utf-8')
    todo = [p for p in pairs if p not in done]
    print(f'\n{len(todo)} pair(s) to run\n')

    log_path = out_dir / f'{slug}.log'
    rows = list(done_rows)
    with log_path.open('a' if done_rows else 'w', encoding='utf-8') as log:
        for i, (arg, bits) in enumerate(todo, 1):
            entry, device = table[arg], pair_device(table[arg], args.device)
            real = backend_device(arg, device, cuda_onnx)
            head = f'[{i}/{len(todo)}] {entry["name"]} {label(bits)} (runs on {real})'
            print(f'=== {head} ===', flush=True)
            log.write(f'\n===== {head} =====\n')
            cool = cooldown(args.cooldown_temp, args.cooldown_max)
            if cool.get('waited_s'):
                print(f'  cooled {cool["waited_s"]}s to {cool["entry_c"]}C', flush=True)
            started = time.time()
            argv = [sys.executable, str(Path(__file__).resolve()),
                    '--worker-format', arg, '--worker-precision', str(bits),
                    '--model', str(args.model), '--data', str(data),
                    '--imgsz', str(args.imgsz), '--device', device,
                    '--backend-device', real,
                    '--calib-split', args.calib_split,
                    '--repeats', str(args.repeats), '--warmup', str(args.warmup),
                    '--latency-frames', str(args.latency_frames),
                    '--conf', str(args.conf),
                    '--cooldown-temp', str(args.cooldown_temp),
                    '--cooldown-max', str(args.cooldown_max)]
            if args.no_power:
                argv.append('--no-power')
            if args.int8_sigmoids:
                argv.append('--int8-sigmoids')
            # YOLO_AUTOINSTALL=false: Ultralytics pip-installs a missing
            # requirement mid-export by default, and a sweep that rewrites its own
            # environment while running is not one experiment. The 2026-09-18 run
            # did exactly that twice -- it pulled `executorch`, which took numpy
            # from 1.26.4 to 2.5.3 underneath every later pair, and `onnxruntime-gpu`,
            # whose CUDA kernels this GPU does not have, which is what failed the
            # ONNX FP16 and INT8 rows. A missing package is now a failed row naming
            # what to install, which is recoverable; a stack that changed halfway
            # through a sweep is not.
            env = dict(os.environ, YOLO_AUTOINSTALL='false')
            try:
                p = subprocess.run(argv, capture_output=True, text=True,
                                   timeout=args.timeout, cwd=str(out_dir), env=env)
                stdout, stderr, rc = p.stdout, p.stderr, p.returncode
            except subprocess.TimeoutExpired as e:
                stdout = e.stdout.decode('utf-8', 'replace') if isinstance(e.stdout, bytes) else (e.stdout or '')
                stderr, rc = f'killed after {args.timeout}s', None
            log.write(stdout + stderr)
            found = [json.loads(l[len(ROW_MARKER):]) for l in stdout.splitlines()
                     if l.startswith(ROW_MARKER)]
            if found:
                row = found[0]
            elif rc is not None and rc < 0:
                # A worker that dies on a signal prints no row and leaves whatever
                # it was logging as the last line, which is not the reason. The
                # TFLite INT8 conversion peaks past 12 GB and is killed here; say
                # so, instead of recording the last flatbuffer warning it emitted.
                row = {'Status❔': '❌',
                       'error': f'worker killed by signal {-rc} before producing a '
                                f'row. Almost always the OOM killer on this board: '
                                f'check `journalctl -k | grep -i "killed process"`. '
                                f'Exclude the pair with --skip-pair {arg}:{bits}.'}
            else:
                row = {'Status❔': '❌',
                       'error': (stderr.strip().splitlines()[-1][:300]
                                 if stderr.strip() else 'worker produced no row')}
            row.setdefault('Format', entry['name'])
            row.setdefault('precision_requested', label(bits))
            row.setdefault('backend_device', real)
            # Tag the row with the pair that produced it, so a resume knows what
            # is already done without re-deriving it from the display name.
            row['format_arg'], row['precision_bits'] = arg, bits
            row['cooldown'] = cool
            rows.append(row)
            with part_path.open('a', encoding='utf-8') as part:
                part.write(json.dumps(row, ensure_ascii=False) + '\n')
            lat = row.get('latency') or {}
            if row.get('latency_error') and not row.get('error'):
                row['Status❔'] = '⚠️'
            if lat.get('end_to_end_ms_mean') is not None:
                status = (f'{lat["end_to_end_ms_mean"]} +/- {lat["end_to_end_ms_sd_between_passes"]} ms '
                          f'e2e, p90 {lat["end_to_end_p90_ms"]} ms')
                if lat.get('mj_per_frame'):
                    status += f', {lat["mj_per_frame"]} mJ/frame'
            elif row.get('metrics/mAP50-95(B)') is not None and not row.get('error'):
                # --repeats 0 skips the timing harness, so the accuracy is the
                # only thing this pair produced; saying nothing looked like a hang.
                status = (f'mAP50-95 {row["metrics/mAP50-95(B)"]} '
                          f'({row.get("nms_path", "?")})')
            else:
                status = row.get('error') or row.get('latency_error') or ''
            print(f'  {row.get("Status❔", "❌")} {status}  ({time.time() - started:.0f}s)\n',
                  flush=True)

    json_path, md_path = write_report(args, out_dir, slug, board, rows, before,
                                      device_state(), stack, args.model, data,
                                      fingerprint, cool_why,
                                      [f'{table[a]["name"]} {label(b)}'
                                       for a, b in sorted(excluded)], clocks, quiet)
    part_path.unlink(missing_ok=True)      # the sweep completed; nothing to resume
    ok = sum(1 for r in rows if '✅' in str(r.get('Status❔', '')))
    print(f'{len(rows)} row(s), {ok} successful')
    print(f'JSON: {json_path}\nMD:   {md_path}\nLog:  {log_path}')


if __name__ == '__main__':
    main()
