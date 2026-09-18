#!/usr/bin/env python3
"""Benchmark export formats on the deployment board, for the paper's edge table.

Run this ON the target board (Raspberry Pi 5, Jetson Orin Nano/NX), not on the
training machine. It wraps Ultralytics' stock benchmark mode --
https://docs.ultralytics.com/modes/benchmark -- and writes one JSON and one
Markdown report per board.

    python bench.py                              # FP32 + FP16 + INT8, all formats
    python bench.py --precisions 32              # FP32 only
    python bench.py --formats engine onnx        # a chosen subset

The measurement is benchmark()'s own: one export, one validation, no repeats and
no warmup, on the board in whatever power state it is in. Everything this file
adds is something benchmark() cannot do for itself:

  * SCORE ON THE TEST SPLIT. benchmark() has no split argument -- its val() call
    is a fixed argument list -- so it always scores `val:`. The paper reports the
    held-out test split, so the yaml is rewritten with `val:` pointing at it.
  * DON'T CALIBRATE INT8 ON THE SCORED IMAGES. The exporter draws calibration
    images from the same yaml, which after the rewrite is the test split, so
    `--calib-split` (default train) names the calibration set explicitly.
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
  * RECORD THE BOARD AND THE STACK. Power mode, clocks and temperatures before
    and after, plus the library versions. Two boards on different TensorRT builds
    are not comparable, and a latency attributed to the wrong power mode is worse
    than no latency at all.

Results are named after the board (`result/orin-nx.json`), so a re-run replaces
that board's report rather than accumulating directories nobody prunes.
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
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / 'best.pt'
DEFAULT_DATA = HERE.parent / 'data' / 'data.yaml'
ROW_MARKER = '@@BENCH_ROW@@'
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


def software():
    """Versions of everything that can move a latency number."""
    from importlib.metadata import PackageNotFoundError, version
    out = {'python': platform.python_version()}
    for name in ('ultralytics', 'torch', 'torchvision', 'tensorrt', 'onnxruntime',
                 'onnxruntime-gpu', 'openvino', 'MNN', 'ncnn', 'tensorflow', 'numpy'):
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
    temps = []
    for zone in sorted(Path('/sys/class/thermal').glob('thermal_zone*')):
        kind, milli = read(zone / 'type'), read(zone / 'temp')
        if kind and milli:
            temps.append(f'{kind} {int(milli) / 1000:.1f}C')
    if temps:
        st['thermal'] = '; '.join(temps)
    return st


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


# ------------------------------------------------------------------------ worker


def worker(args):
    """Benchmark one (format, precision) pair and print one JSON row."""
    from ultralytics.utils import LOGGER
    from ultralytics.utils.benchmarks import benchmark

    bits = args.worker_precision
    # INT8 calibration images come from the exporter's own split selector, which
    # reaches it through benchmark's **kwargs. Without this it would calibrate on
    # the very images the mAP is then measured on.
    extra = {'split': args.calib_split} if bits == 8 else {}

    tap = io.StringIO()
    handler = logging.StreamHandler(tap)
    LOGGER.addHandler(handler)
    try:
        df = benchmark(model=Path(args.model), data=str(args.data), imgsz=args.imgsz,
                       device=args.device, format=args.worker_format,
                       **precision_kwargs(bits), **extra)
        rows = df.to_dicts()
        row = rows[0] if rows else {}
        row.pop(' ', None)
    except Exception as e:
        row = {'Status❔': '❌', 'error': f'{type(e).__name__}: {e}'}
    finally:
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
    applied = TRT_PRECISION_RE.search(logged)
    row['precision_requested'] = label(bits)
    row['precision_applied'] = applied.group(1) if applied else ''
    row['calibration_split'] = args.calib_split if bits == 8 else ''
    row['backend_device'] = args.backend_device or args.device
    if not row.get('error'):
        failed = BENCH_FAIL_RE.search(logged)
        if failed:
            row['error'] = failed.group(1).strip()[:300]
    print(ROW_MARKER + json.dumps(row), flush=True)


# ------------------------------------------------------------------------ report


def md_table(rows, columns):
    out = ['| ' + ' | '.join(columns) + ' |', '|' + '---|' * len(columns)]
    for r in rows:
        out.append('| ' + ' | '.join(str(r.get(c, '') or '-') for c in columns) + ' |')
    return out


def signature(args, model):
    """What makes two runs the same experiment.

    A partial file that does not match this is a different sweep, and merging it
    would put two experiments in one table -- worse than losing the partial. The
    weights are hashed rather than named: a re-exported best.pt at the same path
    is not the same model.
    """
    return {'model_md5': hashlib.md5(Path(model).read_bytes()).hexdigest(),
            'imgsz': args.imgsz, 'split': args.split,
            'calib_split': args.calib_split, 'device': args.device,
            'precisions': sorted(args.precisions),
            'formats': sorted(args.formats), 'skip': sorted(args.skip),
            'skip_pairs': sorted(args.skip_pair)}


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
        print(f'  previous partial was a different sweep; archived it and starting over')
        return []
    return rows


def write_report(args, out_dir, slug, board, rows, before, after, stack, model,
                 data, excluded=()):
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    record = {
        'board': board, 'slug': slug, 'date': stamp,
        'model': str(model), 'model_md5': hashlib.md5(Path(model).read_bytes()).hexdigest(),
        'data': str(data),
        'settings': {'imgsz': args.imgsz, 'split': args.split,
                     'calibration_split': args.calib_split,
                     'device_requested': args.device,
                     'precisions': [label(b) for b in args.precisions],
                     'formats': list(args.formats) or 'all',
                     'skipped': list(args.skip), 'timeout_s': args.timeout,
                     'excluded_pairs': list(excluded),
                     'protocol': 'ultralytics benchmark(), one pass per pair',
                     'autoinstall': 'disabled (YOLO_AUTOINSTALL=false) so the sweep '
                                    'cannot change its own dependencies mid-run'},
        'software': stack,
        'device_state': {'before': before, 'after': after},
        'rows': rows,
    }
    json_path = out_dir / f'{slug}.json'
    json_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')

    ok = [r for r in rows if '✅' in str(r.get('Status❔', ''))]
    bad = [r for r in rows if r not in ok]
    md = [f'# Edge benchmark: {board}', '', f'- Date: {stamp}',
          f'- Model: `{Path(model).name}` (md5 {record["model_md5"][:12]})',
          f'- imgsz {args.imgsz} | mAP split: {args.split} | INT8 calibration: '
          f'{args.calib_split} | device: {args.device}',
          f'- Protocol: Ultralytics `benchmark()`, one export and one validation '
          f'per pair, no repeats and no warmup',
          *([f'- Excluded by request: {", ".join(excluded)}. Not a board limit: '
             f'left out so every board in the comparison reports the same pairs.']
            if excluded else []),
          f'- Stack: ' + ' | '.join(f'{k} {v}' for k, v in stack.items()
                                    if k in ('ultralytics', 'torch', 'tensorrt',
                                             'onnxruntime', 'cuda')),
          '', '## Board state', '',
          *md_table([{'field': k, 'before': before.get(k, ''), 'after': after.get(k, '')}
                     for k in sorted(set(before) | set(after))],
                    ['field', 'before', 'after']),
          '', '## Results', '']
    md += md_table(sorted(ok, key=lambda r: float(r.get('Inference time (ms/im)') or 1e9)),
                   ['Format', 'precision_requested', 'precision_applied',
                    'backend_device', 'Size (MB)', 'peak_rss_mb', 'precision(B)',
                    'recall(B)', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)',
                    'Inference time (ms/im)', 'FPS'])
    if bad:
        md += ['', '## Pairs that produced no row', '',
               *md_table(bad, ['Format', 'precision_requested', 'backend_device', 'error'])]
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
    ap.add_argument('--out', default=str(HERE / 'result'))
    ap.add_argument('--timeout', type=int, default=1800,
                    help='seconds before one pair is killed')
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
    if args.worker_format:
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

    stack, before = software(), device_state()
    print(f'Board:   {board} ({slug})')
    print(f'Device:  {args.device} | imgsz {args.imgsz} | mAP split {args.split} '
          f'| INT8 calibration {args.calib_split}')
    print(f'Power:   {before.get("power_mode", "unknown")} | GPU {before.get("gpu_mhz", "?")} MHz '
          f'| CPU {before.get("cpu_mhz", "?")} MHz')
    print(f'Stack:   ' + ' | '.join(f'{k} {stack.get(k, "absent")}' for k in
                                    ('ultralytics', 'torch', 'tensorrt', 'onnxruntime', 'cuda')))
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
    sig = signature(args, args.model)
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
            started = time.time()
            argv = [sys.executable, str(Path(__file__).resolve()),
                    '--worker-format', arg, '--worker-precision', str(bits),
                    '--model', str(args.model), '--data', str(data),
                    '--imgsz', str(args.imgsz), '--device', device,
                    '--backend-device', real,
                    '--calib-split', args.calib_split]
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
            rows.append(row)
            with part_path.open('a', encoding='utf-8') as part:
                part.write(json.dumps(row, ensure_ascii=False) + '\n')
            status = row.get('Inference time (ms/im)') or row.get('error', '')
            print(f'  {row.get("Status❔", "❌")} {status}  ({time.time() - started:.0f}s)\n',
                  flush=True)

    json_path, md_path = write_report(args, out_dir, slug, board, rows, before,
                                      device_state(), stack, args.model, data,
                                      [f'{table[a]["name"]} {label(b)}'
                                       for a, b in sorted(excluded)])
    part_path.unlink(missing_ok=True)      # the sweep completed; nothing to resume
    ok = sum(1 for r in rows if '✅' in str(r.get('Status❔', '')))
    print(f'{len(rows)} row(s), {ok} successful')
    print(f'JSON: {json_path}\nMD:   {md_path}\nLog:  {log_path}')


if __name__ == '__main__':
    main()
