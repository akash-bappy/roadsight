#!/usr/bin/env python3
"""Benchmark export formats on the deployment device, for the paper's edge table.

Run this ON the target board — Raspberry Pi 5, Jetson Orin Nano/NX — not on the
training machine. It validates every export format Ultralytics can build there
and writes one CSV + one Markdown table per run.

    python bench.py                                  # FP32 + FP16 + INT8
    python bench.py --model run/baseline/yolo26s/yolo26s/weights/best.pt
    python bench.py --precisions 32 8                # skip FP16
    python bench.py --format engine                  # one format only
    python bench.py --imgsz 640 --device cuda:0

WHY IT IS SHORT
---------------
Ultralytics' own benchmark() already loops every export format internally, wraps
each one in try/except so a failed export becomes a row rather than a crash, and
returns a table of Format / Status / Size / mAP50-95 / Inference time / FPS.
This script therefore does only the four things benchmark() does NOT do:

  1. calls it once per precision (FP32/FP16/INT8), since half= and int8= are flags
  2. records WHICH BOARD produced the numbers — without that the results are
     unusable in a multi-device table
  3. flattens the per-precision tables into one CSV plus a Markdown table
  4. resolves paths relative to this file, so it runs from any cwd

Anything beyond that belongs in the analysis, not here.

CAVEAT — no subprocess isolation
--------------------------------
benchmark() catches Python exceptions per format, so a failed export is recorded
and the sweep continues. It cannot catch a hard crash (segfault, OOM-killer),
which on constrained boards is a real possibility for TensorRT or OpenVINO
builds. If a format takes the whole process down, re-run the remaining ones with
`--format <name>`; the per-run output directory keeps whatever completed.

READING THE NUMBERS
-------------------
"Inference time (ms/im)" is model inference only — preprocessing and
postprocessing are excluded. That matters when comparing YOLO26 against the
others: its NMS-free head means its postprocessing is ~0.1ms where the YOLO
families spend 1.2-1.6ms, and that difference does not appear in this column.
For an end-to-end latency claim, add the postprocess figure from validation.

Method reference: https://docs.ultralytics.com/modes/benchmark
"""

import argparse
import csv
import platform
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = 'run/baseline/yolo26s/yolo26s/weights/best.pt'
DEFAULT_DATA = 'data/data.yaml'

# half= and int8= are booleans on benchmark(), so each precision is its own call.
PRECISIONS = {
    32: {},                    # baseline; no quantization flags
    16: {'half': True},
    8: {'int8': True},
}


def detect_board():
    """Identify the board so a results file can be attributed to hardware.

    Pi and Jetson both expose a device-tree model string; everything else falls
    back to the hostname. Without this, a CSV from an Orin Nano and one from a
    Pi 5 are indistinguishable once they leave the machine that made them.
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
    return p if p.is_absolute() else (ROOT_DIR / p).resolve()


def data_for_split(data, split, out_dir):
    """Return a data yaml that makes `benchmark()` evaluate on `split`.

    benchmark() cannot be told which split to use. Its validation call is a fixed
    argument list —

        results = exported_model.val(data=data, batch=1, imgsz=imgsz, plots=False,
                                     device=device, half=half, int8=int8,
                                     verbose=False, conf=0.001)

    — with no split= and no **kwargs (its own **kwargs go to export(), not val()), so
    val() falls back to default.yaml's `split: val`. Passing split= to benchmark()
    silently forwards it to the EXPORTER and changes nothing about what is scored.

    The only lever left is the yaml itself, so for a non-val split we write a copy whose
    `val:` key points at that split's images. This matters because the paper reports the
    held-out test split: without it, the edge table's mAP column would be validation
    while the accuracy table is test — an inconsistency worse than either alone.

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
    out = out_dir / f'data_{split}.yaml'
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    return out


def run(model, data, imgsz, device, precisions, fmt, split='test'):
    """Benchmark each precision and return flat rows tagged with precision/device."""
    from ultralytics.utils.benchmarks import benchmark

    rows = []
    for bits in precisions:
        label = 'INT8' if bits == 8 else f'FP{bits}'
        print(f'\n=== {label} | imgsz={imgsz} | device={device} | split={split} ===', flush=True)
        try:
            # model is passed as Path (benchmark() annotates it that way); data
            # is a str, which is what it expects for the yaml.
            df = benchmark(model=Path(model), data=str(data), imgsz=imgsz,
                           device=device, format=fmt, **PRECISIONS[bits])
        except Exception as e:
            # Only reached if benchmark() itself fails (bad model, missing data),
            # not for a single bad export — those are rows inside df.
            print(f'  {label} FAILED: {type(e).__name__}: {e}')
            rows.append({'Format': '(all)', 'precision': label, 'device': device,
                         'error': f'{type(e).__name__}: {e}'})
            continue
        for rec in df.to_dicts():
            # benchmark()'s frame carries a blank-named index column (' '); it is
            # a per-call row number, so it is meaningless once precisions are
            # concatenated. Drop it rather than emit an unnamed CSV field.
            rec.pop(' ', None)
            rec['precision'] = label
            rec['device'] = device
            rec['imgsz'] = imgsz
            rows.append(rec)
    return rows


def write_outputs(rows, out_dir, board, model, data, imgsz):
    """Write results.csv and results.md. CSV for analysis, md to paste into notes."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Union of keys, order-preserving — benchmark()'s metric column name varies by
    # task (mAP50-95 for detect), so the schema is not hardcoded.
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)

    csv_path = out_dir / 'results.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

    import ultralytics
    md = [
        f'# Benchmark — {board}',
        '',
        f'- Date: {datetime.now().isoformat(timespec="seconds")}',
        f'- Board: {board}',
        f'- Platform: {platform.platform()} / {platform.machine()}',
        f'- Model: {model}',
        f'- Data: {data}',
        f'- imgsz: {imgsz}',
        f'- Ultralytics: {ultralytics.__version__}',
        '',
        'Inference time is model inference only — pre/postprocessing excluded.',
        '',
        '| ' + ' | '.join(fields) + ' |',
        '|' + '---|' * len(fields),
    ]
    for r in rows:
        md.append('| ' + ' | '.join(str(r.get(k, '')).replace('|', r'\|') for k in fields) + ' |')
    md_path = out_dir / 'results.md'
    md_path.write_text('\n'.join(md) + '\n', encoding='utf-8')
    return csv_path, md_path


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
    ap.add_argument('--out', default='run/bench',
                    help='parent dir; a timestamped subdir is created per run')
    args = ap.parse_args()

    model, data = resolve(args.model), resolve(args.data)
    if not model.is_file():
        raise SystemExit(f'model not found: {model}')
    if not data.is_file():
        raise SystemExit(f'data yaml not found: {data}')

    board = detect_board()
    slug = board_slug(board)
    # Jetson has CUDA; Pi does not. Guessing wrong wastes a long run, so the
    # default follows the detected board and can always be overridden.
    device = args.device or ('cuda:0' if slug.startswith(('orin', 'jetson')) else 'cpu')

    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    out_dir = resolve(args.out) / f'{stamp}_{slug}_{model.parent.parent.name}_{args.split}'
    eval_data = data_for_split(data, args.split, out_dir)

    print(f'Board:   {board}')
    print(f'Device:  {device}')
    print(f'Model:   {model}')
    print(f'Split:   {args.split}')
    print(f'Formats: {args.format or "all"} | precisions: {args.precisions}')

    rows = run(model, eval_data, args.imgsz, device, args.precisions, args.format)
    if not rows:
        raise SystemExit('no results produced')
    for r in rows:
        r['split'] = args.split

    csv_path, md_path = write_outputs(rows, out_dir, board, model, data, args.imgsz)

    ok = sum(1 for r in rows if '✅' in str(r.get('Status❔', '')))
    print(f'\n{len(rows)} row(s), {ok} successful')
    print(f'CSV: {csv_path}')
    print(f'MD:  {md_path}')


if __name__ == '__main__':
    main()
