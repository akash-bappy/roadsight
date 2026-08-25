"""The model-zoo comparison table (tab:ol-main), generated rather than hand-typed.

    python model_zoo_table.py                 # val split -- what the paper reports
    python model_zoo_table.py --split test    # reproduces the previous hand-written table
    python model_zoo_table.py --print         # show the .tex without writing

WHY VALIDATION
--------------
The zoo is the instrument that SELECTS the configuration carried forward, so it
reports the validation split. Choosing among candidates on test would reuse the
final evaluation set for selection, which is the optimistic bias the section
already cites. The test estimate for the configuration actually carried forward
is reported once, in tuning_gain.py's table.

This matters here rather than being a formality: on validation YOLO26n is last of
the three nano candidates on both mAP50 and mAP50-95, and on test it is first on
both. The split flips the ranking, not the metric.

WHY GENERATED
-------------
This table is 12 rows x 17 configurations. It was maintained by hand, which is
how it came to report a different split from the text that cites it. Every other
results table in the paper is generated; this one now is too.

Params, GFLOPs and Batch are properties of the network and of the training run,
not of the evaluation split, so they are held as constants below and carried
across unchanged. Batch is the batch actually used after the OOM-halving retry,
which is why several entries are below the requested 16.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parent / 'paper' / 'fig' / 'results'
RECIPE = HERE / 'run/recipe'

FAMILIES = [('YOLOv8', 'yolov8', ['n', 's', 'm', 'l', 'x']),
            ('YOLO11', 'yolo11', ['n', 's', 'm', 'l', 'x']),
            ('YOLO26', 'yolo26', ['n', 's', 'm', 'l', 'x']),
            ('RT-DETR', 'rtdetr-', ['l', 'x'])]

# Instantiated 3-class values; independent of the evaluation split.
PARAMS = {'yolov8n': 3.01, 'yolov8s': 11.14, 'yolov8m': 25.86, 'yolov8l': 43.63,
          'yolov8x': 68.16, 'yolo11n': 2.59, 'yolo11s': 9.43, 'yolo11m': 20.06,
          'yolo11l': 25.31, 'yolo11x': 56.88, 'yolo26n': 2.50, 'yolo26s': 9.95,
          'yolo26m': 21.78, 'yolo26l': 26.18, 'yolo26x': 58.82,
          'rtdetr-l': 32.81, 'rtdetr-x': 67.31}
GFLOPS = {'yolov8n': 8.20, 'yolov8s': 28.65, 'yolov8m': 79.07, 'yolov8l': 165.41,
          'yolov8x': 258.13, 'yolo11n': 6.44, 'yolo11s': 21.55, 'yolo11m': 68.20,
          'yolo11l': 87.28, 'yolo11x': 195.46, 'yolo26n': 5.78, 'yolo26s': 22.51,
          'yolo26m': 74.74, 'yolo26l': 93.14, 'yolo26x': 208.54,
          'rtdetr-l': 108.00, 'rtdetr-x': 232.34}
# Batch actually used, after the OOM-halving retry.
BATCH = {'yolov8n': 16, 'yolov8s': 16, 'yolov8m': 16, 'yolov8l': 16, 'yolov8x': 8,
         'yolo11n': 16, 'yolo11s': 16, 'yolo11m': 16, 'yolo11l': 4, 'yolo11x': 8,
         'yolo26n': 16, 'yolo26s': 16, 'yolo26m': 16, 'yolo26l': 8, 'yolo26x': 8,
         'rtdetr-l': 8, 'rtdetr-x': 8}

CLS = {'R': 'roundabout', 'T': 't_intersection', 'X': 'x_intersection'}


def models():
    return [pre + s for _, pre, scales in FAMILIES for s in scales]


def load(split: str) -> dict:
    out = {}
    for m in models():
        doc = json.loads((RECIPE / m / 'eval.json').read_text())
        head = doc.get('primary_head', 'one2many')
        blk = doc['splits'][split]
        blk = blk.get('metrics', blk)
        e = blk.get(head) or next(iter(blk.values()))
        p, r = e['precision'], e['recall']
        pc = e.get('per_class', {})
        out[m] = {
            'mAP50': e['mAP50'], 'mAP50-95': e['mAP50-95'],
            'precision': p, 'recall': r,
            'f1': 2 * p * r / (p + r) if (p + r) else 0.0,
            **{k: pc.get(v, {}).get('mAP50-95') for k, v in CLS.items()},
            'time': e['speed_ms']['inference'],
        }
    return out


def _fmt3(v):
    """.799 -- three decimals, no leading zero, as the table has always printed."""
    return f'{v:.3f}'.lstrip('0') if v is not None else '--'


# (label, key, formatter, lower-is-better, blank line before)
ROWS = [
    ('Params (M)', 'params', lambda v: f'{v:.2f}', None, False),
    ('GFLOPs', 'gflops', lambda v: f'{v:.2f}', None, False),
    ('Batch', 'batch', lambda v: f'{v:d}', None, False),
    (r'mAP$_{50}$', 'mAP50', _fmt3, False, True),
    (r'mAP$_{50:95}$', 'mAP50-95', _fmt3, False, False),
    ('Precision', 'precision', _fmt3, False, False),
    ('Recall', 'recall', _fmt3, False, False),
    ('F1 score', 'f1', _fmt3, False, False),
    (r'R mAP$_{50:95}$', 'R', _fmt3, False, True),
    (r'T mAP$_{50:95}$', 'T', _fmt3, False, False),
    (r'X mAP$_{50:95}$', 'X', _fmt3, False, False),
    ('Time (ms)', 'time', lambda v: f'{v:.2f}', True, True),
]


def render(data: dict, split: str) -> str:
    static = {'params': PARAMS, 'gflops': GFLOPS, 'batch': BATCH}
    ms = models()
    n_img = {'val': (210, 465), 'test': (229, 467)}[split]

    L = [f'% table_baseline_results -- generated by codebase/model_zoo_table.py; '
         'do not edit by hand.',
         f'% Source of record: codebase/result/model_zoo_{split}.json',
         f'% {split} split ({n_img[0]} images, {n_img[1]} instances), primary head per '
         'model (one2many for YOLO26).',
         '% Params/GFLOPs/Batch are split-independent and carried as constants.',
         r'\begin{tabular}{lccccccccccccccccc}', r'\toprule',
         '& ' + ' & '.join(rf'\multicolumn{{{len(s)}}}{{c}}{{\textbf{{{n}}}}}'
                           for n, _, s in FAMILIES) + r' \\',
         r'\cmidrule(lr){2-6}\cmidrule(lr){7-11}\cmidrule(lr){12-16}\cmidrule(l){17-18}',
         r'\textbf{Metric}']
    for _, _, scales in FAMILIES:
        L.append('& ' + ' & '.join(scales))
    L[-1] += r' \\'
    L.append(r'\midrule')

    for label, key, fmt, lower, gap in ROWS:
        if gap:
            L.append(r'\addlinespace')
        vals = {m: (static[key][m] if key in static else data[m][key]) for m in ms}
        best = None
        if lower is not None:
            present = {m: v for m, v in vals.items() if v is not None}
            best = (min if lower else max)(present, key=present.get)
        L.append(label)
        for _, pre, scales in FAMILIES:
            cells = []
            for s in scales:
                m = pre + s
                txt = fmt(vals[m]) if vals[m] is not None else '--'
                cells.append(rf'\textbf{{{txt}}}' if m == best else txt)
            L.append('& ' + ' & '.join(cells))
        L[-1] += r' \\'

    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--split', default='val', choices=('val', 'test'))
    ap.add_argument('--print', dest='show', action='store_true')
    args = ap.parse_args()

    data = load(args.split)
    tex = render(data, args.split)
    if args.show:
        print(tex)
        return
    (HERE / 'result').mkdir(parents=True, exist_ok=True)
    (HERE / 'result' / f'model_zoo_{args.split}.json').write_text(
        json.dumps({'split': args.split, 'models': data}, indent=2))
    for d in (HERE / 'result', PAPER_DIR):
        d.mkdir(parents=True, exist_ok=True)
        (d / 'table_baseline_results.tex').write_text(tex, encoding='utf-8')
    print(f'written ({args.split}): {PAPER_DIR / "table_baseline_results.tex"}')


if __name__ == '__main__':
    main()
