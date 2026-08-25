"""The tuned-vs-untuned comparison table, on ONE evaluation standard.

    python tuning_gain.py            # write JSON + Markdown to result/
    python tuning_gain.py --print    # just show the table

WHY THIS EXISTS
---------------
The tuning gain used to be quoted as a single number -- test split, one-to-many
head -- against a baseline quoted the same way, while the search objective was
reported on a different split through a different head. Read across those two
cells the tuned model appears to LOSE, because val->test is worth ~0.033
mAP50-95 here and one2one->one2many ~0.009, together more than double the gain.
Both models are therefore scored on all four cells and the table shows every one.

THE THIRD ROW IS THE POINT
--------------------------
The published baseline (run/recipe/yolo26n) trained with cos_lr OFF; the tuned
checkpoint trained with cos_lr ON, and cos_lr is NOT one of the searched
parameters -- it is fixed in tune/tune.yaml (`train.cos_lr`). So the raw
difference bundles the search with a schedule change. run/recipe/yolo26n-coslr
is the control: the published recipe, unchanged, with cos_lr turned on. `search`
is measured against it, and is the number the tuning claim rests on.

`patience` also differs between the two published runs (100 vs 20) but is inert:
both completed 100/100 epochs, so early stopping never fired for either.

NO LaTeX
--------
This writes JSON and Markdown only. tuning_gain.json is the source of record and
is what the knowledge graph reads; the paper's table is authored from there, not
generated here. tuning_gain.md is the same numbers for a human to read.

NOTE: this describes the YOLO26n experiment. The deployment gate now carries
yolo11s forward, and these tables are pending regeneration against it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULT_DIR = HERE / 'result'

# Sources of record. Each is a run that already exists; nothing here trains.
UNTUNED = HERE / 'run/recipe/yolo26n/eval.json'
CONTROL = HERE / 'run/recipe/yolo26n-coslr/eval.json'
TUNED = HERE / 'season/tune_verify.json'

# kfold.yaml -- split-to-split std over the 17-run sweep. A delta smaller
# than this is a tie. The k-fold fold std is the tighter, paired reference.
NOISE_FLOOR = 0.032
FOLD_STD = 0.0196

CELLS = [('val', 'one2one'), ('val', 'one2many'),
         ('test', 'one2one'), ('test', 'one2many')]
HEAD_LABEL = {'one2one': 'one-to-one', 'one2many': 'one-to-many'}


def _cell(doc, split, head, metric):
    """One metric from an eval.json, tolerating both layouts it ships in."""
    s = doc['splits'][split]
    return (s.get('metrics', s))[head][metric]


def collect() -> dict:
    untuned = json.loads(UNTUNED.read_text())
    tuned = json.loads(TUNED.read_text())
    control = json.loads(CONTROL.read_text()) if CONTROL.exists() else None

    rows = []
    for split, head in CELLS:
        row = {'split': split, 'head': head}
        for metric in ('mAP50', 'mAP50-95'):
            u = _cell(untuned, split, head, metric)
            t = tuned[f'{split}/{head}'][metric]
            c = _cell(control, split, head, metric) if control else None
            row[metric] = {
                'untuned': u, 'control': c, 'tuned': t,
                'total': t - u,
                'schedule': (c - u) if c is not None else None,
                'search': (t - c) if c is not None else None,
            }
        rows.append(row)

    return {
        'note': 'tuned vs untuned yolo26n on one evaluation standard; '
                'control isolates cos_lr, which is not a searched parameter',
        'arms': {
            'untuned': 'run/recipe/yolo26n -- the published recipe, cos_lr off',
            'control': 'run/recipe/yolo26n-coslr -- the published recipe with '
                       'cos_lr on; cos_lr is fixed in tune/tune.yaml, not searched',
            'tuned': 'trial 27 of the sweep, verified on both splits',
        },
        'deltas': {
            'schedule': 'control - untuned; the cos_lr schedule change alone',
            'search': 'tuned - control; the 22 searched parameters alone, and '
                      'the number the tuning claim rests on',
            'total': 'tuned - untuned; schedule and search together',
        },
        'sources': {'untuned': str(UNTUNED), 'control': str(CONTROL) if control else None,
                    'tuned': str(TUNED)},
        'thresholds': {'noise_floor': NOISE_FLOOR, 'kfold_fold_std': FOLD_STD},
        'cells': rows,
    }


def _table(data: dict, metric: str) -> list[str]:
    has_control = data['sources']['control'] is not None
    head = ['Split', 'Head', 'Untuned']
    if has_control:
        head += ['+cos_lr', 'Tuned', 'Delta schedule', 'Delta search', 'Delta total']
    else:
        head += ['Tuned', 'Delta total']

    out = ['| ' + ' | '.join(head) + ' |',
           '|' + '---|' * len(head)]
    for row in data['cells']:
        m = row[metric]
        cells = [row['split'].capitalize(), HEAD_LABEL[row['head']],
                 f"{m['untuned']:.4f}"]
        if has_control:
            cells += [f"{m['control']:.4f}", f"{m['tuned']:.4f}",
                      f"{m['schedule']:+.4f}", f"{m['search']:+.4f}",
                      f"{m['total']:+.4f}"]
        else:
            cells += [f"{m['tuned']:.4f}", f"{m['total']:+.4f}"]
        out.append('| ' + ' | '.join(cells) + ' |')
    return out


def render_md(data: dict) -> str:
    src = data['sources']
    out = ['# Tuning gain -- tuned vs untuned YOLO26n',
           '',
           'Generated by `codebase/tuning_gain.py`; do not edit by hand. '
           'Source of record: `codebase/result/tuning_gain.json`.',
           '',
           f"- Untuned: `{Path(src['untuned']).relative_to(HERE)}` (cos_lr off)"]
    if src['control']:
        out.append(f"- Control: `{Path(src['control']).relative_to(HERE)}` "
                   '(same recipe, cos_lr on)')
    out += [f"- Tuned: `{Path(src['tuned']).relative_to(HERE)}` (trial 27)",
            f"- Noise floor (split-to-split std, 17-run sweep): {NOISE_FLOOR}",
            f"- k-fold fold std (the tighter, paired reference): {FOLD_STD}",
            '',
            'Both models are scored on all four split x head cells, because '
            'val->test and one2one->one2many are each worth more than the gain '
            'being measured. Reading a tuned number from one cell against an '
            'untuned number from another is what made the tuned model look worse.',
            '',
            '`cos_lr` is fixed in `tune/tune.yaml`, not searched, and the two '
            'published runs differ on it. `Delta schedule` is that change alone, '
            '`Delta search` is the 22 searched parameters alone, and it is the '
            'latter the tuning claim rests on.',
            '',
            '## mAP50-95',
            '']
    out += _table(data, 'mAP50-95')
    out += ['', '## mAP50', '']
    out += _table(data, 'mAP50')
    return '\n'.join(out) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--print', dest='show', action='store_true',
                    help='print the table and exit without writing')
    args = ap.parse_args()

    data = collect()

    print(f"{'cell':<18}{'untuned':>9}{'control':>9}{'tuned':>9}"
          f"{'schedule':>10}{'search':>9}{'total':>9}")
    for row in data['cells']:
        m = row['mAP50-95']
        f = lambda v: f'{v:>+9.4f}' if v is not None else f"{'--':>9}"
        print(f"{row['split'] + '/' + row['head']:<18}{m['untuned']:>9.4f}"
              f"{(m['control'] if m['control'] is not None else float('nan')):>9.4f}"
              f"{m['tuned']:>9.4f}{f(m['schedule'])[:10]:>10}{f(m['search'])}"
              f"{m['total']:>+9.4f}")

    if args.show:
        print()
        print(render_md(data))
        return

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / 'tuning_gain.json').write_text(
        json.dumps(data, indent=2), encoding='utf-8')
    (RESULT_DIR / 'tuning_gain.md').write_text(render_md(data), encoding='utf-8')
    print(f"\nwritten: {RESULT_DIR / 'tuning_gain.json'}"
          f"\n         {RESULT_DIR / 'tuning_gain.md'}")


if __name__ == '__main__':
    main()
