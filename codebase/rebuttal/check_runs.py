"""Check every run of a control_train.py stream: paper protocol kept, finished, no divergence.

Per run: args.yaml has epochs 100, batch 16, imgsz 640, seed, deterministic and the stream's
overrides; results.csv has 100 epochs, no non-finite loss, and no validation mAP collapse to 0
after the best epoch (the RTX 4500 RT-DETR-l rerun did this at epoch 36). Exit 1 on any problem.

    python rebuttal/check_runs.py --stream rtx6000      # from codebase/
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from control_train import CB, STREAMS, T  # noqa: E402

STEMS = {f: c['stem'] for f, c in T.load_config()['families'].items()}

EXPECT = {'epochs': 100, 'batch': 16, 'imgsz': 640, 'deterministic': True}


def check(project, family, variant, arm, ov):
    n = STEMS[family].format(v=variant) + (f'-{arm}' if arm else '')
    d = CB / 'run' / project / n / n
    if not (d / 'args.yaml').exists():
        return n, ['no args.yaml (not trained)']
    a = yaml.safe_load((d / 'args.yaml').read_text())
    bad = [f'{k}={a.get(k)!r}, want {v!r}' for k, v in {**EXPECT, 'seed': 0, **ov}.items()
           if k in a and a[k] != v and not (isinstance(v, float) and math.isclose(a[k], v))]
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(d / 'results.csv'))]
    if len(rows) != 100:
        bad.append(f'{len(rows)} epochs logged')
    losses = [k for k in rows[0] if k.startswith('train/')]
    nan = [r['epoch'] for r in rows if any(not math.isfinite(float(r[k])) for k in losses)]
    if nan:
        bad.append(f'non-finite train loss at epochs {nan[:5]}')
    m = [float(r['metrics/mAP50-95(B)']) for r in rows]
    best = max(range(len(m)), key=m.__getitem__)
    if min(m[best:]) < 0.05:
        bad.append(f'val mAP collapses after best epoch {best + 1}')
    if not (CB / 'run' / project / n / 'eval.json').exists():
        bad.append('no eval.json')
    return n, bad + [f'ok: best epoch {best + 1}, val {m[best]:.3f}'] * (not bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stream', choices=STREAMS, default='rtx6000')
    fail = 0
    for job in STREAMS[ap.parse_args().stream]:
        n, msgs = check(*job)
        fail += not msgs[-1].startswith('ok')
        print(f'{job[0]}/{n}: ' + '; '.join(msgs))
    print('ALL OK' if not fail else f'{fail} run(s) with problems')
    sys.exit(1 if fail else 0)


if __name__ == '__main__':
    main()
