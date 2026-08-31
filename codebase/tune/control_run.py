"""Stage 3 control arm: run it, then decompose the tuning result.

Written to run on a LOCAL workstation (RTX 6000 class), not on Roihu. There is no
Slurm, no module load and no billing here -- one GPU, one training run.

    python tune/control_run.py --prepare     # regenerate the baseline file only (CPU)
    python tune/control_run.py               # prepare, train the control, decompose
    python tune/control_run.py --decompose   # just re-print the table from what exists

WHAT IT ANSWERS
---------------
--verify measured the tuned configuration 0.0184 mAP50-95 BELOW the untuned
baseline on test. That number bundles two different changes, because the tuned
and baseline runs disagree on three fixed args as well as on the seven searched
ones (batch 32 vs 16, close_mosaic 10 vs 0, optimizer AdamW vs auto). This script
trains the missing middle arm -- the tuned recipe with NO searched
hyperparameters -- and splits the total into the part owed to the recipe and the
part owed to the search. See tune/control.yaml for the full argument.

WHY --prepare EXISTS
--------------------
tune_optuna.py's untuned_reference() reads run/recipe/<model>/eval.json, and
`run/` is gitignored (it is an output tree; on Roihu it was a 31 GB symlink into
/scratch). So that file does not survive a clone. The numbers in it do: they are
tracked in result/recipe_eval_table.csv, the model-zoo evaluation carried over
from the RTX 2080 Ti runs. --prepare rebuilds the JSON from the CSV so --verify
can find it. It trains nothing.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent      # codebase/tune
CODEBASE = HERE.parent                      # codebase

BASELINE_CSV = CODEBASE / 'result/recipe_eval_table.csv'
TUNED_VERIFY = CODEBASE / 'tune/result/tpe-screened/verify.json'
CONTROL_OUT = CODEBASE / 'tune/result/tpe-screened/control_verify.json'
CONTROL_PARAMS = HERE / 'control.yaml'
METRICS = ('mAP50', 'mAP50-95', 'precision', 'recall')


def model_stem():
    """The model --verify will train, so the baseline row matches the arm."""
    cfg = yaml.safe_load((HERE / 'tune.yaml').read_text(encoding='utf-8'))
    return Path((cfg.get('train') or {}).get('model', 'yolo11s.pt')).stem


def prepare(stem):
    """Rebuild run/recipe/<stem>/eval.json from the tracked CSV. Trains nothing."""
    if not BASELINE_CSV.exists():
        raise SystemExit(f'baseline table missing: {BASELINE_CSV}')
    rows = [r for r in csv.DictReader(BASELINE_CSV.open()) if r['model'] == stem]
    if not rows:
        raise SystemExit(f'no {stem} rows in {BASELINE_CSV}')

    num = lambda v: float(v) if v not in (None, '') else None
    doc = {'model': stem, 'family': rows[0].get('family'),
           'epochs': int(rows[0]['epochs']), 'primary_head': rows[0]['head'],
           'source': f'derived from {BASELINE_CSV.relative_to(CODEBASE)} by '
                     f'tune/control_run.py --prepare; the model-zoo recipe '
                     f'evaluation carried over from the RTX 2080 Ti runs. No '
                     f'training was rerun to produce it.',
           'splits': {r['split']: {r['head']: {m: num(r[m]) for m in METRICS}}
                      for r in rows}}
    out = CODEBASE / 'run/recipe' / stem / 'eval.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2), encoding='utf-8')
    print(f'[prepare] wrote {out}')
    for split, block in doc['splits'].items():
        row = next(iter(block.values()))
        print(f"           {split:<5} mAP50 {row['mAP50']:.4f}  "
              f"mAP50-95 {row['mAP50-95']:.4f}")
    return out


def run_control():
    """--verify with an empty params file: the tuned recipe, minus the search."""
    cmd = [sys.executable, str(HERE / 'tune_optuna.py'),
           '--verify', '--params', str(CONTROL_PARAMS)]
    print(f'[control] {" ".join(cmd)}\n')
    rc = subprocess.call(cmd, cwd=CODEBASE)
    if rc != 0:
        raise SystemExit(f'--verify failed (rc={rc}); nothing decomposed')

    # verify.json lands in the study dir; copy it aside before anything
    # overwrites it, since the TUNED arm's copy shares that filename.
    cfg = yaml.safe_load((HERE / 'tune.yaml').read_text(encoding='utf-8'))
    opt = cfg['optuna']
    d = Path(opt['dir'])
    src = (d if d.is_absolute() else CODEBASE / d) / opt['study'] / 'verify.json'
    if not src.exists():
        raise SystemExit(f'--verify reported success but {src} is missing')
    CONTROL_OUT.parent.mkdir(parents=True, exist_ok=True)
    CONTROL_OUT.write_text(src.read_text(encoding='utf-8'), encoding='utf-8')
    print(f'\n[control] archived to {CONTROL_OUT}')


def _baseline(stem, split):
    p = CODEBASE / 'run/recipe' / stem / 'eval.json'
    block = json.loads(p.read_text(encoding='utf-8'))['splits'][split]
    return next(iter(block.get('metrics', block).values()))


def decompose(stem):
    """baseline -> control -> tuned, and the two deltas that separate them."""
    missing = [p for p in (TUNED_VERIFY, CONTROL_OUT) if not p.exists()]
    if missing:
        raise SystemExit('cannot decompose, missing: '
                         + ', '.join(str(p) for p in missing))
    tuned = json.loads(TUNED_VERIFY.read_text(encoding='utf-8'))
    ctrl = json.loads(CONTROL_OUT.read_text(encoding='utf-8'))

    # From tuning_gain.py, re-declared rather than imported (importing runs it).
    NOISE_FLOOR = 0.032

    for split in ('val', 'test'):
        base = _baseline(stem, split)
        print(f'\n=== {split} ===')
        print(f"{'metric':<11}{'baseline':>10}{'control':>10}{'tuned':>10}"
              f"{'d_recipe':>10}{'d_search':>10}{'d_total':>10}")
        for m in METRICS:
            b, c, t = base.get(m), ctrl[split].get(m), tuned[split].get(m)
            if None in (b, c, t):
                continue
            print(f'{m:<11}{b:>10.4f}{c:>10.4f}{t:>10.4f}'
                  f'{c - b:>+10.4f}{t - c:>+10.4f}{t - b:>+10.4f}')

    b = _baseline(stem, 'test')['mAP50-95']
    c, t = ctrl['test']['mAP50-95'], tuned['test']['mAP50-95']
    print(f'\nOn test mAP50-95, the {t - b:+.4f} total splits into '
          f'{c - b:+.4f} from the recipe and {t - c:+.4f} from the search.')
    if max(abs(c - b), abs(t - c), abs(t - b)) < NOISE_FLOOR:
        print(f'Every term is inside the {NOISE_FLOOR} split-to-split standard '
              f'deviation, so this attributes the direction of the change, not a '
              f'significant effect. A single run per arm cannot do more; the '
              f'paired k-fold in kfold/kfold_tuning_paired.py is the tighter test.')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prepare', action='store_true',
                    help='rebuild the baseline eval.json from the tracked CSV, then stop')
    ap.add_argument('--decompose', action='store_true',
                    help='re-print the table from existing results, train nothing')
    args = ap.parse_args()

    stem = model_stem()
    if args.decompose:
        return decompose(stem)
    prepare(stem)
    if args.prepare:
        return
    run_control()
    decompose(stem)


if __name__ == '__main__':
    main()
