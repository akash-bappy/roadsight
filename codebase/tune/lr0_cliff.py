"""Locate the lr0 cliff: J against lr0 at the design's CENTRE, everything else fixed.

    .venv/bin/python codebase/tune/lr0_cliff.py --worker 0 --n-workers 2

The completed PB screen (pb_screening.md §7.3) showed 45% of factorial rows never
trained and attributed it almost entirely to `lr0`: 84% collapse at its low level
(1e-5) against 6% at its high (1e-2). A two-level design proves the cliff exists
somewhere in between and cannot say where, so it cannot say what the lower bound
should become. This measures that directly.

Method. Take the design's centre point -- every other factor at its geometric or
arithmetic midpoint, exactly the configuration rows 64-67 trained -- and sweep
lr0 alone over a half-decade log grid. The same `fold_datasets` and `train_one`
the screen used, the same 5-fold objective, so a number here is comparable to a
screen row's J without qualification. The centre's own lr0 (3.16e-4) is already
measured four times over (J = 0.2326, sd 0.00227) and is not retrained; it is
plotted from the screen and acts as this sweep's built-in consistency check.

What this does and does not establish. It locates the cliff AT THE CENTRE. The
screen's collapse rate is over corners, where interactions can move the edge, so
the bound chosen from this should carry margin rather than sit on the measured
knee. That is a stated limitation, not an oversight: measuring the cliff at every
corner is the 64-run screen again, which is what the bound exists to make
affordable.

Results append to result/lr0-cliff/points.jsonl (one JSON per grid point, safe to
resume -- a point already present is skipped).
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tune_optuna as T  # noqa: E402

GRID = [1.0e-5, 3.16e-5, 1.0e-4, 1.0e-3, 3.16e-3, 1.0e-2]
CENTRE_LR0 = 3.16e-4      # already measured by the screen's 4 centre replicates

# Grid used to test whether the stage-2b winner is TRUNCATED by lr0's upper
# bound. The search put trial 89 at lr0 = 0.009995, i.e. 0.999 of the bound, and
# todo.md 2b says to treat a factor sitting on a boundary as a flat direction
# rather than a result. Nothing above 1e-2 has ever been measured here. The
# 1e-2 point is deliberately included and is NOT new information: it should
# reproduce trial 89's J, and is this sweep's consistency check.
ABOVE_GRID = [1.0e-2, 1.78e-2, 3.16e-2, 5.62e-2, 1.0e-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--grid', default=None,
                    help='comma-separated lr0 values, or "above" for ABOVE_GRID')
    ap.add_argument('--base', choices=('centre', 'best'), default='centre',
                    help='hold the other factors at the design centre (default) or '
                         'at the best COMPLETE trial of optuna.study')
    ap.add_argument('--n-workers', type=int, default=1)
    ap.add_argument('--config', default=None)
    args = ap.parse_args()

    cfg, opt, train_cfg, _space = T.load_config(args.config)
    pb = T.pb_settings(cfg, opt)
    design = T.load_design(cfg, opt, train_cfg, pb, write=False)
    names = design['factors']
    levels = {n: (design['levels'][n]['low'], design['levels'][n]['centre'],
                  design['levels'][n]['high']) for n in names}
    centre_hyp = T.hyp_from_row(levels, names, [0] * len(names))

    # `--base best` sweeps lr0 around the SEARCH WINNER instead of the design
    # centre. That is the configuration whose truncation is actually in question:
    # a centre-config sweep answers "where does training fail", which is what the
    # lower bound needed, but the upper bound has to be tested where the optimum
    # actually sits, because lr0 interacts (pb_screening.md 9.4).
    base_hyp, base_label = centre_hyp, 'design centre'
    if args.base == 'best':
        import json as _json
        tj = T.study_dir(opt) / 'trials.json'
        if not tj.exists():
            raise SystemExit(f'{tj} not found -- run --export first')
        comp = [t for t in _json.loads(tj.read_text(encoding='utf-8'))
                if t.get('state') == 'COMPLETE' and t.get('value') is not None]
        if not comp:
            raise SystemExit('no COMPLETE trials in the study')
        best = max(comp, key=lambda t: t['value'])
        searched = list(T.load_config(args.config)[3])
        base_hyp = {k: best[k] for k in searched if k in best}
        base_label = f"trial {best['number']} (J={best['value']:.5f})"
        print(f'[lr0] base = {base_label}: '
              + '  '.join(f'{k}={v:.4g}' for k, v in sorted(base_hyp.items())))

    grid = GRID
    if args.grid == 'above':
        grid = ABOVE_GRID
    elif args.grid:
        grid = [float(x) for x in args.grid.split(',') if x.strip()]

    out_dir = T.CODEBASE / 'tune' / 'result' / (
        'lr0-cliff' if args.base == 'centre' and not args.grid else 'lr0-upper')
    out_dir.mkdir(parents=True, exist_ok=True)
    points_path = out_dir / 'points.jsonl'

    seen = set()
    if points_path.exists():
        for line in points_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                seen.add(round(json.loads(line)['lr0'], 12))

    mine = [v for k, v in enumerate(grid)
            if k % max(args.n_workers, 1) == args.worker % max(args.n_workers, 1)]
    todo = [v for v in mine if round(v, 12) not in seen]
    device = T.resolve_device()
    print(f'[lr0] worker {args.worker}/{args.n_workers} on cuda:{device}; '
          f'centre lr0={CENTRE_LR0:g} already known from the screen')
    print(f'[lr0] base {base_label}\n[lr0] grid {grid}\n[lr0] this worker: {todo}')

    for lr0 in todo:
        hyp = dict(base_hyp)
        hyp['lr0'] = float(lr0)
        datasets = T.fold_datasets(opt.get('objective', {}) or {}, train_cfg)
        tag_dir = out_dir / f'lr0_{lr0:.2e}'
        scores, started = {}, time.time()
        for fold, data in datasets:
            tag = 'single' if fold is None else f'fold_{fold}'
            s, _curve, best_pt = T.train_one(hyp, data, tag_dir / tag,
                                             train_cfg, opt, device)
            scores[tag] = s
            # Same policy as the screen's `pb.keep_weights: false`: the
            # deliverable is J, nothing downstream reads a sweep checkpoint, and
            # 30 fold-trains at ~10 MB each is ~300 MB of dead weight. Omitting
            # this the first time cost exactly that.
            if best_pt:
                shutil.rmtree(Path(best_pt).parent, ignore_errors=True)
            print(f'  lr0={lr0:.3e} {tag}: {s:.5f}', flush=True)
        vals = list(scores.values())
        J = sum(vals) / len(vals)
        rec = {'lr0': float(lr0), 'J': J,
               'fold_scores': scores, 'n_folds': len(vals),
               'duration_s': round(time.time() - started, 1),
               'worker': args.worker, 'base': base_label}
        with open(points_path, 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(rec) + '\n')
        print(f'[lr0] lr0={lr0:.3e}  J={J:.5f}  '
              f'({(time.time()-started)/60:.1f} min)', flush=True)

    print(f'[lr0] worker {args.worker} done')


if __name__ == '__main__':
    main()
