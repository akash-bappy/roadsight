"""Coarse local grid search around trial 89 -- the "old school" method, run after
GA (Ultralytics' genetic tuner), TPE (Optuna) and Ray+ASHA all converged on the
same answer: no configuration beats the default recipe by more than this
project's own measurement noise (todo.md, FINAL status 2026-09-09).

    .venv/bin/python codebase/tune/tune_gridsearch.py --dry-run
    .venv/bin/python codebase/tune/tune_gridsearch.py
    .venv/bin/python codebase/tune/tune_gridsearch.py --shard 0/2   # on GPU 0 \\
    .venv/bin/python codebase/tune/tune_gridsearch.py --shard 1/2   # on GPU 1, in parallel
    .venv/bin/python codebase/tune/tune_gridsearch.py --summarize   # after it finishes (CPU)

WHY THESE THREE FACTORS, NOT A FULL GRID OVER ALL SEVEN
--------------------------------------------------------
A grid needs at least 3 levels per factor to see curvature at all, and
3**7 = 2187 points at the measured ~27 min/point (5-fold J, tune.yaml's own
5.44 min/fold figure) is on the order of 1,000 GPU-hours -- not finishable on
the two local RTX 6000 Ada cards, and it is exactly the search todo.md's
"Literature check" section (2026-09-08) already argues against: three
independent global methods (GA, TPE, Ray/ASHA -- stage2b.md) already covered
that space and none found a signal above noise. A fourth global search was
explicitly ranked last there.

The three grid factors are the ones with the most convergent evidence across
those three searches (tuning.md §2a-post's cross-method table):

  - translate  the ONLY factor that agrees in sign with the PB screen AND all
               three searches (screen -0.049, TPE rho -0.426, GA -0.228,
               Ray -0.371 -- every one negative).
  - momentum   ME-active in the screen and fANOVA's #2 factor (0.2400, after
               lr0), though its sign flips between the screen (negative) and
               two of three searches (TPE +0.367, GA +0.497 -- positive). A
               fixed grid resolves that disagreement directly instead of
               trusting whichever sampler got there first.
  - bgr        the strongest PB effect and the only one to clear the stricter
               SME margin (-0.09279). TPE independently drove it to ~0.001,
               matching the screen's direction -- but GA's search "found its
               best at iteration 8 and never left that neighbourhood"
               (stage2b.md Run 2), so the region above 0 was never seriously
               sampled by an adaptive method. This grid samples it on purpose.

lr0, flipud, degrees and mosaic (the other three of the seven screened factors)
are held fixed at trial 89's exact selected.yaml values: lr0 because it was
already directly swept on its own (lr0_cliff.py, result/lr0-upper/) and found
to plateau near its ceiling rather than needing a grid; flipud and degrees
because fANOVA ranks them lowest of the seven (0.0735, 0.0079); mosaic sits
in between but a 3-factor grid is already the practical ceiling for "coarse"
on local hardware -- widening it to 4 factors at 3 levels is 81 points, roughly
1.8x the wall-clock budget below.

WHAT THIS ANSWERS THAT TPE/GA/RAY DID NOT
-------------------------------------------
All three prior searches are adaptive: they concentrate samples where the
sampler currently believes the optimum is. That is exactly the failure mode
tuning.md §2.1-2.2 documents for the genetic tuner, and todo.md §2a-post item 4
measures it directly for all three methods (GA sampled the screen's
flagged-bad half of `momentum` in 93% of its trials and of `mosaic` in only 1%).
A FIXED, exhaustive grid cannot do that: every corner of this local cube gets
exactly one measurement regardless of where any sampler thinks the optimum is,
at the cost of being unable to cover more than 3 dimensions at this budget.

BUILT-IN SANITY CHECK
----------------------
One grid point IS trial 89 itself (bgr, momentum and translate all at their
exact `selected.yaml` values). This project trains at seed=0,
deterministic=true, so tuning.md's own finding is that re-running an identical
configuration reproduces its fitness exactly. That point's J should equal
trial 89's recorded 0.42349 (search) / 0.42373 (replicate seed). If it does
not, this script's train_cfg has drifted from tune_optuna.py's and nothing
else in the grid should be trusted until that is found.

OBJECTIVE
---------
Identical to the TPE search's: `optuna.objective` in tune.yaml (5-fold mean of
the last 10 epochs' mAP50-95), via the same fold_datasets/train_one/
score_curve tune_optuna.py uses -- so every point here is directly comparable
to every trial the searches already produced, and to the measured 0.0088
fold-mean noise floor and 0.032 test-split noise floor.

EXPECTED OUTCOME, STATED BEFORE RUNNING (todo.md's own predeclaration habit)
------------------------------------------------------------------------------
Given the PB/DSD screens' curvature test (lack-of-fit F=4725, pb_screening.md
§12) and three prior methods already finding nothing past noise, the most
likely result is that every cell in this cube sits within the search's own
fold-to-fold spread of trial 89. A cell that beats 0.42349 by more than 0.0088
(the fold-mean noise floor) is a candidate worth replicating at an independent
seed (todo.md Stage 3's own bar), not a result on its own -- exactly the
distinction that separated trial 89's search value from its verified test gain.
"""
import argparse
import itertools
import json
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tune_optuna as T  # noqa: E402

# The four of the seven screened factors held fixed, at trial 89's exact values
# -- run/tune-optuna/RoadSight-optuna-yolo26n-musgd-screened/selected.yaml.
FIXED = {
    'lr0': 0.009995000700128539,
    'flipud': 0.10516001606114805,
    'degrees': 19.884886958191853,
    'mosaic': 0.2228859060432153,
}

# name -> levels. The MIDDLE level of each is trial 89's exact value, so the
# centre cell of this cube reproduces trial 89 -- see the sanity-check note
# above. The outer levels are chosen per-factor, not symmetrically: bgr and
# translate both have a screen-predicted direction (toward 0) worth testing
# past 0 in case the corner-averaged PB effect is non-monotonic; momentum's
# high level is Ultralytics' own MuSGD default (0.937) rather than an arbitrary
# step, so the grid also answers "does the vendor default beat trial 89 on
# momentum alone".
GRID = {
    'bgr':       [0.0, 0.0008772584818788343, 0.30],
    'momentum':  [0.85, 0.895005007293198, 0.937],
    'translate': [0.0, 0.15077912824636716, 0.35],
}

TRIAL_89_J = 0.42349          # recorded search-seed J for the centre cell
NOISE_FLOOR_FOLD = 0.0088     # FOLD_STD/sqrt(5), tune_optuna.py's own constant


def grid_points():
    names = list(GRID)
    for combo in itertools.product(*(GRID[n] for n in names)):
        yield dict(zip(names, combo))


def _point_key(point):
    return json.dumps(point, sort_keys=True)


def summarize(out):
    results_path = out / 'grid_results.jsonl'
    if not results_path.exists():
        raise SystemExit(f'no results yet: {results_path}')
    rows = [json.loads(l) for l in results_path.read_text(encoding='utf-8').splitlines() if l]
    rows.sort(key=lambda r: r['J'], reverse=True)
    print(f'{len(rows)} points scored, {len(list(grid_points()))} in the full grid\n')
    print(f"{'bgr':>10}{'momentum':>10}{'translate':>10}{'J':>10}{'fold_sd':>10}")
    for r in rows:
        p = r['point']
        print(f"{p['bgr']:>10.4f}{p['momentum']:>10.4f}{p['translate']:>10.4f}"
              f"{r['J']:>10.5f}{r['fold_std']:>10.5f}")
    best = rows[0]
    gain = best['J'] - TRIAL_89_J
    print(f"\nbest cell J = {best['J']:.5f} at {best['point']}")
    print(f"trial 89     J = {TRIAL_89_J:.5f} (search-seed)")
    print(f"delta        = {gain:+.5f}  vs fold-mean noise floor {NOISE_FLOOR_FOLD:.4f}")
    if abs(gain) < NOISE_FLOOR_FOLD:
        print('Inside the noise floor -- not a demonstrated improvement over trial 89.')
    else:
        print('Outside the noise floor -- a candidate. Per todo.md Stage 3, it still '
              'needs replication at an independent seed before it means anything.')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=None)
    ap.add_argument('--name', default='tune-gridsearch',
                    help='output dir name under tune/result/')
    ap.add_argument('--shard', default=None,
                    help='I/N -- train only every Nth point, offset I (0-indexed). '
                         'Run 0/2 and 1/2 on two GPUs to split the grid in half.')
    ap.add_argument('--keep-weights', action='store_true')
    ap.add_argument('--dry-run', action='store_true',
                    help='print the resolved grid, train nothing')
    ap.add_argument('--summarize', action='store_true',
                    help='print a sorted table from existing results, train nothing')
    args = ap.parse_args()

    out = T.CODEBASE / 'tune' / 'result' / args.name
    if args.summarize:
        return summarize(out)

    cfg, opt, train_cfg, _ = T.load_config(args.config)
    points = list(grid_points())
    if args.shard:
        i, n = (int(x) for x in args.shard.split('/'))
        points = points[i::n]

    out.mkdir(parents=True, exist_ok=True)
    results_path = out / 'grid_results.jsonl'

    print(f'=== grid search: {list(GRID)} @ {[len(v) for v in GRID.values()]} levels '
          f'= {len(list(grid_points()))} points total, {len(points)} in this shard ===')
    for n, levels in GRID.items():
        print(f'  {n:<10} {levels}')
    print(f'  fixed (trial 89): {FIXED}')
    print(f'  objective: {opt.get("objective")}')

    if args.dry_run:
        (out / 'resolved_grid.json').write_text(
            json.dumps({'grid': GRID, 'fixed': FIXED,
                        'n_points': len(list(grid_points()))}, indent=2),
            encoding='utf-8')
        print(f'\ndry run -- wrote {out / "resolved_grid.json"}, trained nothing')
        return

    device = T.resolve_device()
    datasets = T.fold_datasets(opt.get('objective', {}) or {}, train_cfg)

    already = set()
    if results_path.exists():
        for line in results_path.read_text(encoding='utf-8').splitlines():
            if line:
                already.add(_point_key(json.loads(line)['point']))

    for idx, point in enumerate(points):
        key = _point_key(point)
        if key in already:
            print(f'[{idx + 1}/{len(points)}] {point} -- already scored, skipping')
            continue
        hyp = {**FIXED, **point}
        tag_name = '_'.join(f'{k}{v:.4g}' for k, v in point.items())
        trial_dir = out / 'points' / tag_name
        print(f'\n[{idx + 1}/{len(points)}] {point}')

        scores, started = {}, time.time()
        for fold, data in datasets:
            tag = 'single' if fold is None else f'fold_{fold}'
            s, _curve, best_pt = T.train_one(hyp, data, trial_dir / tag,
                                             train_cfg, opt, device)
            scores[tag] = s
            print(f'    {tag}: {s:.5f}', flush=True)
            if best_pt and not args.keep_weights:
                shutil.rmtree(Path(best_pt).parent, ignore_errors=True)

        J = statistics.fmean(scores.values())
        sd = statistics.stdev(scores.values()) if len(scores) > 1 else 0.0
        rec = {'point': point, 'hyp': hyp, 'J': J, 'fold_std': sd,
               'fold_scores': scores, 'n_folds': len(scores),
               'duration_s': round(time.time() - started, 1)}
        with open(results_path, 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(rec) + '\n')
        print(f'  -> J = {J:.5f}  (fold sd {sd:.5f}, {(time.time() - started) / 60:.1f} min)')

    print(f'\ndone. results under {results_path}')
    print('Comparable to a TPE trial value: same folds, same reduction, same seed.')
    print(f'Sanity check: the centre cell should read ~{TRIAL_89_J:.5f}. '
          f'Run --summarize to see the sorted table.')


if __name__ == '__main__':
    main()
