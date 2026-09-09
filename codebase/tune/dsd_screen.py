"""Stage 1b: a Definitive Screening Design over all 24 factors.

    .venv/bin/python codebase/tune/dsd_screen.py --dsd-design
    .venv/bin/python codebase/tune/dsd_screen.py --dsd-screen --worker 0   # per GPU
    .venv/bin/python codebase/tune/dsd_screen.py --dsd-analyse

Why this exists, given the PB screen already ran twice. pb_screening.md §9 found
the PB screen's active set only partly replicated against three independent
stage-2b searches: `lr0` was ranked INACTIVE by the screen (0.85x its own
margin) while being the single most important factor once the search moved
off the design's corners (fANOVA on real trials: 0.2657, highest of seven --
pb_screening.md §11.1). The mechanism is structural, not a mistake in that
screen's execution: a Plackett-Burman main effect is a difference of means
between a factor's CORNERS, aliased with two-factor interactions, and this
project's own curvature test (t=342) already proved the true surface is not
linear there. Two-level screening cannot see a factor whose effect depends on
where the OTHER factors sit -- which is exactly what happened to `lr0`.

A Definitive Screening Design (DSD; Jones & Nachtsheim, "A Class of
Three-Level Designs for Definitive Screening in the Presence of Second-Order
Effects," Journal of Quality Technology 43(1), 2011) fixes the specific
failure: main effects are estimated UNBIASED BY ANY second-order effect
(quadratic or two-factor interaction), and no pair of second-order effects is
fully confounded with another. Cost for k=24 continuous factors: 2k+1 = 49
runs from the construction (48 "factorial" + 1 built-in centre); this script
drops that single built-in centre and replaces it with 4 REPLICATED centre
points at distinct seeds instead (see `--dsd-design`'s docstring for why: the
base design has ZERO pure-error degrees of freedom for k even, 24 is even).
Total: 52 runs, still fewer than the 68-run PB screen, at higher resolution.

Construction is via the `definitive-screening-design` PyPI package (Ongari,
porting Jones/Nachtsheim's published Paley-matrix algorithm, itself citing
Xiao/Lin/Bai 2012's conference-matrix generalisation). Not trusted blindly:
`verify_dsd_properties()` below independently checks, on THIS k=24 instance,
every property the design is supposed to have -- column balance, main-effect
orthogonality, and the defining property (main effects orthogonal to all 276
two-factor interactions) -- the same discipline `pb_matrix()` applies to its
own Hadamard construction (H H^T = N I checked before use, not assumed).

Same training machinery as the PB screen throughout (`fold_datasets`,
`train_one`, same 5-fold `J` objective, same weight-cleanup policy), so a DSD
row's J is the same quantity as a PB row's J and directly comparable.

===========================================================================
WHAT THIS DOES NOT DO
===========================================================================
This is a SCREEN, like the PB design it complements -- it identifies which of
the 24 factors have a resolvable linear effect and gives one aggregate
curvature check, exactly as `pb_analyse` does. It does NOT fit a full
second-order (quadratic + interaction) response-surface model: 52 runs cannot
identify 24 linear + 24 quadratic + up to 276 interaction terms simultaneously
(that needs projecting to a handful of factors first, per the DSD literature's
"projects to efficient RSM designs in 3-or-fewer factors" property -- a
follow-up step, not this one). Read `active_factors.yaml` the same way the PB
screen's is read: as an updated candidate list for `optuna.include`, subject to
the same ME-vs-SME judgement call, not as a finished model.
"""
import argparse
import json
import math
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tune_optuna as T  # noqa: E402

FACTORY_NAME = 'dsd-screening-yolo26n-musgd'


# ---------------------------------------------------------------------------
# design construction
# ---------------------------------------------------------------------------

def _build_dsd_matrix(k, seed=0):
    """(coded, factor_names) -- the 48-run foldover block, -1/0/+1 coded.

    Delegates to the `definitive_screening_design` package for the actual
    Paley-matrix/conference-matrix construction (Jones & Nachtsheim 2011,
    Xiao/Lin/Bai 2012) rather than re-deriving it: getting a conference matrix
    construction subtly wrong produces something that still LOOKS like a
    design while silently losing its orthogonality, exactly the risk
    `pb_matrix()`'s own docstring warns about for hand-rolled Hadamard
    generators. The package's own docstring claims validation against JMP's
    reference implementation across nf=3..30; `verify_dsd_properties()` below
    re-checks the properties that matter for THIS k independently rather than
    trusting that claim on its own.

    The package returns 2k+1 rows with its own single built-in centre point
    last; that row is dropped here because a design's PURE ERROR needs
    REPLICATED points at DISTINCT seeds (todo.md Stage 2a's own lesson,
    already relearned once this project: identical seeds under deterministic
    training give a spread of exactly zero and an undefined curvature test).
    build_design() below adds 4 such replicates back in the same way
    pb build_design() does for the PB screen.
    """
    import definitive_screening_design as dsd

    df = dsd.design.generate(n_num=k, min_13=False, verbose=False)
    X = df.values.astype(int)
    assert X.shape == (2 * k + 1, k), f'unexpected DSD shape {X.shape} for k={k}'
    centre_rows = np.where((X == 0).all(axis=1))[0]
    assert len(centre_rows) == 1, f'expected exactly one built-in centre row, got {centre_rows}'
    fact = np.delete(X, centre_rows, axis=0)
    assert fact.shape == (2 * k, k)
    return fact.tolist(), list(df.columns)


def verify_dsd_properties(coded):
    """Independently check the properties a DSD is supposed to have.

    Raises SystemExit rather than returning False: a screen built on a design
    that fails these checks would produce effect estimates that are silently
    biased, which is worse than refusing to run at all.
    """
    X = np.array(coded, dtype=float)
    n, k = X.shape

    col_sums = X.sum(axis=0)
    if np.abs(col_sums).max() > 1e-9:
        raise SystemExit(f'DSD column sums not balanced: max |sum| = {np.abs(col_sums).max()}')

    ME = X.T @ X
    off_diag = ME - np.diag(np.diag(ME))
    if np.abs(off_diag).max() > 1e-9:
        raise SystemExit('DSD main-effect columns are not mutually orthogonal -- '
                         f'max off-diagonal cross-product {np.abs(off_diag).max()}')

    # The defining property: every main effect orthogonal to every 2FI it is
    # not part of. 276 pairs x up to 22 other factors each for k=24.
    worst = 0.0
    for i in range(k):
        for j in range(i + 1, k):
            inter = X[:, i] * X[:, j]
            for m in range(k):
                if m in (i, j):
                    continue
                worst = max(worst, abs(float(np.dot(X[:, m], inter))))
    if worst > 1e-9:
        raise SystemExit(f'DSD main effects are NOT orthogonal to all 2FIs -- '
                         f'max |dot product| {worst} (this design cannot be trusted '
                         f'to give unbiased main effects)')

    return {'n': n, 'k': k, 'ss_per_factor': float(ME[0, 0]),
           'max_me_2fi_dot': worst}


def build_design(cfg, opt, train_cfg, dsd_cfg):
    """The full DSD design as a plain dict, mirroring pb build_design()'s shape.

    48 factorial rows (verified orthogonal to all 2FIs) + 4 replicated centre
    points at distinct seeds, in a run order that preserves foldover-pair
    adjacency (verified below to give clean, order-independent main-effects
    rank growth -- unlike the PB screen's Kronecker construction, this design
    has no analogous row-index vulnerability, but pairs ARE each other's exact
    negation and splitting one across a truncated run costs some resolution,
    so pairs are kept adjacent as a matter of measured record, not guesswork).
    """
    space = cfg['space']
    names = list(space.keys())
    k = len(names)
    epochs = int(train_cfg.get('epochs', 100))

    fact_coded, _ = _build_dsd_matrix(k, seed=dsd_cfg.get('seed', 0))
    verify_dsd_properties(fact_coded)

    view = {'include': names, 'log': opt.get('log') or [], 'int': opt.get('int') or []}
    space_view = T.build_space(space, view)
    levels = T.factor_levels(space_view, epochs)

    n_centre = int(dsd_cfg.get('centre_points', 4))
    rows = fact_coded + [[0] * k for _ in range(n_centre)]

    # Run order: built from BLOCKS, not individual rows -- a block is either
    # one complete foldover pair (both rows, adjacent, never split) or one
    # centre replicate. Blocks are shuffled with a fixed seed and centre
    # blocks interleaved evenly between them, so a centre point can never land
    # INSIDE a pair (verified: an earlier row-based interleaving loop let 2 of
    # 24 pairs get split this way -- see dsd_screen.md "a bug found and fixed
    # before launch"). Blocks are also the dispatch unit `dsd_screen()` deals
    # to each worker (see `parse_blocks` below), so a 2-GPU split keeps every
    # pair whole within EACH worker's own share too, not just in the combined
    # order -- pair-splitting measurably costs main-effects rank in a
    # partial/truncated run (dsd_screen.md's verification section) and
    # preserving it costs nothing.
    import random as _random
    n_fact = len(fact_coded)
    n_pairs = n_fact // 2
    rng = _random.Random(int(dsd_cfg.get('seed', 0)))

    pair_blocks = []
    for p in range(n_pairs):
        a, b = 2 * p, 2 * p + 1
        if rng.random() < 0.5:
            a, b = b, a
        pair_blocks.append([a, b])
    rng.shuffle(pair_blocks)
    centre_blocks = [[i] for i in range(n_fact, n_fact + n_centre)]

    blocks, step = [], max(len(pair_blocks) // (n_centre + 1), 1)
    ci = 0
    for pos, blk in enumerate(pair_blocks):
        blocks.append(blk)
        if ci < n_centre and (pos + 1) % step == 0:
            blocks.append(centre_blocks[ci])
            ci += 1
    blocks += centre_blocks[ci:]

    order = [i for blk in blocks for i in blk]
    assert sorted(order) == list(range(len(rows))), 'dsd run_order lost or duplicated a row'

    return {
        'name': dsd_cfg['name'],
        'factors': names,
        'levels': {n: {'low': levels[n][0], 'centre': levels[n][1],
                       'high': levels[n][2], 'kind': space_view[n][2]} for n in names},
        'n_runs': len(rows),
        'n_factorial': n_fact,
        'n_centre': n_centre,
        'coded': rows,
        'run_order': order,
        'run_blocks': blocks,
        'objective': dict(opt.get('objective', {}) or {}),
        'epochs': epochs,
        'model': train_cfg.get('model'),
        'seed': train_cfg.get('seed'),
    }


def dsd_dir(dsd_cfg):
    d = dsd_cfg.get('dir', 'tune/result')
    root = Path(d) if os.path.isabs(d) else (T.CODEBASE / d)
    return root / dsd_cfg['name']


def design_path(sdir):
    return sdir / 'design.json'


def load_design(cfg, opt, train_cfg, dsd_cfg, write=True):
    sdir = dsd_dir(dsd_cfg)
    p = design_path(sdir)
    if p.exists():
        design = json.loads(p.read_text(encoding='utf-8'))
        fresh = build_design(cfg, opt, train_cfg, dsd_cfg)
        if design['factors'] != fresh['factors'] or design['coded'] != fresh['coded']:
            T.LOGGER.warning('[dsd] design.json differs from what tune.yaml would build '
                             'now -- using the file on disk.')
        drift = {n: (design['levels'].get(n), fresh['levels'][n])
                 for n in fresh['levels'] if design['levels'].get(n) != fresh['levels'][n]}
        if drift:
            raise SystemExit(f"[dsd] {dsd_cfg['name']}: tune.yaml's ranges no longer "
                             f"match this design's design.json ({sorted(drift)}). "
                             f"Set a new dsd.name for the new ranges.")
        return design
    design = build_design(cfg, opt, train_cfg, dsd_cfg)
    if write:
        sdir.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(design, indent=2), encoding='utf-8')
        write_design_csv(design, sdir / 'design.csv')
    return design


def write_design_csv(design, path):
    names = design['factors']
    levels = {n: (design['levels'][n]['low'], design['levels'][n]['centre'],
                  design['levels'][n]['high']) for n in names}
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        import csv as _csv
        w = _csv.writer(fh)
        w.writerow(['run', 'type'] + [f'{n}_code' for n in names] + names)
        for i, row in enumerate(design['coded']):
            kind = 'centre' if all(c == 0 for c in row) else 'factorial'
            hyp = T.hyp_from_row(levels, names, row)
            w.writerow([i, kind] + list(row) + [hyp[n] for n in names])


# ---------------------------------------------------------------------------
# running the design (mirrors pb_run_one / pb_screen)
# ---------------------------------------------------------------------------

def run_path(sdir, i):
    return sdir / 'runs' / f'run_{i:02d}.json'


def run_one(i, design, cfg, opt, train_cfg, dsd_cfg, device, worker, args):
    sdir = dsd_dir(dsd_cfg)
    out = run_path(sdir, i)
    if out.exists() and not args.force:
        doc = json.loads(out.read_text(encoding='utf-8'))
        if doc.get('complete'):
            print(f'run {i:02d}: already complete, J={doc["J"]:.5f}')
            return None

    names = design['factors']
    levels = {n: (design['levels'][n]['low'], design['levels'][n]['centre'],
                  design['levels'][n]['high']) for n in names}
    row = design['coded'][i]
    kind = 'centre' if all(c == 0 for c in row) else 'factorial'
    hyp = T.hyp_from_row(levels, names, row)

    row_train_cfg = train_cfg
    if kind == 'centre':
        centre_index = i - design['n_factorial']
        base_seed = int(train_cfg.get('seed', 0))
        row_train_cfg = {**train_cfg, 'seed': base_seed + 1 + centre_index}

    objective = opt.get('objective', {}) or {}
    datasets = T.fold_datasets(objective, row_train_cfg)
    run = T.wandb_init(opt, f'dsd-run-{i:02d}', hyp, worker,
                       group=dsd_cfg['name'], job_type='dsd-screen',
                       tags=['dsd', kind, f'worker{worker}'],
                       extra={'run': i, 'row_type': kind, 'n_folds': len(datasets)})

    scores = {}
    started = time.time()
    try:
        for k_, (fold, data) in enumerate(datasets):
            tag = 'single' if fold is None else f'fold_{fold}'
            try:
                s, _curve, best_pt = T.train_one(hyp, data, sdir / 'runs' / f'run_{i:02d}' / tag,
                                                 row_train_cfg, opt, device,
                                                 wb_run=run, wb_metric=f'{tag}/mAP50-95')
            except Exception as e:                        # noqa: BLE001
                T.LOGGER.warning(f'[dsd] run {i:02d} {tag} did not train: {e}')
                s, best_pt = float('nan'), None
            scores[tag] = s
            if best_pt and not dsd_cfg.get('keep_weights'):
                shutil.rmtree(Path(best_pt).parent, ignore_errors=True)
            T.wb_log(run, {'fold_index': k_, 'fold/score': s,
                          'running_mean': statistics.fmean(scores.values())})
        J = statistics.fmean(scores.values())
        complete = all(math.isfinite(v) for v in scores.values())
        fold_std = (statistics.stdev(scores.values())
                   if complete and len(scores) > 1 else float('nan'))
        T.wb_summary(run, {'J': J, 'fold_std': fold_std, 'complete': complete,
                          **{f'{t}_score': s for t, s in scores.items()}})
    finally:
        T.wb_finish(run)

    doc = {'run': i, 'row_type': kind, 'coded': row, 'hyp': hyp,
          'fold_scores': scores, 'J': J if scores else float('nan'),
          'fold_std': fold_std, 'complete': bool(scores) and complete,
          'n_folds': len(datasets), 'worker': worker,
          'started': started, 'duration_s': round(time.time() - started, 1),
          'seed': row_train_cfg.get('seed')}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(doc, indent=2), encoding='utf-8')
    tmp.replace(out)
    return J


def dsd_screen(cfg, opt, train_cfg, dsd_cfg, args):
    sdir = dsd_dir(dsd_cfg)
    design = load_design(cfg, opt, train_cfg, dsd_cfg)
    worker = T.resolve_worker(args)
    n_tasks = T.array_size(default=1)
    device = T.resolve_device()

    order = design['run_order']
    blocks = design.get('run_blocks') or [[r] for r in order]
    n_tasks_ = max(n_tasks, 1)
    if args.run:
        rank = {row: k for k, row in enumerate(order)}
        todo = sorted({int(x) for part in str(args.run).split(',')
                       for x in ([part] if '-' not in part
                                 else range(int(part.split('-')[0]), int(part.split('-')[1]) + 1))},
                      key=lambda i: rank[i])
    else:
        # Dealt by BLOCK, not by row: a block is one complete foldover pair or
        # one centre replicate, so a 2-GPU split keeps every pair whole within
        # EACH worker's own share (verified in dsd_screen.md -- splitting a
        # pair across workers measurably costs main-effects rank if only one
        # worker's data ever completes).
        my_blocks = [b for k, b in enumerate(blocks) if k % n_tasks_ == worker % n_tasks_]
        todo = [r for b in my_blocks for r in b]

    if not todo:
        print(f'worker {worker}: no design rows assigned of {design["n_runs"]}')
        return

    print(f'[dsd] {dsd_cfg["name"]}: {design["n_runs"]} rows '
         f'({design["n_factorial"]} factorial + {design["n_centre"]} centre), '
         f'{len(design["factors"])} factors')
    print(f'[dsd] worker {worker}/{n_tasks} on cuda:{device} takes rows {todo}')

    started = time.time()
    ran, failed = 0, []
    for i in todo:
        try:
            if run_one(i, design, cfg, opt, train_cfg, dsd_cfg, device, worker, args) is not None:
                ran += 1
        except Exception as e:                            # noqa: BLE001
            failed.append(i)
            T.LOGGER.warning(f'[dsd] run {i} FAILED: {e}')

    done = sum(1 for i in range(design['n_runs']) if run_path(sdir, i).exists())
    print(f"\n[dsd] worker {worker}: {ran} row(s) trained in "
         f"{(time.time() - started) / 60:.1f} min; {done}/{design['n_runs']} rows on disk")
    if failed:
        raise SystemExit(f'[dsd] rows {failed} failed')


# ---------------------------------------------------------------------------
# analysis: OLS main effects + pure-error t-test + curvature check
# ---------------------------------------------------------------------------

def dsd_analyse(cfg, opt, train_cfg, dsd_cfg, args):
    from scipy import stats as _st

    sdir = dsd_dir(dsd_cfg)
    design = load_design(cfg, opt, train_cfg, dsd_cfg, write=False)
    names = design['factors']
    n_fact = design['n_factorial']

    y, seeds, missing = {}, {}, []
    for i in range(design['n_runs']):
        p = run_path(sdir, i)
        if not p.exists():
            missing.append(i)
            continue
        doc = json.loads(p.read_text(encoding='utf-8'))
        if not doc.get('complete') or not math.isfinite(doc.get('J', float('nan'))):
            missing.append(i)
            continue
        y[i] = float(doc['J'])
        seeds[i] = doc.get('seed')

    if missing:
        msg = (f'{len(missing)} of {design["n_runs"]} rows missing or incomplete: {missing}')
        if not args.dsd_allow_missing:
            raise SystemExit(msg + '\n  Rerun them, or pass --dsd-allow-missing for a '
                             'provisional analysis.')
        T.LOGGER.warning('[dsd] ' + msg)

    fact = [i for i in range(n_fact) if i in y]
    centre = [i for i in range(n_fact, design['n_runs']) if i in y]
    if len(fact) < len(names) + 1:
        raise SystemExit(f'only {len(fact)} factorial rows -- need at least '
                         f'{len(names) + 1} to fit the main-effects model')

    X = np.array([design['coded'][i] for i in fact], dtype=float)
    yv = np.array([y[i] for i in fact])
    n, k = X.shape
    Xi = np.hstack([np.ones((n, 1)), X])
    beta, _res, rank, _sv = np.linalg.lstsq(Xi, yv, rcond=None)
    intercept, coefs = beta[0], beta[1:]
    ss_per_factor = float((X ** 2).sum(axis=0).mean())  # ~46 for the full 48-row design

    # RESIDUAL mean square, not pure error, is the correct yardstick for testing
    # these coefficients -- and the difference is not academic. Pure error here
    # is seed-to-seed variation at ONE design point (the centre), which on
    # deterministic training is tiny: 0.0011 sd. The residual spread of the
    # fitted linear model across the 48 factorial rows is 0.0754 sd, ~69x
    # larger. An earlier version of this function used pure error and returned
    # 22 of 24 factors "significant" with |t| up to 243 -- an artifact of
    # testing against a yardstick that ASSUMES the model is correct, when this
    # design's own lack-of-fit test (below) says it is not. stage2b.md's
    # closing section already warned that the pure-error figure "must not be
    # quoted as the resolution of a comparison between configurations"; this is
    # that warning applied to its own analysis.
    resid = yv - Xi @ beta
    df_resid = n - Xi.shape[1]
    ms_resid = float((resid ** 2).sum()) / df_resid if df_resid > 0 else float('nan')

    complete_design = not missing
    pure_error_sd = pure_error_df = None
    curvature = None
    if len(centre) >= 2:
        cj = [y[i] for i in centre]
        pure_error_sd = statistics.stdev(cj)
        pure_error_df = len(cj) - 1
        cmean, fmean = statistics.fmean(cj), statistics.fmean(yv.tolist())
        se_diff = pure_error_sd * math.sqrt(1 / len(cj) + 1 / n) if pure_error_sd > 0 else float('nan')
        t_curv = (cmean - fmean) / se_diff if se_diff and math.isfinite(se_diff) else None
        curvature = {'centre_mean': cmean, 'factorial_mean': fmean,
                    'difference': cmean - fmean, 'pure_error_sd': pure_error_sd,
                    'pure_error_df': pure_error_df, 'n_centre': len(cj),
                    't': t_curv, 't_crit_0.05': float(_st.t.ppf(0.975, pure_error_df)),
                    'centre_seeds': [seeds.get(i) for i in centre]}

    rows = []
    se_common = math.sqrt(ms_resid / ss_per_factor) if math.isfinite(ms_resid) else float('nan')
    for j, name in enumerate(names):
        eff = float(coefs[j])
        t_val = eff / se_common if se_common and math.isfinite(se_common) and se_common > 0 else float('nan')
        rows.append({'name': name, 'effect': eff, 'se': se_common, 't': t_val,
                    'low': design['levels'][name]['low'],
                    'high': design['levels'][name]['high']})

    t_crit_me = float(_st.t.ppf(0.975, df_resid))              # individual margin
    m = len(names)
    t_crit_sme = float(_st.t.ppf(1 - 0.05 / (2 * m), df_resid))  # Bonferroni, simultaneous
    ME = t_crit_me * se_common
    SME = t_crit_sme * se_common

    # Lack-of-fit F: residual MS against pure error MS. If this is large, the
    # main-effects model does not describe the surface and the effects above
    # are estimates within a model known to be wrong -- report it alongside
    # them, never instead of them.
    lack_of_fit = None
    if pure_error_sd and pure_error_sd > 0 and math.isfinite(ms_resid):
        F = ms_resid / (pure_error_sd ** 2)
        lack_of_fit = {'F': F, 'df_num': df_resid, 'df_den': pure_error_df,
                      'p': float(1 - _st.f.cdf(F, df_resid, pure_error_df))}

    for r in rows:
        r['abs_effect'] = abs(r['effect'])
        r['active'] = bool(math.isfinite(r['t']) and abs(r['t']) >= t_crit_me)
        r['simultaneous'] = bool(math.isfinite(r['t']) and abs(r['t']) >= t_crit_sme)
    rows.sort(key=lambda r: -r['abs_effect'])

    active = [r['name'] for r in rows if r['active']]
    simultaneous = [r['name'] for r in rows if r['simultaneous']]

    summary = {
        'screen': dsd_cfg['name'], 'complete': complete_design, 'missing_runs': missing,
        'n_factors': len(names), 'n_runs_used': len(y), 'n_factorial_used': len(fact),
        'n_centre_used': len(centre), 'model': design['model'], 'seed': design['seed'],
        'pure_error_sd': pure_error_sd, 'pure_error_df': pure_error_df,
        'residual_ms': ms_resid, 'residual_sd': math.sqrt(ms_resid) if math.isfinite(ms_resid) else None,
        'residual_df': df_resid, 'se_per_coefficient': se_common,
        'lack_of_fit': lack_of_fit,
        't_crit_ME': t_crit_me, 't_crit_SME': t_crit_sme, 'ME': ME, 'SME': SME,
        'grand_mean': statistics.fmean(y.values()) if y else None,
        'best_run': max(y, key=y.get) if y else None, 'best_J': max(y.values()) if y else None,
        'curvature': curvature, 'effects': rows,
        'active_factors': active, 'active_factors_simultaneous': simultaneous,
        'rank_used': int(rank), 'rank_needed': k + 1,
    }
    (sdir / 'effects.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with open(sdir / 'effects.csv', 'w', newline='', encoding='utf-8') as fh:
        import csv as _csv
        w = _csv.DictWriter(fh, fieldnames=['name', 'effect', 'abs_effect', 't', 'active',
                                            'simultaneous', 'low', 'high'])
        w.writeheader()
        w.writerows([{k_: r[k_] for k_ in w.fieldnames} for r in rows])

    print(f'\n=== {dsd_cfg["name"]} ===')
    print(f'{len(y)}/{design["n_runs"]} rows  |  grand mean {summary["grand_mean"]:.5f}  |  '
         f'best row {summary["best_run"]} J={summary["best_J"]:.5f}')
    print(f'residual sd {math.sqrt(ms_resid):.5f} (df {df_resid}) -- the error term the '
         f'effects below are tested against')
    if pure_error_sd is not None:
        print(f'pure error sd {pure_error_sd:.5f} (df {pure_error_df}, from '
             f'{len(centre)} centre replicates) -- seed-to-seed at the centre only, '
             f'NOT the yardstick for these effects')
    print(f'ME {ME:.5f}   SME {SME:.5f}')
    if lack_of_fit:
        print(f"lack-of-fit F {lack_of_fit['F']:.1f} on ({lack_of_fit['df_num']},"
             f"{lack_of_fit['df_den']}) df, p={lack_of_fit['p']:.2e}"
             + ('  -- the linear model does NOT describe this surface'
                if lack_of_fit['p'] < 0.05 else ''))
    print(f"\n{'factor':<16}{'effect':>10}{'t':>8}  verdict")
    for r in rows:
        verdict = ('ACTIVE (simultaneous)' if r['simultaneous'] else
                  'active' if r['active'] else 'below resolution')
        tstr = f"{r['t']:>8.2f}" if math.isfinite(r['t']) else f"{'--':>8}"
        print(f"{r['name']:<16}{r['effect']:>+10.5f}{tstr}  {verdict}")
    if curvature and curvature['t'] is not None:
        sig = abs(curvature['t']) > curvature['t_crit_0.05']
        print(f"\ncurvature: centre {curvature['centre_mean']:.5f} vs factorial "
             f"{curvature['factorial_mean']:.5f} (diff {curvature['difference']:+.5f}, "
             f"t={curvature['t']:.2f}, {'significant' if sig else 'not significant'})")
    print(f"\nactive set (ME, {len(active)}): {active}")
    print(f"active set (SME, {len(simultaneous)}): {simultaneous}")

    (sdir / 'active_factors.yaml').write_text(
        '# Emitted by dsd_screen.py --dsd-analyse.\n'
        f'# screen: {dsd_cfg["name"]}   complete: {complete_design}\n'
        f'# rule: |t| >= t_crit(ME) = {t_crit_me:.3f} on RESIDUAL df {df_resid}\n'
        f'# (residual sd {math.sqrt(ms_resid):.5f}; pure error {pure_error_sd:.5f} is\n'
        f'#  seed-to-seed at the centre only and is NOT the yardstick here)\n'
        + (f'# LACK OF FIT: F={lack_of_fit["F"]:.1f}, p={lack_of_fit["p"]:.2e} -- the\n'
           f'#  main-effects model does not describe this surface. Treat the list\n'
           f'#  below as "what a linear model can see", not as the full story.\n'
           if lack_of_fit and lack_of_fit['p'] < 0.05 else '')
        + f'# SME (Bonferroni over {m} factors) would keep: {simultaneous}\n'
        + yaml.safe_dump({'include': active}, sort_keys=False, default_flow_style=None),
        encoding='utf-8')
    print(f"\nwritten: {sdir / 'effects.json'}\n         {sdir / 'active_factors.yaml'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dsd-design', action='store_true')
    ap.add_argument('--dsd-screen', action='store_true')
    ap.add_argument('--dsd-analyse', action='store_true')
    ap.add_argument('--dsd-allow-missing', action='store_true')
    ap.add_argument('--worker', type=int, default=None)
    ap.add_argument('--run', default=None, help='"all", "0-7", or "3,5"')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--config', default=None)
    ap.add_argument('--no-wandb', action='store_true')
    args = ap.parse_args()
    args.smoke = False

    cfg, opt, train_cfg, _ = T.load_config(args.config)
    if args.no_wandb:
        opt = {**opt, 'wandb': {**(opt.get('wandb') or {}), 'mode': 'disabled'}}
        import os as _os
        _os.environ['WANDB_MODE'] = 'disabled'
    dsd_cfg = {**{'name': FACTORY_NAME, 'dir': 'tune/result', 'centre_points': 4,
                 'keep_weights': False, 'seed': 0}, **(cfg.get('dsd') or {})}

    if args.dsd_design:
        design = load_design(cfg, opt, train_cfg, dsd_cfg)
        print(f"{dsd_cfg['name']}: {design['n_runs']} runs "
             f"({design['n_factorial']} factorial + {design['n_centre']} centre), "
             f"{len(design['factors'])} factors")
        print(f"  {design['n_runs']} rows x 5 fold(s) = {design['n_runs']*5} fold-trains "
             f"at {design['epochs']} epochs")
        print(f"  {dsd_dir(dsd_cfg) / 'design.json'}")
    elif args.dsd_screen:
        dsd_screen(cfg, opt, train_cfg, dsd_cfg, args)
    elif args.dsd_analyse:
        dsd_analyse(cfg, opt, train_cfg, dsd_cfg, args)
    else:
        ap.print_help()


if __name__ == '__main__':
    main()
