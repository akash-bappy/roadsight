"""Statistics and results for the baseline K-fold run. No GPU, no training.

    python kfold_analysis.py                 # analyse whatever is on disk
    python kfold_analysis.py --project run/kfold-baseline
    python kfold_analysis.py --quiet         # write files, skip the console report

kfold_train.py trains the folds and writes one eval.json per run. Everything after that
-- loading, aggregating, the statistics, and the tables the paper is authored from -- is
here, in one file, because splitting "compute the number" from "report the number" across
two modules is how a project ends up with two definitions of the same quantity and no way
to tell which one a table came from.

ONE ARM
-------
This is a cross-validated estimate of ONE configuration: the baseline recipe, resolved
from train.yaml. There is no second arm and no tuning comparison -- hyperparameter search
is out of scope for this study. What that buys is a headline number with an error bar,
which the single-split baseline table does not have; what it forbids is any sentence of
the form "X is better than Y", because a one-arm design cannot support one.

THE CORRECTION, AND WHY IT APPLIES TO A SINGLE ARM
--------------------------------------------------
The K fold scores are NOT independent draws, and the naive interval
`mean +/- t * s / sqrt(K)` is therefore too narrow. Two things correlate them:

  1. Overlapping training sets. At K=5 any two folds share (K-2)/(K-1) = 75% of their
     training images, so two folds' models are far more alike than two models trained on
     independent samples would be.
  2. A shared evaluation set. All K checkpoints are scored on the SAME 229 test images,
     so a test image that happens to be hard is hard for every fold at once.

Nadeau & Bengio (2003) -- "Inference for the Generalization Error", which is this problem
and not only the two-arm case -- replace 1/K with (1/K + rho) in the variance of the mean,
rho = n_val/n_train. At K=5, rho=0.25 that widens the interval by sqrt(0.45/0.2) = 1.50x.
Both intervals are reported. The paper quotes the corrected one; the naive one is kept
visible so the size of the correction is not something a reader has to take on trust.

The correction models channel 1. Channel 2 is not modelled by it, so the corrected
interval is WIDER than naive and still, strictly, narrower than the truth. It is reported
as an improvement on the naive interval, not as exact -- which is what the output says.

WHAT IS PAIRED HERE, AND WHY THAT IS ALLOWED AT ONE ARM
-------------------------------------------------------
Two contrasts are reported with paired statistics, and neither needs a second training
run because both compare two readings of the SAME checkpoint:

  head    one2many (NMS) vs one2one (NMS-free) -- the same weights scored twice.
  split   fold-val minus test -- the per-fold optimism of the selection statistic.

The fold is a genuine block in both, so differencing within fold is the correct design and
the overlap correction applies to the differences exactly as it does to the mean.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics as st
import sys
from datetime import datetime
from pathlib import Path

import yaml

try:                                   # scipy ships with ultralytics; the fallback exists
    from scipy import stats as _sp     # so this module runs in a bare interpreter too
except Exception:                      # pragma: no cover
    _sp = None

HERE = Path(__file__).resolve().parent      # codebase/kfold
CODEBASE = HERE.parent                      # codebase -- data/, run/, result/ are siblings
CONFIG_PATH = HERE / 'kfold.yaml'

# The four scalars the summary table and the paper quote. Speed and per-class numbers are
# aggregated too; these are what a mean, an interval and a spread are printed for.
HEADLINE = ('mAP50', 'mAP50-95', 'precision', 'recall')


# ======================================================================================
# Statistics
# ======================================================================================

def _t_sf(t: float, df: int) -> float:
    """P(T > t). scipy when present, regularised incomplete beta if not."""
    if df <= 0:
        return float('nan')
    if _sp is not None:
        return float(_sp.t.sf(t, df))
    x = df / (df + t * t)
    p = 0.5 * _betainc(df / 2.0, 0.5, x)
    return p if t > 0 else 1.0 - p


def _t_ppf(q: float, df: int) -> float:
    """Inverse CDF. scipy when present, bisection on _t_sf otherwise."""
    if _sp is not None:
        return float(_sp.t.ppf(q, df))
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        if 1.0 - _t_sf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a,b) by continued fraction (Lentz)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta) / a
    if x > (a + 1) / (a + b + 2):          # the CF converges slowly on this side
        return 1.0 - _betainc(b, a, 1 - x)
    f, c, d = 1.0, 1.0, 0.0
    for i in range(200):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + num * d
        d = 1e-30 if abs(d) < 1e-30 else d
        d = 1.0 / d
        c = 1.0 + num / c
        c = 1e-30 if abs(c) < 1e-30 else c
        f *= c * d
        if abs(1.0 - c * d) < 1e-12:
            break
    return front * (f - 1.0)


def fold_mean(values, rho: float, alpha: float = 0.05, boot: dict | None = None) -> dict:
    """mean / sd / naive interval / corrected interval / bootstrap, over the K folds.

    Sample standard deviation (n-1): these K runs are a sample of the training procedure,
    not the population of it. Undefined at n=1, where 0.0 is returned and `n` says why.

    The corrected interval is the one to quote. See the module docstring for why the naive
    one is too narrow even though nothing is being compared.
    """
    v = [float(x) for x in values if x is not None]
    n = len(v)
    if not n:
        return None
    mean = st.mean(v)
    out = {'mean': mean, 'n': n, 'min': min(v), 'max': max(v), 'values': v}
    if n == 1:
        out.update({'sd': 0.0, 'note': 'n=1: no interval'})
        return out

    sd = st.stdev(v)
    df = n - 1
    tcrit = _t_ppf(1 - alpha / 2, df)
    se_naive = sd / math.sqrt(n)
    se_corr = sd * math.sqrt(1.0 / n + rho)
    out.update({
        'sd': sd, 'sem': se_naive,
        'ci95_naive': [mean - tcrit * se_naive, mean + tcrit * se_naive],
        'ci95': [mean - tcrit * se_corr, mean + tcrit * se_corr],
        # sd can legitimately be 0 -- a metric that rounded to the same value on every
        # fold, or a single-class split where every fold scored identically. The ratio is
        # undefined there and the interval is a point; neither is an error, so report
        # None rather than dividing.
        'ci95_widening': (se_corr / se_naive) if se_naive else None,
        # Named in the data so a downstream reader cannot mistake which interval is which.
        'ci95_method': f'Nadeau-Bengio corrected resampled t, rho={rho}',
    })
    if boot:
        out['ci95_bootstrap'] = _bootstrap_ci(v, alpha, boot)
    return out


def _bootstrap_ci(values, alpha: float, boot: dict) -> list[float]:
    """Percentile bootstrap on the fold mean.

    Reported beside the t interval because at K=5 the t interval rests on a normality
    assumption five points cannot support. It does NOT model the fold correlation -- it
    resamples the K scores as if they were independent -- so it is a check on the
    distributional assumption, not a second opinion on the correction. Expect it to sit
    close to the NAIVE interval, and read a large gap as a skewed fold distribution.
    """
    rng = random.Random(int(boot.get('seed', 42)))
    n, reps = len(values), int(boot.get('resamples', 10000))
    means = sorted(st.mean(rng.choices(values, k=n)) for _ in range(reps))
    lo = means[max(0, int(reps * alpha / 2) - 1)]
    hi = means[min(reps - 1, int(reps * (1 - alpha / 2)))]
    return [lo, hi]


def paired(deltas, rho: float, alpha: float = 0.05) -> dict:
    """Naive and corrected paired statistics over per-fold differences.

    Used for the two within-fold contrasts (head, split), both of which compare two
    readings of one checkpoint. The same overlap argument applies to a difference as to a
    mean, so the same rho corrects both.
    """
    d = [float(x) for x in deltas]
    k = len(d)
    if k < 2:
        return {'n': k, 'mean': st.mean(d) if d else None,
                'note': 'n<2: no test'}
    mean, sd, df = st.mean(d), st.stdev(d), k - 1
    tcrit = _t_ppf(1 - alpha / 2, df)
    se_naive, se_corr = sd / math.sqrt(k), sd * math.sqrt(1.0 / k + rho)
    if not se_naive:
        # Every fold gave the identical difference. A t statistic is undefined (the
        # estimated standard error is 0, not small), so no test is reported -- a nonzero
        # constant difference across K folds is a fact to state, not a p-value to invent.
        return {'n': k, 'df': df, 'mean': mean, 'sd': 0.0, 'deltas': d,
                'wins': sum(x > 0 for x in d), 'alpha': alpha, 'rho': rho,
                'naive': {'t': None, 'p': None, 'ci': [mean, mean]},
                'corrected': {'t': None, 'p': None, 'ci': [mean, mean]},
                'sign_test': sign_test(d), 'mde': 0.0,
                'note': 'zero variance across folds: no t statistic'}
    t_naive, t_corr = mean / se_naive, mean / se_corr
    return {
        'n': k, 'df': df, 'mean': mean, 'sd': sd, 'deltas': d,
        'wins': sum(x > 0 for x in d), 'alpha': alpha, 'rho': rho,
        'naive': {'t': t_naive, 'p': 2 * _t_sf(abs(t_naive), df),
                  'ci': [mean - tcrit * se_naive, mean + tcrit * se_naive]},
        'corrected': {'t': t_corr, 'p': 2 * _t_sf(abs(t_corr), df),
                      'ci': [mean - tcrit * se_corr, mean + tcrit * se_corr]},
        'sign_test': sign_test(d),
        # The effect this design could have resolved. Printed beside any non-significant
        # result so "no difference" is separable from "could not have seen one" -- at K=5
        # it is almost always the second.
        'mde': tcrit * se_corr,
    }


def sign_test(deltas) -> dict:
    """Exact binomial sign test, carrying the floor K imposes on it.

    With n=5 the smallest attainable two-sided p is 2*(1/2)^5 = 0.0625, so the test cannot
    reach 0.05 no matter how clean the sweep. That limit is returned beside the p-value
    rather than left for a reader to discover.
    """
    d = [float(x) for x in deltas]
    nz = [x for x in d if x != 0]
    n, wins = len(nz), sum(x > 0 for x in nz)
    if n == 0:
        return {'n': 0, 'wins': 0, 'note': 'all ties'}
    tail = sum(math.comb(n, i) for i in range(max(wins, n - wins), n + 1)) / 2 ** n
    return {'n': n, 'wins': wins, 'ties_dropped': len(d) - n,
            'p_one_sided': tail, 'p_two_sided': min(1.0, 2 * tail),
            'min_attainable_two_sided_p': min(1.0, 2 * 0.5 ** n)}


def fmt_p(p) -> str:
    """p for a table cell. '<0.001' rather than 0.0000, '--' for None."""
    return '--' if p is None else ('<0.001' if p < 0.001 else f'{p:.4f}')


def _ci(v, key='ci95') -> str:
    c = (v or {}).get(key)
    return f'[{c[0]:.4f}, {c[1]:.4f}]' if c else '--'


# ======================================================================================
# Loading
# ======================================================================================

def load_config(path=None, path_keys=('folds_dir', 'test_data', 'project')) -> dict:
    """A stage config, with the directories resolved against CODEBASE rather than the cwd.

    `path_keys` names which of `common`'s entries are paths, because the stages do not
    agree on that: kfold has folds_dir/test_data/project, loso has loso_dir/project. It is
    a parameter rather than a per-stage copy of this function so that the resolution rule
    -- relative to CODEBASE, never to the cwd -- has one definition, and a script run from
    the repo root behaves the same as one run from its own folder.
    """
    cfg = yaml.safe_load(Path(path or CONFIG_PATH).read_text(encoding='utf-8')) or {}
    common = cfg.setdefault('common', {})
    for key in path_keys:
        if common.get(key) and not Path(common[key]).is_absolute():
            common[key] = str(CODEBASE / common[key])
    a = cfg.setdefault('analysis', {})
    a.setdefault('rho', 0.25)
    a.setdefault('alpha', 0.05)
    a.setdefault('result_dir', 'kfold/result')
    if not Path(a['result_dir']).is_absolute():
        a['result_dir'] = str(CODEBASE / a['result_dir'])
    return cfg


def load_runs(project: Path) -> tuple[list[tuple[int, int, dict]], list[str]]:
    """[(fold, seed, eval.json)] for every run under the project, plus what is incomplete.

    Discovered from disk rather than from a `k:` in the config, so the two cannot disagree:
    a config claiming K=5 against four materialised runs would report five.
    """
    found, partial = [], []
    for d in sorted(Path(project).glob('fold_*-seed_*')):
        try:
            fold = int(d.name.split('_')[1].split('-')[0])
            seed = int(d.name.rsplit('_', 1)[1])
        except (IndexError, ValueError):
            continue
        path = d / 'eval.json'
        if path.exists():
            found.append((fold, seed, json.loads(path.read_text(encoding='utf-8'))))
        else:
            partial.append(d.name)
    return found, partial


def _batch_actual(run_dir: Path):
    """The batch the run really used, from train.py's verify.json. None if absent."""
    for path in (run_dir / 'verify.json', *sorted(run_dir.glob('*/verify.json'))):
        if path.exists():
            try:
                return json.loads(path.read_text(encoding='utf-8')).get('batch_actual')
            except json.JSONDecodeError:
                return None
    return None


# ======================================================================================
# Aggregation
# ======================================================================================

def _by_fold_first(picked, key):
    """Collapse seeds within a fold BEFORE taking fold statistics. Returns [(fold, value)].

    THE FOLD IS THE RESAMPLING UNIT, not the run. With S seeds per fold the runs number
    K*S, but they are not K*S independent draws: two seeds share a training partition
    entirely, so they are near-duplicate measurements of one fold. Feeding all K*S values
    into a mean and an interval as if they were independent inflates n, narrows the
    interval and overstates the evidence -- on this project's own data, folds 1-4 moved by
    0.0008-0.0188 across seeds while fold 0 moved 0.0384, so most of the extra "samples"
    carry almost no new information.

    Averaging within fold first gives K values, each the fold's expected score over seeds,
    and the interval is then computed at n=K with rho matched to K. The seed spread is not
    discarded -- `seed_spread` reports it separately, which is the honest place for it,
    because it answers a different question (optimisation variance) from the one the
    interval answers (partition variance).
    """
    groups = {}
    for f, _s, m in picked:
        groups.setdefault(f, []).append(float(m[key]))
    return [(f, st.mean(v)) for f, v in sorted(groups.items())]


def _seed_spread(picked, key):
    """Within-fold seed spread: the per-fold range and sd across seeds.

    Reported beside the fold interval, never folded into it. A fold whose two seeds differ
    by more than the fold-to-fold spread is a fact about training stability that a pooled
    number would hide completely.
    """
    groups = {}
    for f, sd_, m in picked:
        groups.setdefault(f, []).append((sd_, float(m[key])))
    rows = {}
    for f, v in sorted(groups.items()):
        vals = [x for _, x in v]
        if len(vals) < 2:
            continue
        rows[f'fold_{f}'] = {'seeds': {str(sd_): x for sd_, x in v},
                             'range': max(vals) - min(vals), 'sd': st.stdev(vals),
                             'n_seeds': len(vals)}
    if not rows:
        return None
    ranges = [r['range'] for r in rows.values()]
    return {'per_fold': rows, 'max_range': max(ranges), 'mean_range': st.mean(ranges),
            'note': ('spread across seeds WITHIN a fold: optimisation variance. Not part '
                     'of the confidence interval, which is over folds.')}


def aggregate(cfg: dict, runs: list) -> dict:
    """Everything the tables need: per split, per head, per metric, per class.

    Deliberately NOT a pooled out-of-fold score. The K validation sets are disjoint and
    cover all 1187 images exactly once, so predictions could be concatenated and scored in
    one pass -- but that estimates a single model's accuracy over the whole pool, while the
    mean and interval here estimate the PROCEDURE's accuracy and its variability, which is
    what a headline number with an error bar has to be.
    """
    common, an = cfg['common'], cfg['analysis']
    rho, alpha = float(an['rho']), float(an['alpha'])
    boot = an.get('bootstrap')
    primary = common.get('primary_head')
    splits = list(common.get('eval_splits') or ('test',))
    project = Path(common['project'])

    agg = {}
    for split in splits:
        rows = [(f, s, r['splits'][split]) for f, s, r in runs if split in r['splits']]
        heads = {}
        for head in sorted({h for _, _, blk in rows for h in blk['metrics']}):
            picked = [(f, s, blk['metrics'][head]) for f, s, blk in rows
                      if head in blk['metrics']]
            # Seeds collapsed within fold first -- see _by_fold_first. The per-run values
            # are still carried in `runs` and in the CSV, so nothing is lost.
            entry = {k: fold_mean([v for _, v in _by_fold_first(picked, k)],
                                  rho, alpha, boot)
                     for k in HEADLINE}
            entry['seed_spread'] = {k: _seed_spread(picked, k)
                                    for k in ('mAP50', 'mAP50-95')}
            for key, field in (('inference_ms', 'inference'),
                               ('postprocess_ms', 'postprocess')):
                vals = [(f, m['speed_ms'].get(field)) for f, _, m in picked]
                groups = {}
                for f, v in vals:
                    if v is not None:
                        groups.setdefault(f, []).append(v)
                entry[key] = fold_mean([st.mean(v) for v in groups.values()], rho, alpha)
            entry['per_class'] = {
                cls: {k: fold_mean(
                        [v for _, v in _by_fold_first(
                            [(f, sd_, m['per_class'][cls]) for f, sd_, m in picked
                             if cls in m['per_class']], k)], rho, alpha)
                      for k in ('mAP50', 'mAP50-95', 'precision', 'recall')}
                for cls in sorted({c for _, _, m in picked for c in m['per_class']})}
            entry['runs'] = [{'fold': f, 'seed': s} for f, s, _ in picked]
            entry['n_folds'] = len({f for f, _, _ in picked})
            entry['n_runs'] = len(picked)
            heads[head] = entry
        agg[split] = {'heads': heads,
                      'selection_statistic': any(blk.get('selection_statistic')
                                                 for _, _, blk in rows)}

    def _grouped(split, head, key_fn):
        groups = {}
        for f, s, r in runs:
            m = r.get('splits', {}).get(split, {}).get('metrics', {}).get(head)
            if m:
                groups.setdefault(key_fn(f, s), []).append(m)
        return {str(k): {mk: fold_mean([m[mk] for m in v], rho, alpha)
                         for mk in HEADLINE}
                for k, v in sorted(groups.items())}

    lead = splits[0]
    head = primary if any(primary in agg[s]['heads'] for s in splits) else 'default'
    seeds = sorted({s for _, s, _ in runs})
    summary = {
        'generated': datetime.now().isoformat(timespec='seconds'),
        # Hardcoded 'baseline' labelled every arm as the baseline, including rtdetr-l's.
        # The stem is the arm.
        'arm': ((cfg.get('recipe') or {}).get('stem') or 'baseline'),
        'design': ('one-arm K-fold: the baseline recipe trained on K site-grouped folds, '
                   'every checkpoint scored on one held-out test split common to all '
                   'folds. No comparison arm; hyperparameter search is out of scope.'),
        # The resolved stem ('rtdetr-l'), not family+variant concatenated, which produced
        # 'rtdetrl' -- a name that matches no checkpoint and no table row anywhere else.
        'model': ((cfg.get('recipe') or {}).get('stem')
                  or f"{(cfg.get('recipe') or {}).get('family', '')}"
                     f"{(cfg.get('recipe') or {}).get('variant', '')}"),
        'recipe_source': (cfg.get('recipe') or {}).get('source'),
        'resolved_recipe': (cfg.get('recipe') or {}).get('resolved'),
        'k': len({f for f, _, _ in runs}), 'seeds': seeds, 'runs': len(runs),
        'primary_head': head,
        'correction': {
            'method': 'Nadeau & Bengio (2003) corrected resampled t',
            'rho': rho, 'rho_definition': 'n_val / n_train over the materialised folds',
            'why': ('the K fold scores are correlated -- the training sets pairwise share '
                    '(K-2)/(K-1) of their images, and all K checkpoints are scored on the '
                    'same test images -- so the naive t interval is too narrow'),
            'applies_to': 'the one-arm mean as well as the paired contrasts',
            'not_modelled': ('the shared evaluation set; the corrected interval improves '
                             'on the naive one but is still not exact'),
        },
        'headline': {'split': lead, 'head': head,
                     **{k: agg[lead]['heads'].get(head, {}).get(k) for k in HEADLINE}},
        'aggregate': agg,
        'by_fold': _grouped(lead, head, lambda f, s: f),
        'by_seed': _grouped(lead, head, lambda f, s: s),
        'variance_note': ('by_fold is data variance (which images were trained on) at '
                          'fixed seed; by_seed is optimisation variance (init, batch '
                          'order, augmentation draws) at fixed fold. They answer '
                          'different questions and are never pooled.'
                          + ('' if len(seeds) > 1 else
                             ' Only one seed was run, so by_seed carries no spread.')),
        'batch_actual': {f'fold_{f}-seed_{s}': _batch_actual(project / f'fold_{f}-seed_{s}')
                         for f, s, _ in runs},
        'context': an.get('context', {}),
    }
    summary['contrasts'] = contrasts(cfg, runs, agg)
    return summary


def contrasts(cfg: dict, runs: list, agg: dict) -> dict:
    """The two paired within-fold contrasts. Both read one checkpoint two ways.

    Neither needs a second training run, which is why they are in scope for a one-arm
    study: the fold is a real block and the difference is a difference of measurements,
    not of configurations.
    """
    an = cfg['analysis']
    rho, alpha = float(an['rho']), float(an['alpha'])
    out = {}
    for spec in an.get('contrasts') or []:
        cid = spec.get('id')
        rows = []
        if cid == 'head':
            split = spec.get('split', 'test')
            for f, s, r in sorted(runs):
                m = r.get('splits', {}).get(split, {}).get('metrics', {})
                if 'one2many' in m and 'one2one' in m:
                    rows.append({'fold': f, 'seed': s, **{
                        k: {'a': m['one2many'][k], 'b': m['one2one'][k],
                            'delta': m['one2many'][k] - m['one2one'][k]}
                        for k in ('mAP50', 'mAP50-95')}})
            labels = ('one2many', 'one2one')
            where = f'{split} split'
        elif cid == 'split':
            head = spec.get('head', 'one2many')
            for f, s, r in sorted(runs):
                sp = r.get('splits', {})
                if 'val' in sp and 'test' in sp:
                    v, t = sp['val']['metrics'].get(head), sp['test']['metrics'].get(head)
                    if v and t:
                        rows.append({'fold': f, 'seed': s, **{
                            k: {'a': v[k], 'b': t[k], 'delta': v[k] - t[k]}
                            for k in ('mAP50', 'mAP50-95')}})
            labels = ('fold-val', 'test')
            where = f'{head} head'
        else:
            continue
        if not rows:
            continue
        # Same argument as _by_fold_first: the paired test has K blocks, not K*S. Two
        # seeds in one fold are two readings of one block, so they are averaged into it
        # rather than counted as extra blocks.
        def _fold_deltas(k):
            g = {}
            for r in rows:
                g.setdefault(r['fold'], []).append(r[k]['delta'])
            return [st.mean(v) for _, v in sorted(g.items())]

        out[cid] = {
            'description': spec.get('description', ''),
            'a': labels[0], 'b': labels[1], 'where': where,
            'per_fold': rows,
            'n_folds': len({r['fold'] for r in rows}), 'n_runs': len(rows),
            'stats': {k: paired(_fold_deltas(k), rho, alpha)
                      for k in ('mAP50', 'mAP50-95')},
        }
    return out


# ======================================================================================
# Reporting
# ======================================================================================

def print_report(summary: dict, partial: list) -> None:
    head = summary['primary_head']
    print(f"\n=== K-fold, baseline arm: {summary['model'] or 'model'} · "
          f"K={summary['k']} · seeds={summary['seeds']} · {summary['runs']} run(s) ===")
    print(f"    {summary['design']}")

    for split, blk in summary['aggregate'].items():
        entry = blk['heads'].get(head)
        if not entry:
            continue
        note = '  [SELECTION STATISTIC -- best.pt was chosen on this]' \
            if blk['selection_statistic'] else ''
        print(f'\n--- {split} [{head}] ---{note}')
        # One row per FOLD, because that is what the values now are: seeds were averaged
        # into their fold before the statistics. Labelling these with run names would
        # print 5 numbers against 10 labels and invite someone to read a fold mean as a
        # single run's score.
        seeds = sorted({r['seed'] for r in entry.get('runs', [])})
        folds = sorted({r['fold'] for r in entry.get('runs', [])})
        span = f' (mean of seeds {seeds})' if len(seeds) > 1 else ''
        print(f"{'fold':<9}{'mAP50':>9}{'mAP50-95':>10}{'P':>8}{'R':>8}{span}")
        n = entry['mAP50']['n'] if entry.get('mAP50') else 0
        for i in range(n):
            label = f'fold {folds[i] + 1}' if i < len(folds) else f'#{i}'
            print(f'{label:<9}'
                  + ''.join(f'{entry[k]["values"][i]:>{w}.4f}'
                            for k, w in zip(HEADLINE, (9, 10, 8, 8))))
        for stat, w0 in (('mean', 'mean'), ('sd', 'sd')):
            key = 'mean' if stat == 'mean' else 'sd'
            print(f"{w0:<9}" + ''.join(f'{entry[k][key]:>{w}.4f}'
                                       for k, w in zip(HEADLINE, (9, 10, 8, 8))))
        for k in ('mAP50', 'mAP50-95'):
            v = entry.get(k)
            if v and v.get('ci95'):
                print(f"  {k} 95% CI  corrected {_ci(v)}   naive {_ci(v, 'ci95_naive')}"
                      + (f"   bootstrap {_ci(v, 'ci95_bootstrap')}"
                         if v.get('ci95_bootstrap') else '')
                      + (f"   (x{v['ci95_widening']:.2f} wider)"
                         if v.get('ci95_widening') else ''))

    entry = summary['aggregate'][summary['headline']['split']]['heads'].get(head, {})
    if entry.get('per_class'):
        print(f"\n--- per class ({summary['headline']['split']}, {head}) ---")
        print(f"{'class':<18}{'mAP50':>9}{'mAP50-95':>10}{'sd':>9}{'95% CI (corrected)':>26}")
        for cls, blk in entry['per_class'].items():
            a, b = blk.get('mAP50'), blk.get('mAP50-95')
            print(f'{cls:<18}{a["mean"]:>9.4f}{b["mean"]:>10.4f}{b["sd"]:>9.4f}'
                  f'{_ci(b):>26}')

    for cid, c in (summary.get('contrasts') or {}).items():
        s = c['stats']['mAP50-95']
        print(f"\n--- paired contrast: {cid} ({c['a']} - {c['b']}, {c['where']}) ---")
        print(f"    {c['description']}")
        multi = c.get('n_runs', 0) > c.get('n_folds', 0)
        print(f"{'run':<9}{c['a']:>12}{c['b']:>12}{'delta':>10}"
              + ('   (test is over folds; seeds averaged within fold)' if multi else ''))
        for r in c['per_fold']:
            v = r['mAP50-95']
            print(f"f{r['fold'] + 1}/s{r['seed']:<5}{v['a']:>12.4f}{v['b']:>12.4f}"
                  f"{v['delta']:>+10.4f}")
        if s.get('n', 0) < 2:
            print('  n<2: no test'); continue
        print(f"{'mean':<9}{'':>12}{'':>12}{s['mean']:>+10.4f}")
        print(f"  sd {s['sd']:.4f}   wins {s['wins']}/{s['n']}")
        if s['corrected']['t'] is None:
            print(f"  {s.get('note', 'no test')}")
            continue
        print(f"  corrected t({s['df']}) = {s['corrected']['t']:.2f}   "
              f"p = {fmt_p(s['corrected']['p'])}   "
              f"95% CI [{s['corrected']['ci'][0]:+.4f}, {s['corrected']['ci'][1]:+.4f}]"
              f"   (naive p = {fmt_p(s['naive']['p'])})")
        if s['corrected']['p'] >= s['alpha']:
            print(f"  not resolved -- and underpowered, not null: this design could only "
                  f"have seen |delta| > {s['mde']:.4f}, observed {abs(s['mean']):.4f}")

    odd = {k: v for k, v in summary['batch_actual'].items() if v is not None} or {}
    vals = set(odd.values())
    if len(vals) > 1:
        print(f'\nWARNING: folds did not all train at the same batch: {odd}\n'
              f'  a fold that quietly halved is not the same configuration and its '
              f'score sits in the sd looking like data variance')
    if partial:
        print(f"\nincomplete run(s) with no eval.json: {', '.join(partial)}")
    ctx = summary.get('context') or {}
    if ctx.get('single_split_noise_floor'):
        print(f"\ncontext: the single-split spread across the 17-run baseline sweep was "
              f"{ctx['single_split_noise_floor']} mAP50-95.\n"
              f"  That is why this experiment exists. It is NOT a threshold to test "
              f"against -- quote the interval above.")


def render_md(summary: dict, json_path: Path) -> str:
    head, lead = summary['primary_head'], summary['headline']['split']
    entry = summary['aggregate'][lead]['heads'].get(head, {})
    c = summary['correction']
    L = ['<!-- table_kfold_results -- generated by codebase/kfold/kfold_analysis.py; '
         'do not edit by hand. -->',
         f'<!-- Source of record: {json_path} -->', '',
         f"# K-fold cross-validation — baseline arm", '',
         f"**Model.** {summary['model']} · recipe resolved from "
         f"`{summary['recipe_source']}`  ",
         f"**Design.** K={summary['k']}, seeds={summary['seeds']}, "
         f"{summary['runs']} runs, {lead} split, `{head}` head  ",
         f"**One arm.** {summary['design']}", '',
         '> **Read the design before the numbers.** Each of the K models is trained on '
         'K−1 folds and evaluated on a *single held-out test set common to all folds*. '
         'The standard deviation is therefore the sensitivity of the training procedure '
         'to the training partition — not out-of-fold dispersion, which is what '
         '"5-fold cross-validation" usually denotes.', '',
         '## Headline', '',
         '| Metric | Mean | sd | 95% CI (corrected) | 95% CI (naive) | min | max |',
         '|---|---|---|---|---|---|---|']
    for k in HEADLINE:
        v = entry.get(k)
        if not v:
            continue
        L.append(f"| {k} | **{v['mean']:.4f}** | {v.get('sd', 0):.4f} | "
                 f"{_ci(v)} | {_ci(v, 'ci95_naive')} | "
                 f"{v['min']:.4f} | {v['max']:.4f} |")
    L += ['', f"**Quote the corrected interval.** {c['why'].capitalize()}. "
              f"{c['method']}, ρ = {c['rho']} ({c['rho_definition']}), which applies to "
              f"{c['applies_to']}. It does not model {c['not_modelled']}.", '']

    seeds = summary['seeds']
    L += ['## Per fold', '',
          (f'Each row is the mean over seeds {seeds} for that fold. The fold is the '
           f'resampling unit: two seeds share a training partition, so they are averaged '
           f'into their fold rather than counted as extra samples.'
           if len(seeds) > 1 else ''), '',
          f'| Fold | ' + ' | '.join(HEADLINE) + ' |',
          '|---|' + '---|' * len(HEADLINE)]
    for key, st_ in summary['by_fold'].items():
        L.append(f"| {int(key) + 1} | " + ' | '.join(
            f"{st_[k]['mean']:.4f}" if st_.get(k) else '--' for k in HEADLINE) + ' |')
    L.append(f"| **Mean ± sd** | " + ' | '.join(
        f"{entry[k]['mean']:.4f} ± {entry[k]['sd']:.4f}" if entry.get(k) else '--'
        for k in HEADLINE) + ' |')
    L.append('')

    if entry.get('per_class'):
        L += ['## Per class', '',
              '| Class | mAP50 | mAP50-95 | sd | 95% CI (corrected) |',
              '|---|---|---|---|---|']
        for cls, blk in entry['per_class'].items():
            a, b = blk.get('mAP50'), blk.get('mAP50-95')
            L.append(f"| {cls} | {a['mean']:.4f} | {b['mean']:.4f} | {b['sd']:.4f} | "
                     f"{_ci(b)} |")
        L += ['', 'Class-level instance counts are far smaller than the pooled test set, '
                  'so these intervals are correspondingly wide. Report them; do not rank '
                  'on them.', '']

    for cid, ct in (summary.get('contrasts') or {}).items():
        L += [f"## Paired contrast — `{cid}`", '',
              f"{ct['description']} ({ct['where']}). Both readings come from the **same "
              f"checkpoint**, so the fold is a true block and no second training run is "
              f"involved.", '',
              f"| Fold | {ct['a']} | {ct['b']} | Δ (mAP50-95) |", '|---|---|---|---|']
        for r in ct['per_fold']:
            v = r['mAP50-95']
            L.append(f"| {r['fold'] + 1} | {v['a']:.4f} | {v['b']:.4f} | "
                     f"{v['delta']:+.4f} |")
        s = ct['stats']['mAP50-95']
        if s.get('n', 0) < 2 or s['corrected']['t'] is None:
            L += [f"| **Mean** | | | **{s['mean']:+.4f}** |", '',
                  f"*{s.get('note', 'n < 2')}: no test.*", '']
            continue
        L += [f"| **Mean** | | | **{s['mean']:+.4f}** |", '',
              f"Paired sd {s['sd']:.4f} · wins {s['wins']}/{s['n']}", '',
              '| Test | t | p | 95% CI |', '|---|---|---|---|',
              f"| Naive paired *t*({s['df']}) | {s['naive']['t']:.2f} | "
              f"{fmt_p(s['naive']['p'])} | [{s['naive']['ci'][0]:+.4f}, "
              f"{s['naive']['ci'][1]:+.4f}] |",
              f"| **Corrected** | **{s['corrected']['t']:.2f}** | "
              f"**{fmt_p(s['corrected']['p'])}** | "
              f"[{s['corrected']['ci'][0]:+.4f}, {s['corrected']['ci'][1]:+.4f}] |",
              f"| Sign test (exact) | — | {fmt_p(s['sign_test']['p_two_sided'])} | — |",
              '']
        if s['corrected']['p'] >= s['alpha']:
            L += [f"Not resolved — and **underpowered, not null**: this design could only "
                  f"have seen |Δ| > {s['mde']:.4f}, and |Δ| = {abs(s['mean']):.4f}. "
                  f"The sign test cannot reach 0.05 at n={s['sign_test']['n']} either; "
                  f"its floor is {s['sign_test']['min_attainable_two_sided_p']:.4f}.", '']

    L += ['## Variance', '', summary['variance_note'], '']
    ctx = summary.get('context') or {}
    if ctx:
        L += ['## Context — why this run exists', '']
        if ctx.get('baseline_single_split_test'):
            b = ctx['baseline_single_split_test']
            L += [f"The single-split baseline reported "
                  + ', '.join(f'{k} {v}' for k, v in b.items())
                  + ' on one 70:15:15 partition, with no error bar.']
        if ctx.get('single_split_noise_floor'):
            L += [f"The split-to-split spread across that 17-run sweep was "
                  f"**{ctx['single_split_noise_floor']} mAP50-95** — large enough that "
                  f"most gaps in that table are not resolvable from one split. This "
                  f"experiment replaces the point with an interval.", '',
                  '*The noise floor is context, not a threshold to test against.*', '']
    L += ['## Scope', '',
          'This is a **one-arm** result: a mean and its uncertainty, no comparison. '
          'Hyperparameter tuning is out of scope for this study, and no sentence of the '
          'form "X is better than Y" can be supported by this design. The two paired '
          'contrasts above are the exception that proves it — both compare two *readings '
          'of one checkpoint*, never two configurations.', '']
    return '\n'.join(L) + '\n'


def write_csv(path: Path, summary: dict, runs: list) -> None:
    """Per-run rows plus mean/sd rows, in one file.

    Mean and sd as extra rows rather than a second file: whoever opens the CSV to check a
    fold is the same person who needs the aggregate, and a second file goes stale alone.
    """
    splits = list(summary['aggregate'])
    rows = []
    for fold, seed, r in sorted(runs):
        for split in splits:
            blk = r.get('splits', {}).get(split)
            for tag, m in (blk or {}).get('metrics', {}).items():
                row = {'fold': fold, 'seed': seed, 'split': split, 'head': tag,
                       'selection_statistic': bool((blk or {}).get('selection_statistic')),
                       'batch_actual': summary['batch_actual'].get(
                           f'fold_{fold}-seed_{seed}'),
                       **{k: m[k] for k in HEADLINE},
                       'inference_ms': m['speed_ms'].get('inference'),
                       'postprocess_ms': m['speed_ms'].get('postprocess')}
                for cls, pc in m['per_class'].items():
                    row[f'{cls}_mAP50'] = pc['mAP50']
                    row[f'{cls}_mAP50-95'] = pc['mAP50-95']
                rows.append(row)
    for split in splits:
        for tag, entry in summary['aggregate'][split]['heads'].items():
            for stat in ('mean', 'sd'):
                rows.append({'fold': stat, 'seed': '', 'split': split, 'head': tag,
                             'selection_statistic':
                                 summary['aggregate'][split]['selection_statistic'],
                             **{k: (entry[k] or {}).get(stat) for k in HEADLINE},
                             'inference_ms': (entry['inference_ms'] or {}).get(stat),
                             **{f'{cls}_{mk}': (v or {}).get(stat)
                                for cls, blk in entry['per_class'].items()
                                for mk, v in blk.items() if mk in ('mAP50', 'mAP50-95')}})
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def write_outputs(cfg: dict, summary: dict, runs: list, paper_copy=True) -> list[Path]:
    """Write JSON, Markdown and CSV to result_dir, and mirror the tables into paper-cvc/.

    `paper_copy` is off whenever the caller redirected result_dir (`--out`), because the
    reason to redirect is a scratch or exploratory run and those must not reach the paper
    tree. Getting this wrong is not a cosmetic mistake -- it silently replaces a results
    table the paper is authored from with numbers from somewhere else.
    """
    out = Path(cfg['analysis']['result_dir'])
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / 'kfold_results.json'
    json_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    md_path = out / 'kfold_results.md'
    md_path.write_text(render_md(summary, json_path), encoding='utf-8')
    csv_path = out / 'kfold_table.csv'
    write_csv(csv_path, summary, runs)

    paths = [json_path, md_path, csv_path]
    if not paper_copy:
        return paths

    # A copy under the paper tree, so paper-cvc/ is authored from a file it owns rather than
    # from a path into codebase/run.
    paper = CODEBASE.parent / 'paper-cvc' / 'fig' / 'results'
    try:
        paper.mkdir(parents=True, exist_ok=True)
        (paper / 'table_kfold_results.md').write_text(
            render_md(summary, json_path), encoding='utf-8')
        (paper / 'table_kfold_results.json').write_text(
            json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        paths.append(paper / 'table_kfold_results.md')
    except OSError as e:                    # a checkout without paper-cvc/ must still analyse
        print(f'note: paper copy skipped ({e})')
    return paths


# ======================================================================================
# Between-arm paired comparison
# ======================================================================================

def compare_arms(cfg: dict, a_project, b_project, a_name='A', b_name='B',
                 split='test', head_a=None, head_b=None) -> dict:
    """Paired K-fold comparison of two ARMS trained on identical folds.

    This is the only design in this directory that can support "X is better than Y", and
    it is legitimate for the same reason the within-checkpoint contrasts are: the fold is a
    true block. Both arms trained on the SAME five fold trees, so differencing within a
    fold removes the partition difficulty that dominates everything else here -- fold 3's
    val set is hard enough to move a score by 0.09, and that term cancels exactly when the
    two arms meet on it.

    Seeds are collapsed into their fold before the test, for the same reason as everywhere
    else in this file: K blocks, not K*S. If the two arms were run at different seed sets,
    only the folds they share are used and the mismatch is reported rather than averaged
    over quietly.

    Heads differ between families -- yolo26 exposes one2many/one2one, rtdetr only
    `default` -- so each arm names its own and the output records which, because a
    comparison of yolo26n's NMS head against rtdetr's only head is a different claim from
    one against its NMS-free head.
    """
    an = cfg['analysis']
    rho, alpha = float(an['rho']), float(an['alpha'])
    out = {'design': 'paired: two arms, identical folds, differenced within fold',
           'split': split, 'a': a_name, 'b': b_name,
           'rho': rho, 'alpha': alpha, 'contrasts': {}}

    def _load(project, want_head):
        runs, _ = load_runs(project)
        got = {}
        for f, sd_, r in runs:
            blk = r.get('splits', {}).get(split, {}).get('metrics', {})
            h = want_head if want_head in blk else r.get('primary_head')
            if h not in blk:
                h = next(iter(blk), None)
            if h:
                got.setdefault(f, []).append((sd_, blk[h], h))
        return got

    A, B = _load(a_project, head_a), _load(b_project, head_b)
    shared = sorted(set(A) & set(B))
    out['folds'] = shared
    out['missing'] = {a_name: sorted(set(B) - set(A)), b_name: sorted(set(A) - set(B))}
    out['heads'] = {a_name: sorted({h for v in A.values() for _, _, h in v}),
                    b_name: sorted({h for v in B.values() for _, _, h in v})}
    out['seeds'] = {a_name: sorted({sd for v in A.values() for sd, _, _ in v}),
                    b_name: sorted({sd for v in B.values() for sd, _, _ in v})}
    if not shared:
        out['error'] = 'no fold has a run in both arms'
        return out

    for metric in ('mAP50', 'mAP50-95'):
        rows = []
        for f in shared:
            av = st.mean([m[metric] for _, m, _ in A[f]])
            bv = st.mean([m[metric] for _, m, _ in B[f]])
            rows.append({'fold': f, 'a': av, 'b': bv, 'delta': av - bv})
        stats = paired([r['delta'] for r in rows], rho, alpha)
        stats['a_mean'] = st.mean([r['a'] for r in rows])
        stats['b_mean'] = st.mean([r['b'] for r in rows])
        out['contrasts'][metric] = {'per_fold': rows, 'stats': stats}
    return out


def render_compare_md(cmp: dict) -> str:
    a, b = cmp['a'], cmp['b']
    L = ['<!-- generated by codebase/kfold/kfold_analysis.py --compare; '
         'do not edit by hand. -->', '',
         f'# Paired K-fold: {a} vs {b}', '',
         f"**Design.** {cmp['design']}  ",
         f"**Split.** {cmp['split']}  ",
         f"**Folds.** {[f + 1 for f in cmp['folds']]}  ",
         f"**Heads.** {a}: {cmp['heads'][a]} · {b}: {cmp['heads'][b]}  ",
         f"**Seeds.** {a}: {cmp['seeds'][a]} · {b}: {cmp['seeds'][b]}"
         + ('  \n⚠️ *seed sets differ between arms; seeds are averaged within fold, so '
            'the comparison is of fold means, not seed-matched runs*'
            if cmp['seeds'][a] != cmp['seeds'][b] else ''), '',
         '> Δ is **' + a + ' − ' + b + '**. Both arms trained on the same fold trees, so '
         'differencing within fold removes partition difficulty — the term that dominates '
         'this dataset. The corrected *t* additionally accounts for the training-set '
         'overlap between folds.', '']
    if cmp.get('error'):
        return '\n'.join(L + [f"**{cmp['error']}**", ''])
    for metric, blk in cmp['contrasts'].items():
        s = blk['stats']
        # The direction is spelled out in the header, not only in the prose above it: in a
        # two-column comparison a bare 'Δ' reads as right-minus-left as often as
        # left-minus-right, and a sign error in a results table is not recoverable by the
        # reader.
        L += [f'## {metric}', '', f'| Fold | {a} | {b} | Δ ({a} − {b}) |',
              '|---|---|---|---|']
        L += [f"| {r['fold'] + 1} | {r['a']:.4f} | {r['b']:.4f} | {r['delta']:+.4f} |"
              for r in blk['per_fold']]
        L.append(f"| **Mean** | {s['a_mean']:.4f} | {s['b_mean']:.4f} | "
                 f"**{s['mean']:+.4f}** |")
        if s.get('n', 0) < 2 or s['corrected']['t'] is None:
            L += ['', f"*{s.get('note', 'n < 2')}: no test.*", '']
            continue
        sig = s['corrected']['p'] < s['alpha']
        L += ['', f"Paired sd {s['sd']:.4f} · wins {s['wins']}/{s['n']}", '',
              '| Test | t | p | 95% CI |', '|---|---|---|---|',
              f"| Naive paired *t*({s['df']}) | {s['naive']['t']:.2f} | "
              f"{fmt_p(s['naive']['p'])} | [{s['naive']['ci'][0]:+.4f}, "
              f"{s['naive']['ci'][1]:+.4f}] |",
              f"| **Corrected** | **{s['corrected']['t']:.2f}** | "
              f"**{fmt_p(s['corrected']['p'])}** | "
              f"[{s['corrected']['ci'][0]:+.4f}, {s['corrected']['ci'][1]:+.4f}] |",
              f"| Sign test (exact) | — | {fmt_p(s['sign_test']['p_two_sided'])} | — |",
              '',
              f"**{a} is {'significantly ' if sig else 'not significantly '}"
              f"{'ahead of' if s['mean'] > 0 else 'behind'} {b} on {metric}"
              f" after correction.**", '']
        if not sig:
            L += [f"Underpowered rather than null: this design resolves only "
                  f"|Δ| > {s['mde']:.4f}, and |Δ| = {abs(s['mean']):.4f}. The sign test "
                  f"floor at n={s['sign_test']['n']} is "
                  f"{s['sign_test']['min_attainable_two_sided_p']:.4f}, so it cannot "
                  f"reach {s['alpha']} either.", '']
    return '\n'.join(L) + '\n'


# ======================================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', default=None, help='path to kfold.yaml')
    ap.add_argument('--project', default=None, help='override common.project')
    ap.add_argument('--out', default=None, help='override analysis.result_dir')
    ap.add_argument('--quiet', action='store_true', help='write files, no console report')
    ap.add_argument('--compare', nargs=2, metavar=('ARM_A', 'ARM_B'), default=None,
                    help='paired comparison of two arms: two project trees, e.g. '
                         '`--compare run/kfold-baseline run/kfold-rtdetr-l`')
    ap.add_argument('--names', nargs=2, metavar=('A', 'B'), default=None,
                    help='display names for --compare (default: directory basenames)')
    ap.add_argument('--heads', nargs=2, metavar=('HEAD_A', 'HEAD_B'), default=None,
                    help="head per arm for --compare, e.g. `one2many default`")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.project:
        cfg['common']['project'] = str(
            Path(args.project) if Path(args.project).is_absolute()
            else CODEBASE / args.project)
    if args.out:
        cfg['analysis']['result_dir'] = args.out

    if args.compare:
        pa, pb = (Path(x) if Path(x).is_absolute() else CODEBASE / x
                  for x in args.compare)
        na, nb = args.names or (pa.name.replace('kfold-', ''),
                                pb.name.replace('kfold-', ''))
        ha, hb = args.heads or (None, None)
        cmp = compare_arms(cfg, pa, pb, na, nb, head_a=ha, head_b=hb)
        out = Path(args.out or cfg['analysis']['result_dir'])
        out.mkdir(parents=True, exist_ok=True)
        stem = f'paired_{na}_vs_{nb}'
        (out / f'{stem}.json').write_text(json.dumps(cmp, indent=2) + '\n',
                                          encoding='utf-8')
        (out / f'{stem}.md').write_text(render_compare_md(cmp), encoding='utf-8')
        if not args.quiet:
            print(render_compare_md(cmp))
        print(f"written: {out / f'{stem}.json'}\n         {out / f'{stem}.md'}")
        return cmp

    runs, partial = load_runs(cfg['common']['project'])
    if not runs:
        raise SystemExit(
            f"no eval.json under {cfg['common']['project']} -- nothing to analyse.\n"
            f"Run `python kfold_train.py` first (5 folds x 100 epochs), or point "
            f"--project at a tree that has been trained.")
    summary = analyse(cfg, runs, partial)
    # A redirected result_dir or project means this is not the canonical run; keep it out
    # of paper-cvc/.
    paths = write_outputs(cfg, summary, runs,
                          paper_copy=not (args.out or args.project))
    if not args.quiet:
        print_report(summary, partial)
    print('\nwritten: ' + '\n         '.join(str(p) for p in paths))
    return summary


def analyse(cfg: dict, runs: list, partial: list | None = None) -> dict:
    """aggregate() plus the bookkeeping kfold_train.py also wants. One entry point."""
    summary = aggregate(cfg, runs)
    summary['incomplete_runs'] = list(partial or [])
    return summary


if __name__ == '__main__':
    main()
