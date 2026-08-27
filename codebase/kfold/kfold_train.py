"""RoadSight K-fold cross-validation. Config lives in kfold.yaml.

    python kfold_train.py                  # every fold, train + evaluate
    python kfold_train.py --folds 0,3      # a subset (resume a killed sweep)
    python kfold_train.py --eval           # re-aggregate, no training

WHAT THIS ANSWERS
-----------------
tune.py's 100-trial search moved the test-split numbers by +0.014 mAP50 and +0.016
mAP50-95, and printed its own caveat: both deltas sit inside the 0.032 split-to-split
standard deviation measured across the 17-run sweep, so a single tuned run cannot tell
a real gain from resampling noise. This script trains the tuned recipe on all K folds
and reports mean +/- std, which can.

The folds are kfold_split.py's: site-grouped, stratified, and materialised as symlinks,
with the 229 test images held out of every one of them. That last property is what makes
the headline number possible -- all K checkpoints are scored on the SAME unseen test
split, so the K values are samples of one quantity and their spread is a standard
deviation rather than a mixture of noise and split difficulty.

WHAT IS REPORTED, AND WHY IT IS TEST
------------------------------------
Per-epoch validation runs on the fold's val images, and that is what selects best.pt --
it cannot be redirected, because the trainer builds its loader from `val` whenever a
`val:` key exists (trainer.py:275). Fold-val mAP is therefore a selection statistic:
it is the maximum over ~100 epochs of a noisy estimate, biased upward by however many
epochs it got to pick from. It is still measured and stored, flagged
`selection_statistic: true`, because the per-fold val-test gap is a useful overfitting
readout -- but the CV result quoted in the paper is the test row.

Both YOLO26 heads are scored on every split. one2many (NMS, end2end=False) is what we
deploy and what `common.primary_head` quotes; one2one is the NMS-free head it ships.

Most of the machinery is train.py's -- `_metrics`, the OOM predicate, the verify and
summary callbacks. Importing rather than re-deriving keeps one definition of "what a
metric is", so a baseline row and a fold row cannot silently stop being comparable.
"""

import os

# Must precede the torch import, and therefore the train.py import (which pulls in torch):
# read once when the CUDA allocator initialises.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import argparse
import csv
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

# Two anchors, the split season/ and tune/ use. HERE owns what belongs to this
# folder -- the config. CODEBASE owns the shared trees: data/ is the dataset every
# stage reads, run/ is where training output lives with the other sweeps.
# Anchoring on the file rather than the cwd means the script runs the same from the
# repo root, from codebase/, or from codebase/kfold/.
HERE = Path(__file__).resolve().parent      # codebase/kfold
CODEBASE = HERE.parent                      # codebase -- where data/, run/ and train.py live

# This script lives one level down from the modules it reuses (train/train.py).
# Prepending rather than appending so a stray same-named module elsewhere on the path
# cannot shadow the project's own -- the rule season/season_val.py already follows.
# CODEBASE/'train' rather than CODEBASE: `import train` with only CODEBASE on the path
# now finds the train/ DIRECTORY as an empty namespace package, which imports without
# error and fails later on attribute access.
for _p in (CODEBASE, CODEBASE / 'train'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import wandb
import yaml
from ultralytics import YOLO
from ultralytics.utils import LOGGER

import train as baseline
from train import _is_oom, _metrics, _record_progloss, _release, _summary, _verify

CONFIG_PATH = HERE / 'kfold.yaml'
PAPER_RESULTS_DIR = CODEBASE.parent / 'wacv' / 'fig' / 'results'

# Keys kfold_train.py consumes itself. Everything else under `fixed` and `hyp` is
# forwarded to model.train() verbatim, so a new shared setting is one edit in kfold.yaml.
_CONSUMED = {'batch', 'seed', 'data', 'project', 'name', 'device', 'model'}

# The four scalars the summary table and the paper quote. Speed and per-class numbers are
# aggregated too, but these are what a mean +/- std is printed for.
_HEADLINE = ('mAP50', 'mAP50-95', 'precision', 'recall')


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------

_INHERITABLE = ('fixed', 'hyp', 'provenance')


def load_config(path=None, path_keys=('folds_dir', 'test_data', 'project')):
    """Read a config, resolving relative paths against this file rather than the cwd.

    `inherit_from:` pulls whole blocks from another config, and the reading config's own
    keys win. season.yaml uses it to take `fixed`, `hyp` and `provenance` from kfold.yaml
    instead of copying them: the tuned recipe then has ONE definition, so the k-fold and
    cross-season experiments cannot silently drift into training different models and
    still be compared to each other. `inherit:` narrows which blocks come across.
    """
    path = Path(path) if path else CONFIG_PATH
    if not path.exists():
        raise SystemExit(f'config not found: {path}')
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))

    parent = cfg.pop('inherit_from', None)
    blocks = cfg.pop('inherit', None) or _INHERITABLE
    if parent:
        # Relative to the reading config's own directory first, so a config in a
        # sibling folder writes `../kfold/kfold.yaml` and means it; HERE is the
        # fallback so a bare `kfold.yaml` keeps working from anywhere.
        ppath = Path(parent) if os.path.isabs(parent) else (path.parent / parent)
        if not ppath.exists():
            ppath = HERE / parent
        if not ppath.exists():
            raise SystemExit(f'{path.name}: inherit_from {parent} not found')
        base = yaml.safe_load(ppath.read_text(encoding='utf-8')) or {}
        for block in blocks:
            cfg[block] = {**(base.get(block) or {}), **(cfg.get(block) or {})}
        LOGGER.info(f'[config] {path.name} inherits {list(blocks)} from {ppath.name}')

    # Against CODEBASE, not this folder: `data/folds`, `run/kfold` and
    # `tune/tune.yaml` are all siblings of kfold/, not children of it.
    common = cfg.setdefault('common', {})
    for key in path_keys:
        if common.get(key) and not os.path.isabs(common[key]):
            common[key] = str(CODEBASE / common[key])
    for key in ('best_hyperparameters', 'tune_config'):
        prov = cfg.setdefault('provenance', {})
        if prov.get(key) and not os.path.isabs(prov[key]):
            prov[key] = str(CODEBASE / prov[key])
    return cfg


def check_provenance(cfg, enforce=True):
    """Abort if `hyp` has drifted from the tuner's best_hyperparameters.yaml.

    kfold.yaml claims, in a block a reader will believe, that `hyp` is trial 27 of the
    100-trial search. A copied block rots the moment someone re-tunes, and a k-fold run
    against silently-stale hyperparameters produces a number that means nothing and looks
    exactly like a number that means something. So the claim is checked, not asserted.

    Compared as floats: the source file writes `batch: 8.0` and a hand-edit to `8` should
    not read as drift.
    """
    src = Path(cfg.get('provenance', {}).get('best_hyperparameters') or '')
    hyp = cfg.get('hyp') or {}
    if not src.exists():
        msg = f'provenance: {src} not found'
        if enforce:
            raise SystemExit(f'{msg} -- re-point provenance.best_hyperparameters or '
                             f'pass --no-provenance-check')
        LOGGER.warning(f'[kfold] {msg} (unchecked)')
        return {'checked': False, 'matches': None, 'source': str(src)}

    # The tuner writes its run summary as leading `#` comments; yaml.safe_load handles
    # those, but strip them anyway so a stray unparsable line cannot take the run down.
    raw = '\n'.join(l for l in src.read_text(encoding='utf-8').splitlines()
                    if not l.lstrip().startswith('#'))
    tuned = yaml.safe_load(raw) or {}

    diffs = []
    for key in sorted(set(tuned) | set(hyp)):
        a, b = tuned.get(key), hyp.get(key)
        same = (a is not None and b is not None
                and abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a))))
        if not same:
            diffs.append(f'{key}: tuned={a!r} kfold.yaml={b!r}')
    if diffs:
        detail = '\n  '.join(diffs)
        if enforce:
            raise SystemExit(f'kfold.yaml `hyp` does not match {src.name}:\n  {detail}\n'
                             f'Copy the tuned block verbatim, or pass '
                             f'--no-provenance-check to run a deliberate variant.')
        LOGGER.warning(f'[kfold] hyp differs from {src.name} ({len(diffs)} keys) -- '
                       f'this run is NOT the tuned config:\n  {detail}')
    else:
        LOGGER.info(f'[kfold] provenance ok: hyp matches {src.name} '
                    f'({len(hyp)} keys, trial '
                    f'{cfg.get("provenance", {}).get("best_iteration")})')
    return {'checked': True, 'matches': not diffs, 'source': str(src),
            'differences': diffs}


def discover_folds(folds_dir):
    """[(index, data.yaml)] for every fold_i kfold_split.py materialised.

    Read from disk rather than from a `k:` key in kfold.yaml, so the two cannot disagree:
    the fold tree is the thing being trained on, and a config that claims K=5 against four
    materialised folds would train four and report five.
    """
    folds = []
    for d in sorted(Path(folds_dir).glob('fold_*'), key=lambda p: int(p.name.split('_')[1])):
        yml = d / 'data.yaml'
        if yml.exists():
            folds.append((int(d.name.split('_')[1]), yml))
    if not folds:
        raise SystemExit(f'no folds under {folds_dir} -- run `python kfold_split.py` first')
    return folds


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------

def eval_fold(weights, run_dir, fold_data, test_data, device, splits, primary):
    """Score one fold's best.pt on each configured split, through every head it exposes.

    Two data yamls, deliberately. The fold's own yaml has no `test:` key -- kfold_split.py
    writes only train/ and val/ -- and the held-out test images are common to all folds
    anyway, so `test` is scored against data/data.yaml while `val` is scored against the
    fold. Routing test through the fold yaml would silently fall back to the fold's val
    images and produce K numbers that are not comparable to each other or to run/recipe.

    Each pass reloads the weights into a FRESH model: toggling end2end on the in-memory
    post-training model and re-validating raises KeyError('feats').
    """
    weights = Path(weights) if weights else None
    if not weights or not weights.exists():
        LOGGER.warning(f'[kfold] eval skipped: no weights at {weights}')
        return None

    probe = YOLO(str(weights))
    end2end = bool(getattr(probe.model.model[-1], 'end2end', False))
    del probe
    heads = (('one2one', True), ('one2many', False)) if end2end else (('default', None),)

    report = {'weights': str(weights), 'end2end': end2end, 'splits': {}}
    for split in splits:
        data = str(test_data) if split == 'test' else str(fold_data)
        scored = {}
        for tag, flag in heads:
            m = YOLO(str(weights))
            if flag is not None:
                m.model.model[-1].end2end = flag
            r = m.val(data=data, split=split, device=device, plots=False, verbose=False,
                      project=str(run_dir), name=f'eval-{split}-{tag}', exist_ok=True)
            scored[tag] = {**_metrics(r), 'data': data}
            del m
            _release()
        # Recorded on the split, not in a comment, so a downstream reader cannot mistake
        # the fold-val row for an unbiased estimate.
        report['splits'][split] = {'metrics': scored,
                                   'selection_statistic': split == 'val'}
        head = primary if (end2end and primary in scored) else next(iter(scored))
        p = scored[head]
        flag_ = '  (selection statistic)' if split == 'val' else ''
        LOGGER.info(f'[kfold] {run_dir.name} {split} [{head}]: mAP50 {p["mAP50"]:.4f} '
                    f'mAP50-95 {p["mAP50-95"]:.4f} P {p["precision"]:.3f} '
                    f'R {p["recall"]:.3f}{flag_}')

    report['primary_head'] = (primary if end2end and primary in report['splits'][splits[0]]['metrics']
                              else 'default')
    (run_dir / 'eval.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

def _run(fold, fold_data, seed, batch, cfg):
    """One W&B run: train one fold at one seed, then score the checkpoint."""
    common, wb = cfg['common'], cfg.get('wandb', {})
    name = f'fold_{fold}-seed_{seed}'
    out_root = Path(common['project'])
    run_dir = out_root / name

    kwargs = {k: v for k, v in {**cfg.get('fixed', {}), **cfg.get('hyp', {})}.items()
              if k not in _CONSUMED}

    with wandb.init(project=wb.get('project', 'RoadSight-kfold'), name=name,
                    group=wb.get('group') or f'kfold-{Path(common["model"]).stem}',
                    job_type=wb.get('job_type', 'kfold'),
                    tags=['kfold', f'fold_{fold}', f'seed_{seed}'],
                    config={'fold': fold, 'seed': seed, 'batch': batch,
                            'fold_data': str(fold_data),
                            'tuned_trial': cfg.get('provenance', {}).get('best_iteration')}):
        baseline._PROGLOSS.clear()   # module-level in train.py; _run() may be re-entered
        model = YOLO(common['model'])
        model.add_callback('on_train_start', _verify)
        model.add_callback('on_train_epoch_start', _record_progloss)
        model.add_callback('on_train_end', _summary)
        model.train(data=str(fold_data), project=str(out_root), name=name, exist_ok=True,
                    device=common['device'], batch=batch, seed=seed, **kwargs)
        best = getattr(model.trainer, 'best', None)
        del model
        _release()

        report = eval_fold(best, run_dir, fold_data, common['test_data'],
                           common['device'], list(common.get('eval_splits') or ('test',)),
                           common.get('primary_head'))
        # W&B second: Ultralytics' on_train_end calls run.finish(), so wandb.run is often
        # None by here -- leading with it silently writes nothing.
        if report and wandb.run is not None:
            wandb.run.summary.update({
                f'{s}/{h}/{k}': v
                for s, blk in report['splits'].items()
                for h, row in blk['metrics'].items()
                for k, v in row.items() if isinstance(v, (int, float))})
    return report


def train_fold(fold, fold_data, seed, cfg):
    """Train one fold, halving the batch and retrying on CUDA OOM.

    Outer of two layers, same as train.py: Ultralytics halves inside _do_train, but only
    on the first epoch and only three times, and a fold that dies in backward() on epoch 2
    reaches us instead. The tuned batch is 8 and yolo26n measures 1.35 GB there, so this
    should never fire -- but a fold that silently trained at batch 4 while its four
    siblings trained at 8 would put a fake outlier in the standard deviation, so the batch
    actually used is recorded in each run's verify.json and echoed in the summary.
    """
    common = cfg['common']
    batch = int(float(cfg['hyp']['batch']))
    min_batch = int(common.get('min_batch', 4))
    while True:
        try:
            return _run(fold, fold_data, seed, batch, cfg)
        except Exception as e:
            _release()
            if not _is_oom(e) or batch <= min_batch:
                raise
            batch //= 2
            LOGGER.warning(f'fold_{fold}-seed_{seed}: CUDA OOM at batch {batch * 2}, '
                           f'retrying at {batch}')


# --------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------

def _stats(values):
    """mean / std / min / max over the folds, with the raw values kept.

    Sample standard deviation (n-1), which is the estimator that matches the claim being
    made: these K runs are a sample of the training procedure, not the population of it.
    Undefined at n=1, where 0.0 is returned and `n` in the same dict says why.
    """
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    return {'mean': statistics.mean(values),
            'std': statistics.stdev(values) if len(values) > 1 else 0.0,
            'min': min(values), 'max': max(values),
            'n': len(values), 'values': values}


def _load_reports(cfg, folds, seeds):
    """[(fold, seed, report)] for every run that produced an eval.json."""
    out_root = Path(cfg['common']['project'])
    found, missing = [], []
    for fold, _ in folds:
        for seed in seeds:
            path = out_root / f'fold_{fold}-seed_{seed}' / 'eval.json'
            if path.exists():
                found.append((fold, seed, json.loads(path.read_text(encoding='utf-8'))))
            else:
                missing.append(f'fold_{fold}-seed_{seed}')
    return found, missing


def _batch_actual(run_dir):
    """The batch the run really used, from train.py's verify.json. None if absent."""
    for path in (run_dir / 'verify.json', *sorted(run_dir.glob('*/verify.json'))):
        if path.exists():
            try:
                return json.loads(path.read_text(encoding='utf-8')).get('batch_actual')
            except json.JSONDecodeError:
                return None
    return None


def aggregate(cfg, reports):
    """mean +/- std across runs, per split, per head, per metric -- plus per-class.

    Folds and seeds are separated: `by_fold` holds the fold-to-fold spread at a fixed
    seed (data variance, the kind the 0.032 noise floor measures) and `by_seed` the
    seed-to-seed spread within a fold (optimisation variance). Pooling them would report
    one number for two different questions.

    Deliberately NOT a pooled out-of-fold score. The K validation sets are disjoint and
    cover all 1187 images exactly once, so predictions could be concatenated and scored in
    one pass -- but that estimates a single model's accuracy over the whole pool, while the
    mean +/- std here estimates the procedure's accuracy and its variability, which is what
    the tuning claim needs.
    """
    common = cfg['common']
    primary = common.get('primary_head')
    splits = list(common.get('eval_splits') or ('test',))
    out_root = Path(common['project'])

    agg = {}
    for split in splits:
        heads = {}
        rows = [(f, s, r['splits'][split]) for f, s, r in reports if split in r['splits']]
        for head in {h for _, _, blk in rows for h in blk['metrics']}:
            picked = [(f, s, blk['metrics'][head]) for f, s, blk in rows
                      if head in blk['metrics']]
            entry = {k: _stats([m[k] for _, _, m in picked]) for k in _HEADLINE}
            entry['inference_ms'] = _stats(
                [m['speed_ms'].get('inference') for _, _, m in picked])
            entry['per_class'] = {
                cls: {k: _stats([m['per_class'][cls][k] for _, _, m in picked
                                 if cls in m['per_class']])
                      for k in ('mAP50', 'mAP50-95', 'precision', 'recall')}
                for cls in sorted({c for _, _, m in picked for c in m['per_class']})}
            entry['runs'] = [{'fold': f, 'seed': s} for f, s, _ in picked]
            heads[head] = entry
        agg[split] = {'heads': heads,
                      'selection_statistic': any(blk.get('selection_statistic')
                                                 for _, _, blk in rows)}

    def _grouped(split, head, key_fn):
        groups = {}
        for f, s, r in reports:
            m = r.get('splits', {}).get(split, {}).get('metrics', {}).get(head)
            if m:
                groups.setdefault(key_fn(f, s), []).append(m)
        return {str(k): {mk: _stats([m[mk] for m in v]) for mk in _HEADLINE}
                for k, v in sorted(groups.items())}

    head = primary if any(primary in agg[s]['heads'] for s in splits) else 'default'
    lead = splits[0]
    summary = {
        'generated': datetime.now().isoformat(timespec='seconds'),
        'model': common['model'],
        'k': len({f for f, _, _ in reports}),
        'seeds': sorted({s for _, s, _ in reports}),
        'runs': len(reports),
        'primary_head': head,
        'headline': {'split': lead, 'head': head,
                     **{k: agg[lead]['heads'].get(head, {}).get(k)
                        for k in _HEADLINE}},
        'aggregate': agg,
        'by_fold': _grouped(lead, head, lambda f, s: f),
        'by_seed': _grouped(lead, head, lambda f, s: s),
        'tuned_batch': int(float(cfg['hyp']['batch'])),
        'batch_actual': {f'fold_{f}-seed_{s}': _batch_actual(out_root / f'fold_{f}-seed_{s}')
                         for f, s, _ in reports},
        'provenance': cfg.get('provenance', {}),
    }

    # The comparison the run exists to make: is the tuned recipe's advantage bigger than
    # the fold-to-fold spread it has to clear?
    prov = cfg.get('provenance', {})
    base = (prov.get('untuned_baseline_test') or {}).get(head)
    single = (prov.get('tuned_single_run_test') or {}).get(head)
    if base and lead == 'test':
        verdict = {}
        for key in ('mAP50', 'mAP50-95'):
            st = agg[lead]['heads'].get(head, {}).get(key)
            if not st or key not in base:
                continue
            delta = st['mean'] - float(base[key])
            verdict[key] = {
                'kfold_mean': st['mean'], 'kfold_std': st['std'],
                'untuned_baseline': float(base[key]),
                'tuned_single_run': (float(single[key]) if single and key in single
                                     else None),
                'delta_vs_untuned': delta,
                # Two thresholds, both reported. The measured fold spread is the honest
                # one for THIS experiment; the 0.032 sweep figure is what the tuning
                # claim was originally judged against, kept so the two are comparable.
                'exceeds_fold_std': abs(delta) > st['std'] if st['std'] else None,
                'exceeds_sweep_noise_floor': abs(delta) > float(prov.get('noise_floor', 0)),
            }
        summary['verdict'] = verdict
    return summary


def write_outputs(cfg, summary, reports):
    """Per-run CSV, the aggregate JSON, and a Markdown table beside it."""
    out_root = Path(cfg['common']['project'])
    out_root.mkdir(parents=True, exist_ok=True)
    head, splits = summary['primary_head'], list(summary['aggregate'])

    rows = []
    for fold, seed, r in sorted(reports):
        for split in splits:
            blk = r.get('splits', {}).get(split)
            for tag, m in (blk or {}).get('metrics', {}).items():
                row = {'fold': fold, 'seed': seed, 'split': split, 'head': tag,
                       'selection_statistic': bool(blk.get('selection_statistic')),
                       'batch_actual': summary['batch_actual'].get(f'fold_{fold}-seed_{seed}'),
                       **{k: m[k] for k in _HEADLINE},
                       'inference_ms': m['speed_ms'].get('inference'),
                       'postprocess_ms': m['speed_ms'].get('postprocess')}
                for cls, pc in m['per_class'].items():
                    row[f'{cls}_mAP50'] = pc['mAP50']
                    row[f'{cls}_mAP50-95'] = pc['mAP50-95']
                rows.append(row)
    # mean/std as extra rows rather than a separate file: whoever opens the CSV to check a
    # fold is the same person who needs the aggregate, and a second file goes stale alone.
    for split in splits:
        for tag, entry in summary['aggregate'][split]['heads'].items():
            for stat in ('mean', 'std'):
                rows.append({'fold': stat, 'seed': '', 'split': split, 'head': tag,
                             'selection_statistic':
                                 summary['aggregate'][split]['selection_statistic'],
                             **{k: (entry[k] or {}).get(stat) for k in _HEADLINE},
                             'inference_ms': (entry['inference_ms'] or {}).get(stat),
                             **{f'{cls}_{mk}': (st or {}).get(stat)
                                for cls, blk in entry['per_class'].items()
                                for mk, st in blk.items() if mk in ('mAP50', 'mAP50-95')}})

    csv_path = out_root / 'kfold_table.csv'
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

    json_path = out_root / 'kfold_summary.json'
    json_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')

    # Results table: one row per fold plus a mean +/- std row, on the headline
    # split only. Markdown, not LaTeX -- the JSON beside it is the source of
    # record and the paper is authored from that.
    lead = summary['headline']['split']
    entry = summary['aggregate'][lead]['heads'].get(head, {})
    md = [f'<!-- table_kfold_results -- generated by kfold_train.py; '
          'do not edit by hand. -->',
          f'<!-- Source of record: {json_path} -->',
          '',
          f'{summary["model"]}, {lead} split, {head} head, K={summary["k"]}, '
          f'seeds={summary["seeds"]}',
          '',
          '| Fold | mAP50 | mAP50-95 | P | R |',
          '|---|---|---|---|---|']
    for key, st in summary['by_fold'].items():
        md.append(f'| {int(key) + 1} | ' + ' | '.join(
            f'{st[k]["mean"]:.4f}' if st.get(k) else '--' for k in _HEADLINE) + ' |')
    md.append('| **Mean** | ' + ' | '.join(
        f'{entry[k]["mean"]:.4f} +/- {entry[k]["std"]:.4f}' if entry.get(k) else '--'
        for k in _HEADLINE) + ' |')
    PAPER_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path = PAPER_RESULTS_DIR / 'table_kfold_results.md'
    md_path.write_text('\n'.join(md) + '\n', encoding='utf-8')
    (PAPER_RESULTS_DIR / 'table_kfold_results.json').write_text(
        json.dumps(summary, indent=2) + '\n', encoding='utf-8')

    LOGGER.info(f'[kfold] wrote {csv_path}, {json_path}, {md_path}')
    return csv_path, json_path, md_path


def print_summary(summary):
    """The console report: per fold, then mean +/- std, then the verdict."""
    head = summary['primary_head']
    for split, blk in summary['aggregate'].items():
        entry = blk['heads'].get(head)
        if not entry:
            continue
        note = '  [SELECTION STATISTIC -- best.pt was chosen on this]' \
            if blk['selection_statistic'] else ''
        print(f'\n=== {split} [{head}] ==={note}')
        print(f"{'fold':<8}{'mAP50':>9}{'mAP50-95':>10}{'P':>8}{'R':>8}")
        n = len(entry['mAP50']['values']) if entry.get('mAP50') else 0
        for i in range(n):
            run = entry['runs'][i]
            print(f"f{run['fold']}/s{run['seed']:<4}"
                  + ''.join(f'{entry[k]["values"][i]:>{w}.4f}'
                            for k, w in zip(_HEADLINE, (9, 10, 8, 8))))
        print(f"{'mean':<8}" + ''.join(f'{entry[k]["mean"]:>{w}.4f}'
                                       for k, w in zip(_HEADLINE, (9, 10, 8, 8))))
        print(f"{'std':<8}" + ''.join(f'{entry[k]["std"]:>{w}.4f}'
                                      for k, w in zip(_HEADLINE, (9, 10, 8, 8))))

    # A fold that quietly fell back to a smaller batch is not the tuned config, and would
    # sit in the standard deviation looking like data variance.
    odd = {k: v for k, v in summary['batch_actual'].items()
           if v is not None and v != summary.get('tuned_batch')}
    for verdict_key, v in (summary.get('verdict') or {}).items():
        print(f'\n{verdict_key}: k-fold {v["kfold_mean"]:.4f} +/- {v["kfold_std"]:.4f} '
              f'vs untuned {v["untuned_baseline"]:.4f} '
              f'(delta {v["delta_vs_untuned"]:+.4f})'
              + (f', single tuned run {v["tuned_single_run"]:.4f}'
                 if v['tuned_single_run'] is not None else ''))
        if v['exceeds_fold_std'] is False:
            print(f'  TIE: |delta| is inside the fold-to-fold std. The tuned gain is '
                  f'NOT resolved by this experiment -- report it as a tie, or add seeds.')
        elif v['exceeds_fold_std']:
            marker = '' if v['exceeds_sweep_noise_floor'] else \
                ' (but still inside the 0.032 sweep noise floor -- weak evidence)'
            print(f'  RESOLVED: |delta| exceeds the fold-to-fold std{marker}.')
    if odd:
        print(f'\nnote: batch differed from the tuned value in {odd} -- those folds are '
              f'not strictly the tuned config')


def log_aggregate_to_wandb(cfg, summary):
    """One extra W&B run holding the aggregate, so the mean +/- std is not only on disk."""
    wb = cfg.get('wandb', {})
    if not wb.get('summary_run', True):
        return
    head = summary['primary_head']
    with wandb.init(project=wb.get('project', 'RoadSight-kfold'),
                    name=f'kfold-summary-{summary["k"]}fold',
                    group=wb.get('group') or f'kfold-{Path(summary["model"]).stem}',
                    job_type='kfold-summary',
                    tags=['kfold', 'summary'],
                    config={'k': summary['k'], 'seeds': summary['seeds'],
                            'model': summary['model'], 'head': head}) as run:
        run.summary.update({
            f'{split}/{h}/{metric}/{stat}': (entry[metric] or {}).get(stat)
            for split, blk in summary['aggregate'].items()
            for h, entry in blk['heads'].items()
            for metric in _HEADLINE
            for stat in ('mean', 'std')})
        for key, v in (summary.get('verdict') or {}).items():
            run.summary.update({f'verdict/{key}/{k}': val for k, val in v.items()})
        art = wandb.Artifact('kfold_results', type='dataset')
        for name in ('kfold_summary.json', 'kfold_table.csv'):
            path = Path(cfg['common']['project']) / name
            if path.exists():
                art.add_file(str(path))
        run.log_artifact(art)


# --------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', default=None, help='path to kfold.yaml')
    ap.add_argument('--folds', default=None,
                    help='comma-separated fold indices (default: all materialised folds)')
    ap.add_argument('--seeds', default=None,
                    help='comma-separated seeds, overriding common.seeds')
    ap.add_argument('--eval', action='store_true',
                    help='re-aggregate existing fold checkpoints without retraining')
    ap.add_argument('--no-provenance-check', action='store_true',
                    help='allow `hyp` to differ from the tuner output (records the fact)')
    args = ap.parse_args()

    cfg = load_config(args.config)
    prov = check_provenance(cfg, enforce=not args.no_provenance_check)
    cfg.setdefault('provenance', {})['check'] = prov

    folds = discover_folds(cfg['common']['folds_dir'])
    if args.folds:
        wanted = {int(x) for x in args.folds.split(',') if x.strip()}
        unknown = wanted - {f for f, _ in folds}
        if unknown:
            raise SystemExit(f'no such fold(s) {sorted(unknown)}; '
                             f'{cfg["common"]["folds_dir"]} has {[f for f, _ in folds]}')
        folds = [(f, y) for f, y in folds if f in wanted]
    seeds = ([int(x) for x in args.seeds.split(',') if x.strip()] if args.seeds
             else [int(s) for s in (cfg['common'].get('seeds') or [0])])

    if not args.eval:
        planned = [(f, y, s) for f, y in folds for s in seeds]
        LOGGER.info(f'=== {len(planned)} run(s) | {len(folds)} fold(s) x {len(seeds)} '
                    f'seed(s) | model={cfg["common"]["model"]} '
                    f'| project={cfg["common"]["project"]} ===')
        failed = []
        for fold, fold_data, seed in planned:
            try:
                train_fold(fold, fold_data, seed, cfg)
            except Exception as e:
                # An overnight sweep must not lose the remaining folds to one bad run --
                # and K-1 folds still give a usable, if wider, standard deviation.
                LOGGER.error(f'fold_{fold}-seed_{seed} failed, continuing: {e}')
                failed.append(f'fold_{fold}-seed_{seed}')
            finally:
                _release()
        if failed:
            LOGGER.error(f'did not complete: {", ".join(failed)}')

    reports, missing = _load_reports(cfg, folds, seeds)
    if not reports:
        raise SystemExit('no fold produced an eval.json -- nothing to aggregate')
    if missing:
        LOGGER.warning(f'[kfold] aggregating over {len(reports)} run(s); '
                       f'no eval.json for: {", ".join(missing)}')

    summary = aggregate(cfg, reports)
    summary['missing_runs'] = missing
    write_outputs(cfg, summary, reports)
    print_summary(summary)
    log_aggregate_to_wandb(cfg, summary)


if __name__ == '__main__':
    main()
