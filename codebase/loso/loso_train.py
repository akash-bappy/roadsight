"""RoadSight leave-one-season-out cross-season validation. Config lives in loso.yaml.

    python loso_train.py                            # every season x seed
    python loso_train.py --seasons winter --seeds 0 # one fold, to smoke-test
    python loso_train.py --eval                     # re-aggregate, no training

WHAT THIS ANSWERS, AND WHAT season_val.py ANSWERS
-------------------------------------------------
season_val.py scores one all-season checkpoint on each season's images: how good is the
model on winter frames. Useful, and already reported -- test mAP50 runs summer 0.886 /
winter 0.709 around a pooled 0.813 -- but every one of those numbers is a SEEN-season
number, because that checkpoint trained on all three seasons.

This trains a model per season on the OTHER two and tests it on the held-out one. Nothing
about the held-out season reaches it, not through train and not through val, which is the
door that matters because Ultralytics selects best.pt on val. loso_split.py verifies both
before a tree is written; this script only trains what that verification passed.

THREE NUMBERS PER FOLD, AND WHICH ONE IS THE HEADLINE
-----------------------------------------------------
  plain    the whole held-out season. THE HEADLINE.
  matched  the held-out season's valid+test images -- which the POOLED checkpoint never
           trained on either. Both models are scored on this one yaml, so the seen-vs-
           unseen gap is a difference on identical images rather than a subtraction
           between two test sets that happen to have a sign.
  val      the fold's own val slice, from the two TRAINING seasons. In-distribution, and a
           SELECTION statistic: it is the maximum over ~100 epochs of a noisy estimate.
           Recorded because the val-minus-test gap is the domain-shift readout; marked
           `selection_statistic: true` wherever it appears. Never quote it as the result.

A fourth pass, `strict`, drops held-out images at capture sites the training seasons also
contain. It is built and available but NOT in loso.yaml's `variants`: the held-out axis
here is season and only season, and a survey drone flies the same junctions across
seasons. Adding it back is one config word and one eval pass -- no retraining, because a
variant is a val() call over a subset of the test images and touches nothing upstream.

WHAT NOT TO OVER-READ
---------------------
Three folds is three points; the folds train on unequal pools (806-1030 images, so holding
out autumn is the hardest fold for two independent reasons); and `hyp` was tuned on a
pooled split containing every held-out season.

Two more come from the metadata rather than the metrics, and they bound the claim harder
than the count of folds does. Season is assigned from visual APPEARANCE, not the calendar,
so one flight can supply frames labelled with two seasons: every dated summer frame and 61%
of autumn frames come from a capture day their own training pool also contains, and winter
is the only campaign-disjoint fold. Flight altitude then moves with the fold on top of that
-- mid_40to70m is 49% of winter against 4% of its training pool -- so the one clean fold
shifts season and altitude together and no gap here belongs to appearance alone.

All of them are written into the summary as `caveats` and printed, because each is a way to
read more out of this than it holds. The last two are computed from metadata.json at
aggregation time (`_domain_confounds`) rather than written down, so they follow the dataset
instead of going stale against it.

Most of the machinery is borrowed rather than rewritten: kfold_train's config loader and
provenance check, season_val's per-checkpoint scorer and figure helpers, train.py's
metrics, OOM predicate and callbacks. Importing them keeps one definition of "what a metric
is", so a LOSO row, a fold row and a cross-season row cannot silently stop being
comparable.
"""

import os

# Must precede the torch import, and therefore the train.py import: read once when the
# CUDA allocator initialises.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import argparse
import csv
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent      # codebase/loso
CODEBASE = HERE.parent                      # codebase -- where the shared modules live
# kfold_train and kfold_split live in their own folder alongside this one, so both
# directories go on the path: CODEBASE for train.py, CODEBASE/kfold for the k-fold pair.
for _p in (CODEBASE, CODEBASE / 'kfold', CODEBASE / 'train'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import wandb
from ultralytics import YOLO
from ultralytics.utils import LOGGER

import kfold_analysis as ka
import kfold_train as kf
import train as baseline
from kfold_split import METADATA_PATH, SEASON_ORDER

# The headline metric list has one definition, in kfold_analysis, so a LOSO row and a
# k-fold row cannot stop describing the same four quantities.
_HEADLINE = ka.HEADLINE


def _stats(values, rho=None, alpha=0.05):
    """Fold statistics for the LOSO tables: kfold_analysis.fold_mean, adapted.

    Two adaptations, both deliberate.

    `std` is emitted alongside `sd`. The LOSO tables, figures and W&B keys were written
    against the older name and read it in a dozen places; renaming them all to chase a
    two-character difference would touch more code than it clarifies, and an alias that is
    documented here is cheaper than a rename that is not. Both keys hold the same number.

    `rho` defaults to the analysis block's value rather than kfold's 0.25, because LOSO's
    geometry is different -- two seasons train, one whole season tests -- and silently
    correcting a LOSO interval by a k-fold constant would produce a number that is wrong
    in a way nothing in the output would reveal.
    """
    st = ka.fold_mean(values, rho if rho is not None else _RHO, alpha)
    if st is not None:
        st['std'] = st.get('sd', 0.0)
    return st


_RHO = 0.47   # replaced from loso.yaml's `analysis.rho` in load_config()
from season_val import SEASON_COLORS, _bar_labels, _figure_setup, _save_fig, score
from train import _is_oom, _record_progloss, _release, _summary, _verify

CONFIG_PATH = HERE / 'loso.yaml'

# Which data yaml each eval pass points at, and the human-readable gloss the tables use.
# `plain` is first because it is the headline; the order here is the reporting order.
VARIANT_YAML = {'plain': 'data.yaml',
                'strict': 'data_strict.yaml',
                'matched': 'data_matched.yaml'}
VARIANT_NOTE = {
    'plain': 'the whole held-out season',
    'strict': 'held-out season minus images at sites the training seasons also contain',
    'matched': "the held-out season's valid+test images, also unseen by the pooled model",
}
POOLED = 'pooled-all-season'

# Row labels for the manuscript table. The internal variant names are argument names, not
# prose: a reader meeting `plain` in a results table has to be told what it means, and a
# caption that has to define its own row labels is a caption doing the table's work. The
# order here is the row order within each season block -- the headline first, the
# in-distribution reference second, then the two halves of the paired comparison and the
# difference they exist to express.
TABLE_ROWS = [('plain', 'Held-out season'),
              ('val', 'Fold validation (selection statistic)'),
              ('matched', 'Matched subset (LOSO)')]
TABLE_POOLED_ROW = 'Matched subset (pooled)'
TABLE_GAP_ROW = 'Delta (LOSO - pooled)'


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------

def load_config(path=None):
    """loso.yaml, via kfold_train's loader so `inherit_from` and the path rules match.

    Two anchors, the same split season_val.py uses. `loso_dir` and `project` name paths
    under codebase/ -- the dataset is shared and checkpoints belong with the other training
    output -- while `result_dir`, `paper_dir`, `pooled_weights`, `pooled_reference` and
    `model` name paths inside THIS folder, so the reports stay self-contained.
    """
    global _RHO
    cfg = kf.load_config(path or CONFIG_PATH, path_keys=('loso_dir', 'project'))
    # Module-level so the _stats calls scattered through the table and figure code do not
    # each have to thread it through; set once, here, from the config that is actually in
    # use rather than from the default above.
    _RHO = float((cfg.get('analysis') or {}).get('rho', _RHO))
    common = cfg.setdefault('common', {})
    for key in ('result_dir', 'paper_dir', 'pooled_weights', 'pooled_reference'):
        if common.get(key) and not os.path.isabs(common[key]):
            common[key] = str((HERE / common[key]).resolve())
    # `model` is no longer set in loso.yaml -- it comes from the `recipe` block, which
    # resolve_recipe() fills in during main(). A value left here would be able to name a
    # different checkpoint from the one the recipe describes, with nothing to catch it, so
    # it is rejected rather than merged.
    if common.get('model'):
        raise SystemExit(
            "loso.yaml: `common.model` is no longer used -- the checkpoint comes from the "
            "`recipe` block (family + variant). Remove the key, or change `recipe` if you "
            "meant to train a different model.")
    return cfg


def discover_folds(cfg, seasons):
    """[(season, {variant: data.yaml})] for every fold loso_split.py materialised.

    Read from disk rather than trusted from the config, for kfold_train.discover_folds'
    reason: the tree is the thing being trained on, and a config naming a season whose
    directory was never built would report a fold that does not exist.
    """
    root = Path(cfg['common']['loso_dir'])
    folds, missing = [], []
    for season in seasons:
        yamls = {v: root / season / name for v, name in VARIANT_YAML.items()}
        if yamls['plain'].exists():
            folds.append((season, yamls))
        else:
            missing.append(season)
    if missing:
        raise SystemExit(f'no fold tree for {missing} under {root} -- run '
                         f'`python loso_split.py` first')
    return folds


def fold_facts(cfg):
    """{season: fold block} from loso_report.json -- image and instance counts per part.

    Read rather than recounted: loso_split.py already verified and wrote the composition,
    and a second count here could disagree with it without anything noticing.
    """
    path = Path(cfg['common']['loso_dir']) / 'loso_report.json'
    if not path.exists():
        LOGGER.warning(f'[loso] {path} missing -- rows will carry no n')
        return {}
    data = json.loads(path.read_text(encoding='utf-8'))
    return {f['held_out_season']: f for f in data.get('folds', [])}


def _part_of(variant):
    """Which tree in loso_report.json a variant's numbers describe."""
    return {'plain': 'test', 'strict': 'test_strict', 'matched': 'matched'}[variant]


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------

def eval_fold(weights, run_dir, season, yamls, facts, cfg):
    """Score one fold's best.pt on every configured variant, plus its own val slice.

    Delegates each pass to season_val.score(), which reloads the weights into a fresh
    model per head -- toggling end2end on a model that has already validated raises
    KeyError('feats') -- and returns both heads. One eval.json per run holds the lot.
    """
    common = cfg['common']
    val_args = dict(cfg.get('val') or {})
    weights = Path(weights) if weights else None
    if not weights or not weights.exists():
        LOGGER.warning(f'[loso] eval skipped: no weights at {weights}')
        return None

    variants = [v for v in VARIANT_YAML if v in (common.get('variants') or VARIANT_YAML)]
    report = {'season': season, 'weights': str(weights), 'variants': {}}
    for variant in variants:
        yml = yamls[variant]
        if not yml.exists():
            LOGGER.warning(f'[loso] {season}: no {yml.name}, skipping {variant}')
            continue
        scored, end2end = score(weights, yml, 'test', common['device'], run_dir,
                                f'eval-{variant}', val_args)
        fact = (facts.get(season, {}).get('parts', {}) or {}).get(_part_of(variant), {})
        report['variants'][variant] = {
            'data': str(yml), 'note': VARIANT_NOTE[variant], 'end2end': end2end,
            'images': fact.get('images'), 'instances': fact.get('instances'),
            'thin_classes': fact.get('thin_classes', []),
            'selection_statistic': False, 'metrics': scored}
        _log_row(f'{season}/{variant}', scored, common.get('primary_head'), fact)

    # The fold's own val slice: two training seasons, in-distribution, and the thing that
    # picked this checkpoint. Scored through the same path so the val-test gap is a
    # difference of like measurements, and flagged so it cannot be read as a result.
    scored, end2end = score(weights, yamls['plain'], 'val', common['device'], run_dir,
                            'eval-val', val_args)
    fact = (facts.get(season, {}).get('parts', {}) or {}).get('val', {})
    report['variants']['val'] = {
        'data': str(yamls['plain']), 'note': "the fold's own val slice, from the two "
        'training seasons', 'end2end': end2end,
        'images': fact.get('images'), 'instances': fact.get('instances'),
        'thin_classes': fact.get('thin_classes', []),
        'selection_statistic': True, 'metrics': scored}
    _log_row(f'{season}/val', scored, common.get('primary_head'), fact,
             suffix='  (selection statistic)')

    head = common.get('primary_head')
    first = next(iter(report['variants'].values()))
    report['primary_head'] = head if head in first['metrics'] else 'default'
    (run_dir / 'eval.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def _log_row(label, scored, primary, fact, suffix=''):
    head = primary if primary in scored else next(iter(scored))
    p = scored[head]
    LOGGER.info(f'[loso] {label} [{head}]: mAP50 {p["mAP50"]:.4f} '
                f'mAP50-95 {p["mAP50-95"]:.4f} P {p["precision"]:.3f} '
                f'R {p["recall"]:.3f} (n={fact.get("images", "?")} img / '
                f'{fact.get("instances", "?")} inst){suffix}')


def score_pooled(cfg, folds, facts):
    """The all-season checkpoint on each fold's `matched` yaml -- the paired control.

    Re-measured here rather than quoted from season/result/season_summary.json, for the
    reason that file's own header gives about pooled numbers: a control measured under
    different settings than the thing it controls is not a control. It is also a different
    image set from either of season_val's cells (valid+test together, not each apart), so
    quoting was never an option -- but those cell numbers are carried into the summary
    beside it, because a `matched` score far outside them means `val:` has drifted.

    Deterministic, so it runs once per season regardless of how many seeds the LOSO side
    has: the same weights on the same images with the same settings.
    """
    common = cfg['common']
    weights = Path(common.get('pooled_weights') or '')
    if not weights.exists():
        LOGGER.warning(f'[loso] no pooled checkpoint at {weights} -- '
                       'the paired comparison will be omitted')
        return {}
    val_args = dict(cfg.get('val') or {})
    out_dir = Path(common['result_dir']) / POOLED
    out = {}
    for season, yamls in folds:
        yml = yamls.get('matched')
        if not yml or not yml.exists():
            continue
        scored, end2end = score(weights, yml, 'test', common['device'], out_dir,
                                f'matched-{season}', val_args)
        fact = (facts.get(season, {}).get('parts', {}) or {}).get('matched', {})
        out[season] = {'data': str(yml), 'end2end': end2end,
                       'images': fact.get('images'), 'instances': fact.get('instances'),
                       'metrics': scored}
        _log_row(f'{POOLED}/matched/{season}', scored, common.get('primary_head'), fact,
                 suffix='  (trained on this season)')
    (out_dir / 'pooled.json').parent.mkdir(parents=True, exist_ok=True)
    (out_dir / 'pooled.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    return out


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

def _run(season, yamls, seed, batch, cfg, facts):
    """One W&B run: train one LOSO fold at one seed, then score the checkpoint."""
    common, wb = cfg['common'], cfg.get('wandb', {})
    name = f'{season}-seed_{seed}'
    out_root = Path(common['project'])
    run_dir = out_root / name
    fold_data = yamls['plain']

    # The baseline recipe, resolved from train.yaml by the same function kfold_train.py
    # uses. Formerly `cfg['fixed'] + cfg['hyp']`, i.e. the tuned trial-27 block inherited
    # from kfold.yaml -- see the note at the top of loso.yaml for why that is gone.
    kwargs = {k: v for k, v in cfg['recipe']['resolved'].items()
              if k not in kf._CONSUMED}

    with wandb.init(project=wb.get('project', 'RoadSight-loso'), name=name,
                    group=wb.get('group') or f'loso-{cfg["recipe"]["stem"]}',
                    job_type=wb.get('job_type', 'loso'),
                    tags=['loso', f'held_out_{season}', f'seed_{seed}'],
                    config={'held_out_season': season, 'seed': seed, 'batch': batch,
                            'fold_data': str(fold_data),
                            'train_images': (facts.get(season, {}).get('parts', {})
                                             .get('train', {}).get('images')),
                            'tuned_trial': cfg.get('provenance', {}).get('best_iteration')}):
        baseline._PROGLOSS.clear()   # module-level in train.py; _run() may be re-entered
        model = kf.WRAPPERS[cfg['recipe']['wrapper']](cfg['recipe']['model'])
        model.add_callback('on_train_start', _verify)
        model.add_callback('on_train_epoch_start', _record_progloss)
        model.add_callback('on_train_end', _summary)
        model.train(data=str(fold_data), project=str(out_root), name=name, exist_ok=True,
                    device=common['device'], batch=batch, seed=seed, **kwargs)
        best = getattr(model.trainer, 'best', None)
        del model
        _release()

        report = eval_fold(best, run_dir, season, yamls, facts, cfg)
        # W&B second: Ultralytics' on_train_end calls run.finish(), so wandb.run is often
        # None by here -- leading with it silently writes nothing.
        if report and wandb.run is not None:
            wandb.run.summary.update({
                f'{variant}/{head}/{k}': v
                for variant, blk in report['variants'].items()
                for head, row in blk['metrics'].items()
                for k, v in row.items() if isinstance(v, (int, float))})
    return report


def train_fold(season, yamls, seed, cfg, facts):
    """Train one fold, halving the batch and retrying on CUDA OOM.

    Same two-layer guard as train.py and kfold_train.py: Ultralytics halves inside
    _do_train, but only on the first epoch and only three times, and a fold that dies in
    backward() on epoch 2 reaches us instead. The batch actually used is recorded in each
    run's verify.json, so a fold that silently trained at 4 while its siblings trained at 8
    is visible in the summary rather than sitting in the spread as a fake outlier.
    """
    common = cfg['common']
    batch = int(cfg['recipe']['batch'])
    min_batch = int(common.get('min_batch', 4))
    while True:
        try:
            return _run(season, yamls, seed, batch, cfg, facts)
        except Exception as e:
            _release()
            if not _is_oom(e) or batch <= min_batch:
                raise
            batch //= 2
            LOGGER.warning(f'{season}-seed_{seed}: CUDA OOM at batch {batch * 2}, '
                           f'retrying at {batch}')


# --------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------

def _load_reports(cfg, folds, seeds):
    """[(season, seed, report)] for every run that produced an eval.json."""
    out_root = Path(cfg['common']['project'])
    found, missing = [], []
    for season, _ in folds:
        for seed in seeds:
            path = out_root / f'{season}-seed_{seed}' / 'eval.json'
            if path.exists():
                found.append((season, seed, json.loads(path.read_text(encoding='utf-8'))))
            else:
                missing.append(f'{season}-seed_{seed}')
    return found, missing


def _pooled_context(cfg):
    """season_val.py's per-season val/test cell numbers, for context beside `matched`.

    Not a comparison -- different image sets -- but a drift check a reader can perform by
    eye: a pooled `matched` score nowhere near this season's own val and test cells means
    the two runs were not measured on one scale.
    """
    # `or ''` would make Path('.') -- a directory that exists -- so an unset reference
    # reached read_text() and raised IsADirectoryError instead of being skipped. The
    # reference is optional by design (it is context, not part of the comparison), so an
    # absent one must be a no-op rather than a crash after every fold has trained.
    raw = cfg['common'].get('pooled_reference')
    if not raw:
        return {}
    path = Path(raw)
    if not path.is_file():
        LOGGER.warning(f'[loso] pooled_reference {path} not found -- skipping the '
                       f'drift-check context; the paired comparison is unaffected')
        return {}
    data = json.loads(path.read_text(encoding='utf-8'))
    head = cfg['common'].get('primary_head', 'one2many')
    model = next(iter(data.get('by_model', {})), None)
    if not model:
        return {}
    out = {}
    for split, block in data['by_model'][model].get('splits', {}).items():
        for season, cell in (block.get('seasons') or {}).items():
            out.setdefault(season, {})[split] = {
                k: cell.get(k) for k in ('mAP50', 'mAP50-95', 'images', 'instances')}
    return {'source': str(path), 'model': model, 'head': head, 'cells': out}


def aggregate(cfg, reports, pooled, facts):
    """Per-season rows, the LOSO spread, and the paired seen-vs-unseen gap."""
    common = cfg['common']
    head = common.get('primary_head')
    seasons = [s for s in common['seasons'] if any(r[0] == s for r in reports)]
    # `variants` filters what is REPORTED, not just what was scored. An eval.json is
    # written once and read many times, so a run that scored a variant before it was
    # scoped out would otherwise keep putting it in the tables on every --eval, and the
    # config would silently not mean what it says. The converse is the useful half: a
    # variant added back here appears immediately, with no rescoring, because the pass
    # already ran.
    wanted = set(common.get('variants') or VARIANT_YAML)
    variants = [v for v in (*VARIANT_YAML, 'val')
                if (v == 'val' or v in wanted)
                and any(v in rep['variants'] for _, _, rep in reports)]

    def rows_for(season, variant):
        out = []
        for s, seed, rep in reports:
            block = rep['variants'].get(variant) if s == season else None
            if block:
                metrics = block['metrics'].get(head) or next(iter(block['metrics'].values()))
                out.append((seed, block, metrics))
        return out

    by_season = {}
    for season in seasons:
        entry = {'train_images': (facts.get(season, {}).get('parts', {})
                                  .get('train', {}).get('images')),
                 'train_pool_images': facts.get(season, {}).get('train_pool_images'),
                 'variants': {}}
        for variant in variants:
            rows = rows_for(season, variant)
            if not rows:
                continue
            first = rows[0][1]
            entry['variants'][variant] = {
                'note': first.get('note'),
                'images': first.get('images'), 'instances': first.get('instances'),
                'thin_classes': first.get('thin_classes', []),
                'selection_statistic': first.get('selection_statistic', False),
                'seeds': [seed for seed, _, _ in rows],
                **{k: _stats([m.get(k) for _, _, m in rows]) for k in _HEADLINE},
                'per_class': _per_class(rows),
            }
        by_season[season] = entry

    # The spread across folds, at the primary variant. Reported with the seed-level std
    # beside it: with three folds that differ in both training and test data, a range is
    # only interpretable next to the run-to-run noise it has to clear.
    spread = {}
    for variant in variants:
        values = {s: by_season[s]['variants'][variant]['mAP50-95']['mean']
                  for s in seasons if variant in by_season[s]['variants']}
        if len(values) < 2:
            continue
        seed_stds = [by_season[s]['variants'][variant]['mAP50-95']['std']
                     for s in values]
        spread[variant] = {
            'macro_mean': statistics.mean(values.values()),
            'fold_std': statistics.stdev(values.values()),
            'best_season': max(values, key=values.get), 'best': max(values.values()),
            'worst_season': min(values, key=values.get), 'worst': min(values.values()),
            'range': max(values.values()) - min(values.values()),
            'mean_seed_std': statistics.mean(seed_stds),
            'range_exceeds_seed_noise': (
                None if any(by_season[s]['variants'][variant]['mAP50-95']['n'] < 2
                            for s in values)
                else (max(values.values()) - min(values.values())
                      > 2 * statistics.mean(seed_stds))),
        }

    # The paired comparison: LOSO (never saw the season) vs pooled (trained on it), on the
    # SAME images. Sign convention: negative means the LOSO model is worse, which is the
    # expected direction and the quantity being measured.
    paired = {}
    for season in seasons:
        loso = by_season[season]['variants'].get('matched')
        control = pooled.get(season)
        if not loso or not control:
            continue
        ctrl = control['metrics'].get(head) or next(iter(control['metrics'].values()))
        paired[season] = {
            'images': loso['images'], 'instances': loso['instances'],
            'data': control['data'],
            **{k: {'loso_mean': loso[k]['mean'], 'loso_std': loso[k]['std'],
                   'pooled': ctrl.get(k),
                   'gap': loso[k]['mean'] - ctrl.get(k) if ctrl.get(k) is not None else None,
                   # None, not False, at one seed: with n=1 the std is 0.0 by
                   # convention and every gap would "clear" it. An undefined verdict is
                   # the honest value for a comparison that was never made.
                   'gap_exceeds_seed_noise': (
                       None if loso[k]['n'] < 2 or ctrl.get(k) is None
                       else abs(loso[k]['mean'] - ctrl[k]) > 2 * loso[k]['std'])}
               for k in _HEADLINE},
        }

    return {
        'generated': datetime.now().isoformat(timespec='seconds'),
        'design': 'leave-one-season-out; each fold trains on two seasons, tests on the third',
        'model': cfg['recipe']['model'], 'primary_head': head,
        'seasons': seasons, 'variants': variants,
        'seeds': sorted({seed for _, seed, _ in reports}),
        'runs': [f'{s}-seed_{seed}' for s, seed, _ in reports],
        'by_season': by_season, 'spread': spread,
        'paired_vs_pooled': paired,
        'pooled_control': {'weights': common.get('pooled_weights'), 'by_season': pooled},
        'pooled_reference': _pooled_context(cfg),
        'provenance': cfg.get('provenance', {}),
        'caveats': [
            f'{len(seasons)} fold(s) is {len(seasons)} point(s): the spread across folds '
            f'is an estimate from {len(seasons)} value(s) and should never be read without '
            'the seed std beside it.',
            'The folds train on unequal pools ('
            + ', '.join(f'{s}: {by_season[s]["train_pool_images"]}' for s in seasons)
            + ' images), so holding out the largest season is the hardest fold for two '
              'independent reasons -- less training data AND more test data.',
            # Was: "hyperparameters were tuned on a pooled split that contained every
            # held-out season". That is no longer true -- the arm is the baseline recipe,
            # read from train.yaml and never fitted to this dataset -- and a caveat that
            # describes a leak the experiment does not have is worse than no caveat at
            # all, because a reader discounts the result for the wrong reason.
            'The recipe is the published baseline, resolved from train.yaml and never '
            'fitted to this dataset, so no fold inherits hyperparameters chosen with '
            'sight of its own held-out season. The recipe is identical across folds and '
            'identical to the k-fold stage, so the two are directly comparable.',
            'Each fold changes the class prior as well as the domain (t_intersection '
            'runs 355-634 instances across seasons), so the per-class rows are the '
            'honest reading of a fold difference.',
            *_domain_confounds(seasons),
        ],
    }


def _domain_confounds(seasons: list[str]) -> list[str]:
    """Caveats only metadata.json can state: what ELSE moves when a fold moves.

    The other caveats are about how few folds there are. These two are about what a fold
    actually holds out, and neither is visible anywhere in the metrics:

    1. CAPTURE-DAY SHARING. Season is assigned from visual appearance, not from the
       calendar, so a single flight can supply frames labelled with two different seasons
       -- 2026-07-27 supplies both summer and autumn. A fold holding out summer therefore
       still trains on autumn frames from the very flights its test set came from, which is
       a weaker holdout than "unseen season" implies, and it inflates that fold against one
       whose days really are disjoint. This is not fixable by subsetting: for some seasons
       every dated image shares a day with the training pool.

    2. ALTITUDE. The `alt_band` mix differs sharply by season, so holding a season out
       shifts the flight altitude along with the appearance. A fold that collapses cannot
       be attributed to appearance alone.

    Returns [] when metadata.json is absent -- these make the summary more honest but no
    number depends on them, and a missing sidecar must not fail a 3.5 h training run.
    """
    if not METADATA_PATH.exists():
        return []
    rows = json.loads(METADATA_PATH.read_text(encoding='utf-8'))['metadata'].values()
    # The whole season vocabulary, NOT just the folds being reported. A fold's training
    # pool is the other two seasons whether or not those folds were also run, so
    # `--seasons winter` must still measure winter against summer+autumn -- filtering to
    # the reported set here would leave an empty pool and describe a fold nobody trained.
    rows = [r for r in rows if r.get('season') in set(SEASON_ORDER)]
    seasons = [s for s in seasons if any(r['season'] == s for r in rows)]
    if not seasons or len({r['season'] for r in rows}) < 2:
        return []

    def day(row):
        return (row.get('captured_at') or '')[:10]

    # (1) per fold: of the held-out season's DATED frames, how many come from a day the
    # training pool also contains. Undated frames are counted separately rather than
    # assumed disjoint -- an unknown day is not a distinct one.
    shares, clean = [], []
    for season in seasons:
        held = [r for r in rows if r['season'] == season]
        pool_days = {day(r) for r in rows if r['season'] != season} - {''}
        dated = [r for r in held if day(r)]
        shared = [r for r in dated if day(r) in pool_days]
        pct = 100 * len(shared) / len(dated) if dated else 0.0
        shares.append(f'{season}: {len(shared)}/{len(dated)} dated ({pct:.0f}%)'
                      + (f', {len(held) - len(dated)} undated' if len(held) > len(dated) else ''))
        if dated and not shared:
            clean.append(season)

    out = [
        'Capture day is shared across season labels, because season is assigned from '
        'visual appearance rather than the calendar. Share of each held-out season whose '
        'capture day is ALSO in its training pool -- ' + '; '.join(shares) + '. '
        + ((f'Only {", ".join(clean)} is a campaign-disjoint holdout, so the effective '
            f'number of clean folds is {len(clean)}, not {len(seasons)}.'
            if len(clean) < len(seasons) else
            f'Every reported fold ({", ".join(clean)}) is campaign-disjoint.') if clean
           else 'No fold is campaign-disjoint, so every one of them trains on frames from '
                'the flights its own test set came from.')
    ]
    if not any(day(r) for r in rows):
        out = []  # capture time is withheld from the release, so this caveat has no input

    # (2) the alt_band that moves most between a held-out season and its training pool.
    # Reported per fold at the single worst band: the full cross-tab belongs in the
    # composition report, and a caveat that lists nine percentages does not get read.
    bands = {r.get('alt_band') for r in rows} - {None, 'unknown'}
    if bands:
        worst = []
        for season in seasons:
            held = [r for r in rows if r['season'] == season]
            pool = [r for r in rows if r['season'] != season]
            gaps = [(abs(sum(r.get('alt_band') == b for r in held) / len(held)
                         - sum(r.get('alt_band') == b for r in pool) / len(pool)), b)
                    for b in bands]
            gap, band = max(gaps)
            worst.append(
                f'{season}: {band} is '
                f'{100 * sum(r.get("alt_band") == band for r in held) / len(held):.0f}% of the '
                f'held-out season vs '
                f'{100 * sum(r.get("alt_band") == band for r in pool) / len(pool):.0f}% of its '
                f'training pool ({100 * gap:.0f} pt)')
        out.append(
            'Flight altitude moves with the fold, so a gap cannot be attributed to '
            'seasonal appearance alone. Largest per-fold shift -- ' + '; '.join(worst) + '.')
    return out


def _per_class(rows):
    """{class: {metric: stats}} across seeds, when the heads reported per-class numbers."""
    names = sorted({n for _, _, m in rows for n in (m.get('per_class') or {})})
    out = {}
    for name in names:
        values = {k: [(m.get('per_class') or {}).get(name, {}).get(k) for _, _, m in rows]
                  for k in ('mAP50', 'mAP50-95', 'precision', 'recall')}
        out[name] = {k: _stats(v) for k, v in values.items() if any(x is not None for x in v)}
    return out


# --------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------

def write_outputs(cfg, summary):
    """The summary JSON (source of record), a CSV, and a Markdown table."""
    out_dir = Path(cfg['common']['result_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    head = summary['primary_head']

    json_path = out_dir / 'loso_summary.json'
    json_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')

    csv_path = out_dir / 'loso_table.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['held_out_season', 'variant', 'images', 'instances', 'seeds',
                    *[f'{m}_{s}' for m in _HEADLINE for s in ('mean', 'std')],
                    'selection_statistic', 'note'])
        for season in summary['seasons']:
            for variant, block in summary['by_season'][season]['variants'].items():
                w.writerow([season, variant, block['images'], block['instances'],
                            len(block['seeds']),
                            *[f'{block[m][s]:.4f}' for m in _HEADLINE
                              for s in ('mean', 'std')],
                            block['selection_statistic'], block['note']])
        # The control and the gap as their own rows: a reader opening the CSV should not
        # have to subtract two rows to get the number the figure is about. Each occupies
        # the mean column of its metric and leaves the std column empty -- the pooled
        # score is a single deterministic run and a gap has no spread of its own.
        for season, row in summary['paired_vs_pooled'].items():
            for tag, key, note in (
                    ('pooled-on-matched', 'pooled',
                     'all-season checkpoint on the same images'),
                    ('gap', 'gap', 'LOSO mean minus pooled, same images')):
                cells = []
                for metric in _HEADLINE:
                    value = row[metric][key]
                    cells += [f'{value:.4f}' if value is not None else '', '']
                w.writerow([season, tag, row['images'], row['instances'], 1,
                            *cells, False, note])

    md_path = out_dir / 'table_loso_results.md'
    md = [
        '<!-- table_loso_results -- generated by codebase/loso/loso_train.py; '
        'do not edit by hand. -->',
        f'<!-- Source of record: codebase/loso/{Path(cfg["common"]["result_dir"]).name}/'
        'loso_summary.json -->',
        '',
        f'Head: {head}. Mean +/- sample std over seeds {summary["seeds"]}. '
        'Fold validation is the selection statistic: the fold chose its checkpoint on '
        'that set. Delta is LOSO minus pooled on the matched subset, both models scored '
        'on the same images.',
        '',
        '| Held out | Evaluation set | Img. | Inst. | mAP50 | mAP50-95 |',
        '|---|---|---|---|---|---|',
    ]
    for season in summary['seasons']:
        blocks = summary['by_season'][season]['variants']
        first = True
        for variant, label in TABLE_ROWS:
            block = blocks.get(variant)
            if not block:
                continue
            md.append(
                f'| {season.capitalize() if first else ""} | {label} | {block["images"]} | '
                f'{block["instances"]} | '
                f'{block["mAP50"]["mean"]:.3f} +/- {block["mAP50"]["std"]:.3f} | '
                f'{block["mAP50-95"]["mean"]:.3f} +/- {block["mAP50-95"]["std"]:.3f} |')
            first = False
        row = summary['paired_vs_pooled'].get(season)
        if row and row['mAP50']['pooled'] is not None:
            # The control carries no uncertainty: it is one deterministic pass of a
            # checkpoint that already exists, not a mean over seeds.
            md.append(f'| | {TABLE_POOLED_ROW} | {row["images"]} | {row["instances"]} | '
                      f'{row["mAP50"]["pooled"]:.3f} | {row["mAP50-95"]["pooled"]:.3f} |')
            md.append(f'| | **{TABLE_GAP_ROW}** | | | '
                      f'{row["mAP50"]["gap"]:+.3f} | {row["mAP50-95"]["gap"]:+.3f} |')
    md_path.write_text('\n'.join(md) + '\n', encoding='utf-8')

    written = [json_path, csv_path, md_path]
    paper_dir = cfg['common'].get('paper_dir')
    if paper_dir:
        # The table and its JSON are copied where the manuscript's numbers come from.
        # The copy in result_dir stays the source of record, as in season_val.py.
        paper = Path(paper_dir)
        paper.mkdir(parents=True, exist_ok=True)
        for src in (md_path, json_path):
            dest = paper / src.name.replace('loso_summary', 'table_loso_results')
            dest.write_text(src.read_text(encoding='utf-8'), encoding='utf-8')
            written.append(dest)
    for path in written:
        LOGGER.info(f'[loso] wrote {path}')
    return written


def write_figures(cfg, summary):
    """Two figures: LOSO vs pooled per season, and plain vs strict vs val per season."""
    setup = _figure_setup()
    if not setup:
        return []
    plt, dpi = setup
    out_dir = Path(cfg['common']['result_dir'])
    # Copied into paper_dir for the reason the table is: the manuscript's \includegraphics
    # has to resolve inside the paper tree, and a figure that exists only under codebase/
    # makes the paper build depend on a path outside it. result_dir stays the record.
    paper = Path(cfg['common']['paper_dir']) if cfg['common'].get('paper_dir') else None
    written = []
    for fn in (figure_paired, figure_variants):
        try:
            path = fn(summary, out_dir, plt, dpi)
            if not path:
                continue
            written.append(path)
            if paper:
                paper.mkdir(parents=True, exist_ok=True)
                for suffix in ('.pdf', '.png'):
                    src = path.with_suffix(suffix)
                    if src.exists():
                        (paper / src.name).write_bytes(src.read_bytes())
                        written.append(paper / src.name)
        except Exception as exc:                       # a figure must not lose the tables
            LOGGER.warning(f'[loso] {fn.__name__} skipped: {exc}')
    for path in written:
        LOGGER.info(f'[loso] wrote {path}')
    return written


def figure_paired(summary, out_dir, plt, dpi):
    """The headline: seen-season versus unseen-season, on identical images.

    Paired bars rather than two panels, because the claim is a difference within a season,
    not a level across seasons -- and the error bar is the seed std, which is what the gap
    has to clear to be a gap.
    """
    paired = summary.get('paired_vs_pooled') or {}
    # A season whose control never ran has no pair to draw, and its None would reach
    # max() as a TypeError rather than as a missing bar.
    seasons = [s for s in summary['seasons']
               if s in paired and paired[s]['mAP50']['pooled'] is not None
               and paired[s]['mAP50-95']['pooled'] is not None]
    if not seasons:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    payload = {'note': 'both models scored on the same images (the matched slice)',
               'seasons': {}}
    for ax, metric, title in zip(axes, ('mAP50', 'mAP50-95'),
                                 ('mAP$_{50}$', 'mAP$_{50-95}$')):
        loso = [paired[s][metric]['loso_mean'] for s in seasons]
        errs = [paired[s][metric]['loso_std'] for s in seasons]
        ctrl = [paired[s][metric]['pooled'] for s in seasons]
        x = range(len(seasons))
        b1 = ax.bar([i - 0.19 for i in x], ctrl, width=0.36, color='#898781',
                    label='pooled (trained on this season)', zorder=3)
        b2 = ax.bar([i + 0.19 for i in x], loso, width=0.36,
                    color=[SEASON_COLORS.get(s, '#2a78d6') for s in seasons],
                    yerr=errs, capsize=2.5, ecolor='#52514e',
                    label='LOSO (never saw this season)', zorder=3)
        _bar_labels(ax, b1, ctrl, size=7)
        # The LOSO bars carry an error bar, so their labels are placed above the cap
        # rather than above the bar -- _bar_labels knows nothing about yerr and put the
        # number through the whisker.
        for bar, value, err in zip(b2, loso, errs):
            ax.text(bar.get_x() + bar.get_width() / 2, value + err + 0.014,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=7,
                    color='#52514e')
        ax.set_xticks(list(x))
        ax.set_xticklabels([f'{s}\n$n$={paired[s]["images"]}' for s in seasons],
                           fontsize=8.5)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, max([v + e for v, e in zip(loso, errs)] + ctrl) * 1.25)
        ax.tick_params(labelsize=8.5, length=0)
        ax.set_axisbelow(True)
        payload['seasons'][metric] = {
            s: {'loso': paired[s][metric]['loso_mean'],
                'loso_std': paired[s][metric]['loso_std'],
                'pooled': paired[s][metric]['pooled'],
                'gap': paired[s][metric]['gap']} for s in seasons}
    axes[0].set_ylabel('AP', fontsize=9.5)
    # Figure-level and below the axes, not inside them: the LOSO bar is the short one by
    # hypothesis, so an in-axes legend would sit exactly where the interesting bar is.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.07))
    # No suptitle. These are manuscript figures and the LaTeX caption states this
    # sentence already; a title inside the canvas prints it twice and spends image area
    # doing it. Same convention as dataset_analysis.py's montage.
    path = _save_fig(fig, 'fig_loso_paired', payload, out_dir, dpi)
    plt.close(fig)
    return path


def figure_variants(summary, out_dir, plt, dpi):
    """Every measured set per season, so the headline is read next to its qualifiers."""
    seasons = summary['seasons']
    variants = [v for v in summary['variants'] if v != 'val'] + \
               (['val'] if 'val' in summary['variants'] else [])
    if not seasons or not variants:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    width = 0.8 / max(1, len(variants))
    payload = {'metric': 'mAP50-95', 'seasons': {}}
    shades = ['#2a78d6', '#6fa8e8', '#b9d4f4', '#c3c2b7']
    all_errs = []
    for i, variant in enumerate(variants):
        values, errs = [], []
        for season in seasons:
            block = summary['by_season'][season]['variants'].get(variant)
            values.append(block['mAP50-95']['mean'] if block else 0.0)
            errs.append(block['mAP50-95']['std'] if block else 0.0)
        all_errs += errs
        offset = (i - (len(variants) - 1) / 2) * width
        bars = ax.bar([j + offset for j in range(len(seasons))], values, width=width * 0.92,
                      color=shades[i % len(shades)], yerr=errs, capsize=2,
                      ecolor='#52514e', zorder=3,
                      label=variant + (' †' if variant == 'val' else ''))
        # Above the error cap, not above the bar: _bar_labels knows nothing about yerr
        # and would print the number through the whisker.
        for bar, value, err in zip(bars, values, errs):
            ax.text(bar.get_x() + bar.get_width() / 2, value + err + 0.008,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=6.5,
                    color='#52514e')
        payload['seasons'][variant] = dict(zip(seasons, values))
    ax.set_xticks(range(len(seasons)))
    ax.set_xticklabels([s.capitalize() for s in seasons], fontsize=9)
    # Headroom for the legend, which sits inside the axes here: without it the tallest
    # bar's value label lands under the legend row.
    tallest = max((v for row in payload['seasons'].values() for v in row.values()),
                  default=1.0) + max(all_errs, default=0.0)
    ax.set_ylim(0, tallest * 1.28)
    ax.set_ylabel('mAP$_{50-95}$', fontsize=9.5)
    ax.tick_params(labelsize=8.5, length=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.5, frameon=False, ncol=len(variants))
    # No title, for the reason given in figure_paired: the caption carries it.
    path = _save_fig(fig, 'fig_loso_variants', payload, out_dir, dpi)
    plt.close(fig)
    return path


def print_summary(summary):
    """The console table. Every number carries its n, as in season_val.py."""
    head = summary['primary_head']
    print(f'\n=== leave-one-season-out | {Path(summary["model"]).name} | head {head} | '
          f'seeds {summary["seeds"]} ===')
    print(f'{"held out":9} {"set":9} {"n img":>6} {"n inst":>7} '
          f'{"mAP50":>16} {"mAP50-95":>16}')
    for season in summary['seasons']:
        entry = summary['by_season'][season]
        for variant, block in entry['variants'].items():
            flag = ' †' if block['selection_statistic'] else ''
            print(f'{season:9} {variant + flag:9} {block["images"]:>6} '
                  f'{block["instances"]:>7} '
                  f'{block["mAP50"]["mean"]:>9.4f} ±{block["mAP50"]["std"]:.4f} '
                  f'{block["mAP50-95"]["mean"]:>9.4f} ±{block["mAP50-95"]["std"]:.4f}')
        row = summary['paired_vs_pooled'].get(season)
        if row and row['mAP50']['pooled'] is not None:
            print(f'{"":9} {"pooled":9} {row["images"]:>6} {row["instances"]:>7} '
                  f'{row["mAP50"]["pooled"]:>9.4f}          '
                  f'{row["mAP50-95"]["pooled"]:>9.4f}          '
                  f'  <- trained on this season')
            g50, g = row['mAP50']['gap'], row['mAP50-95']['gap']
            clears = row['mAP50-95']['gap_exceeds_seed_noise']
            verdict = ('exceeds seed noise' if clears else
                       'INSIDE seed noise -- not a demonstrated gap' if clears is False
                       else 'one seed: no noise estimate, verdict withheld')
            print(f'{"":9} {"gap":9} {"":>6} {"":>7} {g50:>9.4f}          '
                  f'{g:>9.4f}            ({verdict})')
    print('† selection statistic: the fold chose its checkpoint on this set.')

    for variant, block in (summary.get('spread') or {}).items():
        print(f'\nspread over folds [{variant}, mAP50-95]: '
              f'macro {block["macro_mean"]:.4f}, fold std {block["fold_std"]:.4f}, '
              f'{block["worst_season"]} {block["worst"]:.4f} .. '
              f'{block["best_season"]} {block["best"]:.4f} '
              f'(range {block["range"]:.4f}; mean seed std {block["mean_seed_std"]:.4f}, '
              + ('range clears it' if block['range_exceeds_seed_noise'] else
                 'INSIDE it' if block['range_exceeds_seed_noise'] is False
                 else 'one seed: verdict withheld') + ')')

    print('\ncaveats:')
    for line in summary.get('caveats', []):
        print(f'  - {line}')


def log_to_wandb(cfg, summary):
    """One summary run carrying the aggregate, so the sweep has a single landing page."""
    wb = cfg.get('wandb', {})
    if not wb.get('summary_run', True):
        return
    head = summary['primary_head']
    flat = {}
    for season in summary['seasons']:
        for variant, block in summary['by_season'][season]['variants'].items():
            for metric in _HEADLINE:
                flat[f'{season}/{variant}/{metric}'] = block[metric]['mean']
                flat[f'{season}/{variant}/{metric}_std'] = block[metric]['std']
        row = summary['paired_vs_pooled'].get(season)
        if row:
            for metric in _HEADLINE:
                flat[f'{season}/gap/{metric}'] = row[metric]['gap']
    for variant, block in (summary.get('spread') or {}).items():
        flat.update({f'spread/{variant}/{k}': v for k, v in block.items()
                     if isinstance(v, (int, float))})
    with wandb.init(project=wb.get('project', 'RoadSight-loso'),
                    name=f'loso-summary-{datetime.now():%Y%m%d-%H%M%S}',
                    job_type=wb.get('job_type', 'loso'), tags=['loso', 'summary'],
                    config={'seasons': summary['seasons'], 'seeds': summary['seeds'],
                            'head': head, 'model': summary['model']}) as run:
        run.summary.update(flat)


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', default=None, help='path to loso.yaml')
    ap.add_argument('--seasons', default=None,
                    help='comma-separated seasons to hold out (default: common.seasons)')
    ap.add_argument('--seeds', default=None,
                    help='comma-separated seeds, overriding common.seeds')
    ap.add_argument('--eval', action='store_true',
                    help='re-aggregate existing checkpoints without retraining')
    ap.add_argument('--no-pooled', action='store_true',
                    help='skip the pooled control (no paired comparison)')
    ap.add_argument('--device', default=None,
                    help='CUDA device index, overriding common.device -- for when the '
                         'configured GPU is busy, or to run folds on both. Changes wall '
                         'clock, not the metrics.')
    ap.add_argument('--no-provenance-check', action='store_true',
                    help='allow `hyp` to differ from the tuner output (records the fact)')
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg['common']['device'] = (int(args.device) if str(args.device).isdigit()
                                   else args.device)
    # Was a drift check against the tuner's best_hyperparameters.yaml. There is no tuned
    # block left to drift, so this resolves the baseline recipe instead and records what
    # every fold actually trained with.
    prov = kf.resolve_recipe(cfg, enforce=not args.no_provenance_check)
    cfg.setdefault('provenance', {})['check'] = prov

    seasons = ([s.strip() for s in args.seasons.split(',') if s.strip()] if args.seasons
               else list(cfg['common']['seasons']))
    folds = discover_folds(cfg, seasons)
    seeds = ([int(x) for x in args.seeds.split(',') if x.strip()] if args.seeds
             else [int(s) for s in (cfg['common'].get('seeds') or [0])])
    facts = fold_facts(cfg)

    if not args.eval:
        LOGGER.info(f'=== {len(folds) * len(seeds)} run(s) | {len(folds)} fold(s) x '
                    f'{len(seeds)} seed(s) | arm={cfg["recipe"]["stem"]} '
                f'| model={cfg["recipe"]["model"]} '
                    f'| project={cfg["common"]["project"]} ===')
        failed = []
        for season, yamls in folds:
            for seed in seeds:
                try:
                    train_fold(season, yamls, seed, cfg, facts)
                except Exception as e:
                    # An overnight sweep must not lose the remaining folds to one bad run.
                    LOGGER.error(f'{season}-seed_{seed} failed, continuing: {e}')
                    failed.append(f'{season}-seed_{seed}')
                finally:
                    _release()
        if failed:
            LOGGER.error(f'did not complete: {", ".join(failed)}')

    reports, missing = _load_reports(cfg, folds, seeds)
    if not reports:
        raise SystemExit('no fold produced an eval.json -- nothing to aggregate')
    if missing:
        LOGGER.warning(f'[loso] aggregating over {len(reports)} run(s); '
                       f'no eval.json for: {", ".join(missing)}')

    pooled = {} if args.no_pooled else score_pooled(cfg, folds, facts)
    summary = aggregate(cfg, reports, pooled, facts)
    summary['missing_runs'] = missing
    write_outputs(cfg, summary)
    write_figures(cfg, summary)
    print_summary(summary)
    log_to_wandb(cfg, summary)


if __name__ == '__main__':
    main()
