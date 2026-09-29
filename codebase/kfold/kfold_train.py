"""Train the BASELINE recipe on every K-fold. Config in kfold.yaml, stats in kfold_analysis.py.

    python kfold_train.py                  # every fold, train + evaluate
    python kfold_train.py --folds 0,3      # a subset (resume a killed sweep)
    python kfold_train.py --eval           # re-analyse existing checkpoints, no training
    python kfold_train.py --dry-run        # resolve and print the recipe, train nothing

WHAT THIS ANSWERS
-----------------
The baseline benchmark reports every model on ONE 70:15:15 partition, and the
split-to-split standard deviation measured across that 17-run sweep was 0.032 mAP50-95 --
so the headline number has no error bar and most of the gaps in that table are not
resolvable. This script trains the same recipe on all K folds; kfold_analysis.py turns the
K scores into a mean with a confidence interval.

ONE ARM. There is no tuned arm and no comparison: hyperparameter search is out of scope
for this study. See ../readme.md.

The folds are kfold_split.py's: site-grouped, stratified, and materialised as symlinks,
with the 229 test images held out of every one of them. That last property is what makes
the headline number possible -- all K checkpoints are scored on the SAME unseen test
split, so the K values are samples of one quantity and their spread is a standard
deviation rather than a mixture of noise and split difficulty.

WHAT IS REPORTED, AND WHY IT IS TEST
------------------------------------
Per-epoch validation runs on the fold's val images, and that is what selects best.pt --
it cannot be redirected, because the trainer builds its loader from `val` whenever a
`val:` key exists (trainer.py:275). Fold-val mAP is therefore a selection statistic: it is
the maximum over ~100 epochs of a noisy estimate, biased upward by however many epochs it
got to pick from. It is still measured and stored, flagged `selection_statistic: true`,
because the per-fold val-test gap is a useful overfitting readout -- and kfold_analysis.py
reports it as a paired contrast. The CV result quoted in the paper is the test row.

Both YOLO26 heads are scored on every split. one2many (NMS, end2end=False) is what we
deploy and what `common.primary_head` quotes; one2one is the NMS-free head it ships.

THE RECIPE IS READ, NOT COPIED
------------------------------
This experiment only means anything if the folds train on the SAME recipe that produced
the baseline table, so `resolve_recipe` reads train.yaml and resolves it the way train.py
does -- `common` minus the keys train.py consumes, then the family overrides on top
(train/train.py:335-337). There is no second copy of the recipe to drift from, and the
resolved arguments are written into every run's summary so what a fold actually trained
with is recoverable from the output alone.

Most of the remaining machinery is train.py's -- `_metrics`, the OOM predicate, the verify
and summary callbacks. Importing rather than re-deriving keeps one definition of "what a
metric is", so a baseline row and a fold row cannot silently stop being comparable.
"""

import os

# Must precede the torch import, and therefore the train.py import (which pulls in torch):
# read once when the CUDA allocator initialises.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import argparse
import json
import sys
from pathlib import Path

# Two anchors, the split season/ and tune/ use. HERE owns what belongs to this folder --
# the config and the analysis. CODEBASE owns the shared trees: data/ is the dataset every
# stage reads, run/ is where training output lives with the other sweeps. Anchoring on the
# file rather than the cwd means the script runs the same from the repo root, from
# codebase/, or from codebase/kfold/.
HERE = Path(__file__).resolve().parent      # codebase/kfold
CODEBASE = HERE.parent                      # codebase -- where data/, run/ and train.py live

# This script lives one level down from the modules it reuses (train/train.py). Prepending
# rather than appending so a stray same-named module elsewhere on the path cannot shadow
# the project's own -- the rule season/season_val.py already follows.
# CODEBASE/'train' rather than CODEBASE: `import train` with only CODEBASE on the path
# finds the train/ DIRECTORY as an empty namespace package, which imports without error
# and fails later on attribute access.
for _p in (HERE, CODEBASE, CODEBASE / 'train'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import wandb
import yaml
from ultralytics import YOLO
from ultralytics.utils import LOGGER

import kfold_analysis as analysis
import train as baseline
from train import (WRAPPERS, _is_oom, _metrics, _record_progloss, _release, _summary,
                   _verify)

CONFIG_PATH = HERE / 'kfold.yaml'

# Keys kfold_train.py consumes itself. Everything resolved from the recipe, plus the
# `overrides` block, is forwarded to model.train() verbatim.
_CONSUMED = {'batch', 'seed', 'data', 'project', 'name', 'device', 'model',
             'min_batch', 'eval_splits', 'primary_head', 'folds_dir', 'test_data'}

# Recipe keys that change WHAT IS BEING MEASURED. `overrides` may not touch these: a
# k-fold run that quietly trained at a different lr or a different augmentation strength
# is not a cross-validation of the baseline, it is a cross-validation of something else
# wearing the baseline's name. Runtime keys (plots, workers, verbose, save_json) are
# free -- they change wall clock and artifacts, not metrics.
#
# `cache` looks like one of those and is not. augment.py:468 sets
# buffer_enabled = (dataset.cache != "ram"), so Mosaic.get_indexes draws its three
# companion images uniformly from the whole dataset under 'ram' and from a
# batch*8-image recency buffer under 'disk'/false. That changes which images get
# composited together, so it belongs below with the other augmentation keys.
_RECIPE_CRITICAL = {
    'epochs', 'patience', 'optimizer', 'lr0', 'lrf', 'momentum', 'weight_decay',
    'warmup_epochs', 'warmup_momentum', 'warmup_bias_lr', 'box', 'cls', 'dfl',
    'imgsz', 'nbs', 'rect', 'multi_scale', 'cos_lr', 'freeze', 'pretrained',
    'fraction', 'single_cls', 'amp', 'mosaic', 'close_mosaic', 'mixup', 'cutmix',
    'copy_paste', 'hsv_h', 'hsv_s', 'hsv_v', 'degrees', 'translate', 'scale',
    'shear', 'perspective', 'flipud', 'fliplr', 'bgr', 'erasing', 'auto_augment',
    'iou', 'max_det', 'half', 'deterministic', 'progloss_final_o2m', 'cache',
}


# --------------------------------------------------------------------------------------
# Config and recipe
# --------------------------------------------------------------------------------------

def load_config(path=None, path_keys=('folds_dir', 'test_data', 'project')):
    """A stage config with directories resolved against CODEBASE rather than the cwd.

    Shares analysis.load_config so the two scripts cannot resolve the same config to two
    different sets of paths -- which is exactly the failure that makes `--eval` write its
    tables somewhere other than where the training run put its runs. `path_keys` is passed
    through for loso_train.py, whose config names `loso_dir` where this one names
    `folds_dir`.
    """
    cfg = analysis.load_config(path, path_keys)
    rec = cfg.setdefault('recipe', {})
    src = rec.get('source') or 'train/train.yaml'
    rec['source'] = str(src if Path(src).is_absolute() else CODEBASE / src)
    return cfg


def resolve_recipe(cfg, enforce=True):
    """Resolve the baseline training arguments out of train.yaml, exactly as train.py does.

    Precedence is train.py's: `common` minus the keys train.py consumes, then the family
    overrides (train/train.py:335-337). `_TRAIN_ONLY` keys are popped the same way, since
    model.train() raises on them.

    Then kfold.yaml's `overrides` go on top -- but only after being checked against
    _RECIPE_CRITICAL. A runtime key is fine; a key that changes what is measured aborts,
    because a fold trained at a different augmentation strength than the baseline produces
    a number that means nothing and looks exactly like a number that means something.
    """
    rec = cfg['recipe']
    src = Path(rec['source'])
    if not src.exists():
        raise SystemExit(f'recipe source not found: {src}')
    doc = yaml.safe_load(src.read_text(encoding='utf-8')) or {}
    family = rec.get('family')
    fam = (doc.get('families') or {}).get(family)
    if fam is None:
        raise SystemExit(f'{src.name}: no family {family!r}; '
                         f'have {sorted(doc.get("families") or {})}')

    # train.py's own precedence and its own consumed/train-only sets, imported rather than
    # restated so a change there cannot silently stop applying here.
    kwargs = {k: v for k, v in (doc.get('common') or {}).items()
              if k not in baseline._CONSUMED}
    kwargs.update(fam.get('overrides') or {})
    extras = {k: kwargs.pop(k) for k in list(kwargs) if k in baseline._TRAIN_ONLY}

    stem = fam['stem'].format(v=rec.get('variant'))
    batch = int((doc.get('common') or {}).get('batch', 16))
    if family not in WRAPPERS:
        raise SystemExit(f'no model wrapper for family {family!r}; '
                         f'have {sorted(WRAPPERS)}')

    # Resolve the checkpoint against the places this project actually keeps them before
    # falling back to the bare name. A bare name makes Ultralytics download into the cwd,
    # which both litters and -- the real problem -- means the fold trained on a freshly
    # fetched file rather than the one the baseline sweep used, with nothing in the output
    # saying so. Repo root first because that is where most of the sweep's .pt files sit;
    # weights/ second because yolo26n.pt is there.
    ckpt = f'{stem}.pt'
    for cand in (CODEBASE.parent / ckpt, CODEBASE.parent / 'weights' / ckpt,
                 CODEBASE / 'weights' / ckpt):
        if cand.exists():
            ckpt = str(cand)
            break
    else:
        LOGGER.warning(f'[kfold] {stem}.pt not found locally -- Ultralytics will download '
                       f'it into the cwd. That is the same official checkpoint, but it is '
                       f'not the file the baseline sweep used.')

    overrides = cfg.get('overrides') or {}
    bad = sorted(set(overrides) & _RECIPE_CRITICAL)
    if bad:
        detail = ', '.join(f'{k}={overrides[k]!r} (recipe: {kwargs.get(k)!r})'
                           for k in bad)
        msg = (f'kfold.yaml `overrides` changes recipe-critical key(s): {detail}\n'
               f'These decide what is being measured. This run would not be a '
               f'cross-validation of the baseline.')
        if enforce:
            raise SystemExit(f'{msg}\nPass --allow-recipe-drift to do it deliberately; '
                             f'the summary records that the run was not the baseline.')
        LOGGER.warning(f'[kfold] {msg}')
    kwargs.update(overrides)

    rec.update({'model': ckpt, 'stem': stem, 'batch': batch, 'wrapper': family,
                'resolved': dict(sorted(kwargs.items())), 'extras': extras,
                'overrides_applied': dict(overrides),
                'recipe_drift': bad, 'checked': enforce})
    LOGGER.info(f'[kfold] recipe from {src.name} [{family}/{rec.get("variant")}]: '
                f'{ckpt}, batch {batch}, optimizer '
                f'{kwargs.get("optimizer", "auto")}, epochs {kwargs.get("epochs")}, '
                f'patience {kwargs.get("patience")}, {len(kwargs)} args'
                + (f' -- DRIFT: {bad}' if bad else ''))
    return rec


def discover_folds(folds_dir):
    """[(index, data.yaml)] for every fold_i kfold_split.py materialised.

    Read from disk rather than from a `k:` key in kfold.yaml, so the two cannot disagree:
    the fold tree is the thing being trained on, and a config that claims K=5 against four
    materialised folds would train four and report five.
    """
    folds = []
    for d in sorted(Path(folds_dir).glob('fold_*'),
                    key=lambda p: int(p.name.split('_')[1])):
        yml = d / 'data.yaml'
        if yml.exists():
            folds.append((int(d.name.split('_')[1]), yml))
    if not folds:
        raise SystemExit(f'no folds under {folds_dir} -- run `python kfold_split.py` first')
    return folds


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------

def eval_fold(weights, run_dir, fold_data, test_data, device, splits, primary,
              model_cls=YOLO):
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

    probe = model_cls(str(weights))
    end2end = bool(getattr(probe.model.model[-1], 'end2end', False))
    del probe
    heads = (('one2one', True), ('one2many', False)) if end2end else (('default', None),)

    report = {'weights': str(weights), 'end2end': end2end, 'splits': {}}
    for split in splits:
        data = str(test_data) if split == 'test' else str(fold_data)
        scored = {}
        for tag, flag in heads:
            m = model_cls(str(weights))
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

    report['primary_head'] = (
        primary if end2end and primary in report['splits'][splits[0]]['metrics']
        else 'default')
    (run_dir / 'eval.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

def _run(fold, fold_data, seed, batch, cfg):
    """One W&B run: train one fold at one seed, then score the checkpoint."""
    common, rec, wb = cfg['common'], cfg['recipe'], cfg.get('wandb', {})
    name = f'fold_{fold}-seed_{seed}'
    out_root = Path(common['project'])
    run_dir = out_root / name
    kwargs = {k: v for k, v in rec['resolved'].items() if k not in _CONSUMED}

    with wandb.init(project=wb.get('project', 'RoadSight-kfold-baseline'), name=name,
                    group=wb.get('group') or f'kfold-{rec["stem"]}',
                    job_type=wb.get('job_type', 'kfold'),
                    tags=['kfold', rec['stem'], f'fold_{fold}', f'seed_{seed}'],
                    config={'fold': fold, 'seed': seed, 'batch': batch,
                            'fold_data': str(fold_data), 'arm': rec['stem'],
                            'recipe_source': rec['source']}):
        baseline._PROGLOSS.clear()   # module-level in train.py; _run() may be re-entered
        # The family's wrapper, never a bare YOLO(). `YOLO('rtdetr-l.pt')` happens to
        # resolve on this Ultralytics version but trains a DETR with DetectionTrainer's
        # loss and raises nothing -- train.py carries the same warning at its WRAPPERS
        # definition, which is why that dict is imported rather than reproduced.
        model = WRAPPERS[rec['wrapper']](rec['model'])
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
                           common.get('primary_head'), WRAPPERS[rec['wrapper']])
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
    reaches us instead. A fold that silently trained at batch 8 while its four siblings
    trained at 16 would put a fake outlier in the standard deviation, so the batch actually
    used is recorded in each run's verify.json and kfold_analysis.py warns if the K runs
    did not all use the same one.
    """
    common, rec = cfg['common'], cfg['recipe']
    batch, min_batch = int(rec['batch']), int(common.get('min_batch', 4))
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


def log_aggregate_to_wandb(cfg, summary):
    """One extra W&B run holding the aggregate, so the mean and interval are not only on disk."""
    wb = cfg.get('wandb', {})
    if not wb.get('summary_run', True):
        return
    head = summary['primary_head']
    with wandb.init(project=wb.get('project', 'RoadSight-kfold-baseline'),
                    name=f'kfold-summary-{summary["k"]}fold',
                    group=wb.get('group') or f'kfold-{cfg["recipe"]["stem"]}',
                    job_type='kfold-summary', tags=['kfold', 'baseline', 'summary'],
                    config={'k': summary['k'], 'seeds': summary['seeds'],
                            'model': summary['model'], 'head': head,
                            'arm': 'baseline'}) as run:
        run.summary.update({
            f'{split}/{h}/{metric}/{stat}': (entry[metric] or {}).get(stat)
            for split, blk in summary['aggregate'].items()
            for h, entry in blk['heads'].items()
            for metric in analysis.HEADLINE
            for stat in ('mean', 'sd')})
        art = wandb.Artifact('kfold_results', type='dataset')
        for name in ('kfold_results.json', 'kfold_table.csv'):
            path = Path(cfg['analysis']['result_dir']) / name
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
                    help='re-analyse existing fold checkpoints without retraining')
    ap.add_argument('--dry-run', action='store_true',
                    help='resolve and print the recipe, then exit')
    ap.add_argument('--allow-recipe-drift', action='store_true',
                    help='permit `overrides` to change recipe-critical keys (records it)')
    ap.add_argument('--family', default=None,
                    help="recipe family, overriding recipe.family (e.g. 'rtdetr')")
    ap.add_argument('--variant', default=None,
                    help="recipe variant, overriding recipe.variant (e.g. 'l')")
    ap.add_argument('--project', default=None,
                    help='output tree, overriding common.project. A second ARM must get '
                         'its own tree -- two arms in one tree would be aggregated '
                         'together as if they were one configuration.')
    ap.add_argument('--device', default=None,
                    help='CUDA device index, overriding common.device -- for when the '
                         'configured GPU is busy. Changes wall clock, not the metrics.')
    args = ap.parse_args()

    cfg = load_config(args.config)
    for key, val in (('family', args.family), ('variant', args.variant)):
        if val is not None:
            cfg.setdefault('recipe', {})[key] = val
    if args.project is not None:
        cfg['common']['project'] = str(
            Path(args.project) if Path(args.project).is_absolute()
            else CODEBASE / args.project)
    if args.device is not None:
        cfg['common']['device'] = int(args.device) if args.device.isdigit() else args.device
    rec = resolve_recipe(cfg, enforce=not args.allow_recipe_drift)
    folds = discover_folds(cfg['common']['folds_dir'])

    if args.dry_run:
        print(json.dumps({'model': rec['model'], 'batch': rec['batch'],
                          'source': rec['source'], 'resolved': rec['resolved'],
                          'overrides_applied': rec['overrides_applied'],
                          'folds': [f for f, _ in folds]}, indent=2))
        return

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
                    f'seed(s) | arm={rec["stem"]} | model={rec["model"]} '
                    f'| project={cfg["common"]["project"]} ===')
        failed = []
        for fold, fold_data, seed in planned:
            try:
                train_fold(fold, fold_data, seed, cfg)
            except Exception as e:
                # An overnight sweep must not lose the remaining folds to one bad run --
                # and K-1 folds still give a usable, if wider, interval.
                LOGGER.error(f'fold_{fold}-seed_{seed} failed, continuing: {e}')
                failed.append(f'fold_{fold}-seed_{seed}')
            finally:
                _release()
        if failed:
            LOGGER.error(f'did not complete: {", ".join(failed)}')

    runs, partial = analysis.load_runs(cfg['common']['project'])
    if not runs:
        raise SystemExit('no fold produced an eval.json -- nothing to analyse')

    # A SECOND ARM MUST NOT WRITE OVER THE FIRST ARM'S TABLES. `result_dir` is one path in
    # the config, so without this a `--family rtdetr` run would overwrite the yolo26n
    # results with its own and the only sign would be the model name inside the file.
    # A non-default arm gets result/<stem>/ and is kept out of paper-cvc/, which the primary
    # arm owns.
    default = load_config(args.config)['recipe']
    is_primary = (rec.get('family') == default.get('family')
                  and str(rec.get('variant')) == str(default.get('variant')))
    if not is_primary:
        cfg['analysis']['result_dir'] = str(
            Path(cfg['analysis']['result_dir']) / rec['stem'])
        LOGGER.info(f"[kfold] non-default arm -- results go to "
                    f"{cfg['analysis']['result_dir']}, not the primary arm's tables")

    summary = analysis.analyse(cfg, runs, partial)
    summary['arm'] = rec['stem']
    paths = analysis.write_outputs(cfg, summary, runs, paper_copy=is_primary)
    analysis.print_report(summary, partial)
    print('\nwritten: ' + '\n         '.join(str(p) for p in paths))
    log_aggregate_to_wandb(cfg, summary)


if __name__ == '__main__':
    main()
