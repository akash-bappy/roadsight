"""Score one named configuration on the SAME 5-fold J the TPE search used.

    .venv/bin/python codebase/tune/arm_eval.py --arm recipe-default
    .venv/bin/python codebase/tune/arm_eval.py --arm vendor-default
    .venv/bin/python codebase/tune/arm_eval.py --params path/to/best_hyperparameters.yaml --arm ga-best

Stage 2b produced a best trial (J = 0.42349) and no control. `best - mean` within
a search is the winner's-curse spread, not a gain, so nothing about improvement
can be claimed until an UNTUNED arm is measured on the same surface. This does
that, deliberately reusing `tune_optuna.fold_datasets` / `train_one` /
`score_curve` so the number is the same quantity a trial's `value` is -- same
folds, same last-10-epoch mean of mAP50-95, same search seed. A reimplementation
would not be comparable and there would be no way to tell.

Two "defaults" exist and they are not the same thing, so both are offered rather
than one being silently assumed:

  recipe-default   tune.yaml's `train` recipe (MuSGD, batch 32, close_mosaic 10)
                   with NONE of the searched values -- lr0 0.01 and mosaic 0.5
                   from the recipe, the other five at Ultralytics defaults.
  vendor-default   as above but pure Ultralytics defaults for all seven (mosaic 1.0).
  baseline-recipe  train/train.yaml's `common` block, i.e. what actually produced
                   the yolo26n baseline: batch 16, close_mosaic 0, mosaic 0.5,
                   optimizer AUTO (which resolves to AdamW here, not MuSGD --
                   1600 iterations is under trainer.py's 10000 threshold).

Those three plus the TPE winner give the decomposition LOCAL_HANDOFF specifies,
which is the only way to attribute a difference:

    delta_recipe = recipe-default  - baseline-recipe
    delta_search = TPE trial 89    - recipe-default
    delta_total  = TPE trial 89    - baseline-recipe

Comparing the tuned arm straight to the baseline gives delta_total and CANNOT
say whether the search or the recipe produced it -- the two arms differ in
optimizer, batch and close_mosaic as well as in the seven searched values.

Results append to result/arms/arms.jsonl, one record per arm.
"""
import argparse
import json
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tune_optuna as T  # noqa: E402

SEVEN = ['lr0', 'bgr', 'momentum', 'flipud', 'translate', 'degrees', 'mosaic']


def baseline_common():
    """train/train.yaml's `common` block -- the recipe the baseline was trained with."""
    p = T.CODEBASE / 'train' / 'train.yaml'
    return (yaml.safe_load(p.read_text(encoding='utf-8')) or {}).get('common', {}) or {}


def build_hyp(arm, train_cfg, params_file=None):
    """The searched-factor values for this arm. Everything else comes from train_cfg."""
    from ultralytics.cfg import get_cfg
    vendor = get_cfg()

    if arm == 'baseline-recipe':
        common = baseline_common()
        return {k: float(common[k]) if k in common else float(getattr(vendor, k))
                for k in SEVEN}

    if params_file:
        doc = yaml.safe_load(Path(params_file).read_text(encoding='utf-8'))
        doc = doc.get('params', doc) if isinstance(doc, dict) else doc
        missing = [k for k in SEVEN if k not in doc]
        if missing:
            raise SystemExit(f'{params_file} is missing searched factors: {missing}')
        return {k: float(doc[k]) for k in SEVEN}
    if arm == 'vendor-default':
        return {k: float(getattr(vendor, k)) for k in SEVEN}
    if arm == 'recipe-default':
        # train_cfg wins where it names a value; Ultralytics' default fills the rest.
        return {k: float(train_cfg[k]) if k in train_cfg else float(getattr(vendor, k))
                for k in SEVEN}
    raise SystemExit(f'unknown arm {arm!r}; use recipe-default, vendor-default, '
                     f'or --params with a label')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, help='label; recipe-default | vendor-default | any name with --params')
    ap.add_argument('--params', default=None, help='yaml of the seven searched values')
    ap.add_argument('--config', default=None)
    ap.add_argument('--keep-weights', action='store_true')
    ap.add_argument('--seed', type=int, default=None,
                    help='override train.seed. Use this to score a control arm at the '
                         'SAME seed a tuned arm was replicated at, so the two can be '
                         'differenced within fold without either being the seed the '
                         'configuration was selected on. The label is suffixed '
                         '@seed<N> so arms.jsonl and the output directories stay '
                         'unambiguous across seeds.')
    args = ap.parse_args()

    cfg, opt, train_cfg, _ = T.load_config(args.config)
    if args.seed is not None and int(args.seed) != int(train_cfg.get('seed', 0)):
        train_cfg = {**train_cfg, 'seed': int(args.seed)}
        label = f'{args.arm}@seed{int(args.seed)}'
    else:
        label = args.arm
    # args.arm stays the CANONICAL name (build_hyp and the baseline-recipe
    # branch below both dispatch on it); `label` is output-only, so arms.jsonl
    # and the run directories stay unambiguous across seeds.
    hyp_seven = build_hyp(args.arm, train_cfg, args.params)
    # hyp carries ONLY the searched values. train_one merges {**train_cfg, **hyp}
    # itself and passes `data` separately, so putting train_cfg in here too raises
    # "got multiple values for keyword argument 'data'".
    hyp = dict(hyp_seven)

    if args.arm == 'baseline-recipe':
        # The baseline is a different RECIPE, not just different hyperparameters:
        # batch 16 not 32, close_mosaic 0 not 10, and optimizer auto -- which
        # resolves to AdamW at lr_fit here, not MuSGD. Dropping `optimizer`
        # restores the auto branch; leaving tune.yaml's MuSGD in place would
        # measure a hybrid that was never anyone's baseline.
        common = baseline_common()
        train_cfg = {k: v for k, v in train_cfg.items() if k != 'optimizer'}
        for k in ('batch', 'close_mosaic', 'epochs', 'patience'):
            if k in common:
                train_cfg[k] = common[k]
        hyp.pop('lr0', None)          # auto-fits lr0; a named lr0 would be ignored anyway
        print('  [baseline-recipe] optimizer=auto (AdamW), '
              f'batch={train_cfg.get("batch")}, close_mosaic={train_cfg.get("close_mosaic")}, '
              'lr0 auto-fitted')

    out = T.CODEBASE / 'tune' / 'result' / 'arms'
    out.mkdir(parents=True, exist_ok=True)
    device = T.resolve_device()
    datasets = T.fold_datasets(opt.get('objective', {}) or {}, train_cfg)

    print(f'=== arm: {label} ===')
    for k in SEVEN:
        print(f'  {k:<10} {hyp_seven[k]:g}')
    print(f'  seed {train_cfg.get("seed")}  epochs {train_cfg.get("epochs")}  '
          f'folds {len(datasets)}  cuda:{device}')

    scores, started = {}, time.time()
    for fold, data in datasets:
        tag = 'single' if fold is None else f'fold_{fold}'
        s, _curve, best_pt = T.train_one(hyp, data, out / label / tag,
                                         train_cfg, opt, device)
        scores[tag] = s
        print(f'  {tag}: {s:.5f}', flush=True)
        if best_pt and not args.keep_weights:
            shutil.rmtree(Path(best_pt).parent, ignore_errors=True)

    J = statistics.fmean(scores.values())
    sd = statistics.stdev(scores.values()) if len(scores) > 1 else 0.0
    rec = {'arm': label, 'J': J, 'fold_std': sd, 'fold_scores': scores,
           'n_folds': len(scores), 'hyp': hyp_seven,
           'seed': train_cfg.get('seed'), 'epochs': train_cfg.get('epochs'),
           'duration_s': round(time.time() - started, 1)}
    with open(out / 'arms.jsonl', 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(rec) + '\n')
    print(f'\n{label}: J = {J:.5f}  (fold sd {sd:.5f}, '
          f'{(time.time()-started)/60:.1f} min)')
    print('Comparable to a TPE trial value: same folds, same reduction, same seed.')


if __name__ == '__main__':
    main()
