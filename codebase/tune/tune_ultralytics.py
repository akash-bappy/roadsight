"""Stage 2b via Ultralytics' own tuners, over the SCREENED factors only.

    .venv/bin/python codebase/tune/tune_ultralytics.py --dry-run
    .venv/bin/python codebase/tune/tune_ultralytics.py --backend ga  --iterations 100
    .venv/bin/python codebase/tune/tune_ultralytics.py --backend ray --iterations 100

Two backends, both from the Ultralytics guides:

  ga   model.tune()               -- the built-in genetic tuner (viable here;
                                     see the note below on tuning.md §2.1-2.3)
       https://docs.ultralytics.com/guides/hyperparameter-tuning
  ray  model.tune(use_ray=True)   -- Ray Tune, ASHA scheduler + Optuna search
       https://docs.ultralytics.com/integrations/ray-tune

The search space is NOT hard-coded here. It is read from tune.yaml: the factor
list from `optuna.include` (emitted by --pb-analyse) and the bounds from `space`.
That is deliberate -- a screened active set and a hand-copied range list drift
apart the moment either is edited, and the whole point of two 16-hour screens was
to establish exactly these seven factors and exactly these bounds.

===========================================================================
READ THIS BEFORE COMPARING ANY NUMBER FROM HERE TO ANYTHING ELSE
===========================================================================

**Different evaluation surface.** `model.tune()` scores each trial by Ultralytics
`fitness` on the **val split** from a **single** training run. The screens and
`tune_optuna.py` score by `J` -- the mean over 5 CV folds cut from *train*, over
the last 10 epochs. todo.md's "three evaluation surfaces, three jobs, do not mix
them" applies with full force: a fitness from this script is NOT comparable to a
screen row's J, is NOT comparable to a `tune_optuna.py` trial, and is NOT test
accuracy. It is a val-split selection statistic.

**On the GA backend: tuning.md's negative result does NOT carry over to this
run, and an earlier version of this docstring wrongly said it did.**

tuning.md §2.1 (operators add nothing over a reordering of the same trials) and
§2.2 (behind plain random sampling) were both measured under conditions that no
longer hold:

  * 25 genes, not 7. §2.3's own conclusion attributes the failure to exactly
    this -- "25 genes at 100 to 300 trials cannot resolve effects of this size
    ... the dimension is too high for the budget either way". At 100 iterations
    this run has ~14 trials per dimension where the old one had ~4.
  * No known signal then; six resolvable effects now. §2.3 found no gene with a
    detectable individual effect. The completed screen resolves six above its own
    ME (pb_screening.md §9.2). Searching a surface with demonstrated structure is
    not the same problem as searching a flat one.
  * lr0 spanned a training cliff. The old runs mutated inside [1e-5, 1e-2], where
    45% of configurations do not train at all (§7.3). Ultralytics' tuner selects
    parents WEIGHTED BY FITNESS, so nearly half its population was J ~ 0 -- that
    corrupts parent selection directly, and is sufficient on its own to produce
    §2.1's "operators contribute nothing" without the operators being at fault.
    On [1e-3, 1e-2] the collapse rate is 3%.

So `--backend ga` is a legitimate and materially different experiment, not a
repeat of a known-negative one. What has NOT changed is the evaluation noise:
whatever either backend selects still has to survive a seed change and a test
split, and the previous round's leader fell 0.0103 on reseed against a 0.0088
noise floor on J. Judge the winner by replication, not by its tuning fitness.

**Expected outcome is no demonstrable gain.** The best configuration measured
anywhere in this project so far is close to Ultralytics' defaults, all 128
screen rows scored below it, and every delta in the previous round sat inside the
0.032 test / 0.0088 J noise floor. Budget is not the binding constraint here --
evaluation noise is. Size this run accordingly and report the true iteration
count, not the planned one (todo.md §2b).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
CODEBASE = HERE.parent
CONFIG = HERE / 'tune.yaml'


def load_space(cfg_path=None, include=None):
    """(space, train_cfg, log_keys, int_keys) straight out of tune.yaml.

    `optuna.include` names the screened factors; `space` gives their bounds. An
    empty include would mean "search everything", which is exactly what the
    screens exist to avoid, so it is refused rather than silently honoured.
    """
    cfg = yaml.safe_load(Path(cfg_path or CONFIG).read_text(encoding='utf-8'))
    opt, space_all = cfg['optuna'], cfg['space']
    names = list(include) if include else list(opt.get('include') or [])
    if not names:
        raise SystemExit(
            'optuna.include is empty in tune.yaml.\n'
            '  That means "search all 24 genes", which is the pre-screening state --\n'
            '  two completed screens exist to narrow it (pb_screening.md §9).\n'
            '  Paste the emitted include list, or pass --include a,b,c to override.')
    missing = [n for n in names if n not in space_all]
    if missing:
        raise SystemExit(f'include names factors absent from `space`: {missing}')

    space = {}
    for n in names:
        v = space_all[n]
        lo, hi = float(v[0]), float(v[1])
        if hi <= lo:
            raise SystemExit(f'{n}: empty range [{lo}, {hi}]')
        space[n] = (lo, hi)

    train_cfg = {k: v for k, v in (cfg.get('train') or {}).items() if v is not None}
    return space, train_cfg, set(opt.get('log') or []), set(opt.get('int') or [])


def build_ray_space(space, log_keys, int_keys):
    """Ray distributions. Log-scale anything tune.yaml marks as log.

    lr0 spans a full decade [1e-3, 1e-2]; sampling it uniformly would put 90% of
    the draws in its top half. tune.yaml already records which genes are
    log-scaled, so that decision is inherited rather than re-made here.
    """
    from ray import tune as ray_tune

    out = {}
    for n, (lo, hi) in space.items():
        if n in int_keys:
            out[n] = ray_tune.randint(int(lo), int(hi) + 1)
        elif n in log_keys and lo > 0:
            out[n] = ray_tune.loguniform(lo, hi)
        else:
            out[n] = ray_tune.uniform(lo, hi)
    return out


def train_args(train_cfg, args):
    """Fixed train args shared by both backends, from tune.yaml's `train` block.

    `val` stays TRUE: the tuner's fitness comes from validation, so val=False
    would leave it scoring nothing. The guide's example disables it only because
    its toy run does not care about the result.
    """
    keep = ('data', 'model', 'epochs', 'batch', 'imgsz', 'optimizer', 'seed',
            'workers', 'cache', 'amp', 'nbs', 'close_mosaic', 'cos_lr', 'rect',
            'multi_scale', 'freeze', 'patience', 'deterministic')
    ta = {k: v for k, v in train_cfg.items() if k in keep}
    data = ta.get('data', 'data/data.yaml')
    ta['data'] = str(data if os.path.isabs(str(data)) else CODEBASE / data)
    if args.epochs:
        ta['epochs'] = args.epochs
    ta.pop('model', None)
    return ta


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--backend', choices=('ga', 'ray'), default='ray',
                    help='ga = built-in genetic tuner; ray = Ray Tune + ASHA (default)')
    ap.add_argument('--iterations', type=int, default=100,
                    help='trial budget. FIX IT BEFORE STARTING and report the true '
                         'number afterwards (todo.md §2b)')
    ap.add_argument('--epochs', type=int, default=None, help='override train.epochs')
    ap.add_argument('--include', default=None,
                    help='comma-separated factor override; default is optuna.include')
    ap.add_argument('--name', default=None, help='output dir name under result/')
    ap.add_argument('--gpu-per-trial', type=int, default=1,
                    help='ray only: 1 gives one trial per card')
    ap.add_argument('--grace-period', type=int, default=10,
                    help='ray only: ASHA will not stop a trial before this epoch')
    ap.add_argument('--search-alg', default='optuna',
                    help='ray only: optuna | hyperopt | bayesopt | bohb')
    ap.add_argument('--config', default=None)
    ap.add_argument('--dry-run', action='store_true',
                    help='print the resolved space and args, train nothing')
    args = ap.parse_args()

    include = [s.strip() for s in args.include.split(',')] if args.include else None
    space, train_cfg, log_keys, int_keys = load_space(args.config, include)
    ta = train_args(train_cfg, args)
    model_name = train_cfg.get('model', 'yolo26n.pt')
    name = args.name or f'tune-ultralytics-{args.backend}'
    out_dir = CODEBASE / 'tune' / 'result' / name

    print(f'=== stage 2b: {args.backend} backend, {args.iterations} iterations ===')
    print(f'model {model_name}   epochs {ta.get("epochs")}   batch {ta.get("batch")}'
          f'   optimizer {ta.get("optimizer")}')
    print(f'data  {ta["data"]}')
    print(f'out   {out_dir}')
    print(f'\nsearch space -- {len(space)} SCREENED factors from tune.yaml '
          f'optuna.include:')
    for n, (lo, hi) in space.items():
        scale = 'log' if n in log_keys else ('int' if n in int_keys else 'uniform')
        print(f'  {n:<12} [{lo:g}, {hi:g}]   {scale}')
    print('\nNOTE: fitness here is VAL-SPLIT, single-run. It is not the screens\' 5-fold J\n'
          '      and not test accuracy. Do not compare it across surfaces.')

    if args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / 'resolved_space.json').write_text(
            json.dumps({'backend': args.backend, 'iterations': args.iterations,
                        'space': {k: list(v) for k, v in space.items()},
                        'log': sorted(log_keys & set(space)),
                        'train_args': ta}, indent=2), encoding='utf-8')
        print(f'\ndry run -- wrote {out_dir / "resolved_space.json"}, trained nothing')
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO
    model = YOLO(model_name)

    if args.backend == 'ga':
        # (min, max) tuples, exactly the guide's format. tune.yaml's optional
        # third element is a Tuner gain and is dropped: load_space keeps only the
        # bounds, so a gain edited in tune.yaml cannot silently change this run.
        print(f'\n[ga] genetic tuner over {len(space)} screened factors. '
              f'tuning.md\'s negative\n     result was measured at 25 genes on an '
              f'lr0 range that was 45% dead;\n     see this file\'s header for why '
              f'it does not carry over.')
        model.tune(space=space, iterations=args.iterations,
                   project=str(out_dir), name='ga', plots=True, save=False, val=True,
                   **ta)
    else:
        ray_space = build_ray_space(space, log_keys, int_keys)
        print(f'\n[ray] ASHA scheduler, grace_period={args.grace_period}, '
              f'search_alg={args.search_alg}, gpu_per_trial={args.gpu_per_trial}')
        result_grid = model.tune(
            space=ray_space, use_ray=True, iterations=args.iterations,
            grace_period=args.grace_period, gpu_per_trial=args.gpu_per_trial,
            search_alg=args.search_alg,
            project=str(out_dir), name='ray', **ta)
        # ResultGrid.get_best_result() cannot infer metric/mode from the Tuner --
        # Ultralytics sets them on the ASHA scheduler, not on TuneConfig, and the
        # smoke test showed get_best_result() failing with "No metric is
        # provided" as a result. TASK2METRIC gives the same string ASHA already
        # scores on ('metrics/mAP50-95(B)' for detect), so passing it explicitly
        # is correct, not a guess.
        from ultralytics.cfg import TASK2METRIC
        metric = TASK2METRIC.get(model.task, 'metrics/mAP50-95(B)')
        try:
            best = result_grid.get_best_result(metric=metric, mode='max')
            print(f'\nbest trial config: {best.config}')
            print(f'best {metric}: {best.metrics.get(metric)}')
            (out_dir / 'best_from_ray.json').write_text(
                json.dumps({'config': best.config, 'metric_name': metric,
                            'metrics': {k: v for k, v in best.metrics.items()
                                        if isinstance(v, (int, float, str))}},
                           indent=2, default=str), encoding='utf-8')
        except Exception as e:                       # noqa: BLE001
            print(f'[ray] could not summarise result grid: {e}', file=sys.stderr)

    print(f'\ndone. results under {out_dir}')
    print('Before quoting anything: it is a val-split statistic, not J and not test.')


if __name__ == '__main__':
    main()
