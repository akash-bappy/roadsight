"""Optional runs of RoadSight--CVC27/todo.md on the RTX 4500 Ada. Every arm has its control
trained on this machine; nothing here is compared with an RTX 6000 or RTX 2080 number.

  pooled     YOLO26n, all seasons, seed 2 (seeds 0, 1 = run/rebuttal-optim/yolo26n-musgd-s*)
  letterbox  RT-DETR-l, aspect ratio kept and padded, against the default stretch, seeds 0, 1
  kfold      YOLO26s against YOLO26n, 5 folds x 2 seeds
  loso       RT-DETR-l, 3 seasons x 3 seeds; pooled control = the stretch runs

Calls the training functions, not kfold_train.main(), which would overwrite the paper's
k-fold table in paper-cvc/. Finished runs (eval.json) are skipped, so re-running resumes.

    WANDB_MODE=disabled YOLO_CONFIG_DIR=$PWD/rebuttal/.ultralytics python rebuttal/optional_rtx4500.py [--smoke] [yolo|rtdetr]

With `yolo` or `rtdetr` only that half is trained (both fit on the 24 GB card at once); without,
everything unfinished is trained and the tables are written. run_optional_rtx4500.sh does all three.
"""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CB = HERE.parent
sys.path[:0] = [str(CB / d) for d in ('train', 'kfold', 'loso')]
import kfold_analysis as KA  # noqa: E402
import kfold_train as K  # noqa: E402
import loso_train as L  # noqa: E402
import train as T  # noqa: E402
from ultralytics.models.rtdetr.val import RTDETRDataset  # noqa: E402

SMOKE = '--smoke' in sys.argv
OUT = CB / 'run' / ('smoke-optional' if SMOKE else 'optional-rtx4500')
RES = OUT / 'result' if SMOKE else HERE / 'result_optional'
STRETCH = RTDETRDataset.load_image


def letterbox(self, i, rect_mode=False):
    """Long side to imgsz; the train and val transforms already pad to a square."""
    return super(RTDETRDataset, self).load_image(i=i, rect_mode=True)


def zoo(family, variant, arm, **ov):
    name = f"{'yolo26' if family == 'yolo26' else 'rtdetr-'}{variant}-{arm}"
    if (OUT / name / 'eval.json').exists():
        return
    cfg = T.load_config()
    cfg['common'].update(project=str(OUT), min_batch=cfg['common']['batch'])
    RTDETRDataset.load_image = letterbox if arm.startswith('letterbox') else STRETCH
    try:
        T.train(family, variant, cfg, arm, {**ov, **({'epochs': 1} if SMOKE else {})})
    finally:
        RTDETRDataset.load_image = STRETCH


def kfold_cfg(variant):
    cfg = K.load_config(HERE.parent / 'kfold' / 'kfold_rtx4500.yaml')
    cfg['recipe']['variant'] = variant
    cfg['common']['project'] = str(OUT / f'kfold-yolo26{variant}')
    K.resolve_recipe(cfg)
    if SMOKE:
        cfg['recipe']['resolved']['epochs'] = 1
    return cfg


def kfold(variant, fold, seed):
    cfg = kfold_cfg(variant)
    if not (Path(cfg['common']['project']) / f'fold_{fold}-seed_{seed}' / 'eval.json').exists():
        K.train_fold(fold, dict(K.discover_folds(cfg['common']['folds_dir']))[fold], seed, cfg)


def loso_cfg(family='rtdetr', variant='l', result='loso-rtdetr-l', pooled=None):
    cfg = L.load_config(HERE / 'loso_rebuttal.yaml')
    cfg['recipe'].update(family=family, variant=variant)
    cfg['common'].update(project=str(OUT / 'loso-rtdetr-l'), result_dir=str(RES / result),
                         pooled_weights=str(pooled), min_batch=16)
    cfg['provenance'] = {'check': K.resolve_recipe(cfg)}
    if SMOKE:
        cfg['recipe']['resolved']['epochs'] = 1
    return cfg


def loso(season, seed):
    cfg = loso_cfg()
    if not (OUT / 'loso-rtdetr-l' / f'{season}-seed_{seed}' / 'eval.json').exists():
        yamls = dict(L.discover_folds(cfg, [season]))[season]
        L.train_fold(season, yamls, seed, cfg, L.fold_facts(cfg))


def best(name):
    return T._find_checkpoint(OUT, name)[0]


def summarise():
    """Pooled controls on each matched subset, the RT-DETR-l LOSO table, the paired k-fold test."""
    old = CB / 'run/rebuttal-optim'
    # Ultralytics halves the batch by itself on a first-epoch OOM; such a run is not comparable
    small = [str(p) for p in OUT.rglob('verify.json') if json.loads(p.read_text())['batch_actual'] != 16]
    assert not small, f'batch was reduced: {small}'
    pooled = {f'pooled-yolo26n-s{s}': old / f'yolo26n-musgd-s{s}/yolo26n-musgd-s{s}/weights/best.pt'
              for s in (0, 1)}
    pooled['pooled-yolo26n-s2'] = best('yolo26n-musgd-s2')
    for name, w in pooled.items():
        cfg = loso_cfg('yolo26', 'n', name, w)
        L.score_pooled(cfg, L.discover_folds(cfg, cfg['common']['seasons']), L.fold_facts(cfg))
    for s in ((0,) if SMOKE else (1, 0)):
        cfg = loso_cfg(result=f'loso-rtdetr-l-pooled-s{s}', pooled=best(f'rtdetr-l-stretch-s{s}'))
        folds, facts = L.discover_folds(cfg, cfg['common']['seasons']), L.fold_facts(cfg)
        reports, missing = L._load_reports(cfg, folds, cfg['common']['seeds'])
        p = L.score_pooled(cfg, folds, facts)
        if not SMOKE:
            summary = L.aggregate(cfg, reports, p, facts)
            summary['missing_runs'] = missing
            L.write_outputs(cfg, summary)
    zoo_rows = {d.parent.name: json.loads(d.read_text())['splits'] for d in OUT.glob('*/eval.json')}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / 'letterbox_and_pooled.json').write_text(json.dumps(zoo_rows, indent=1))
    if not SMOKE:
        r = KA.compare_arms(kfold_cfg('n'), OUT / 'kfold-yolo26n', OUT / 'kfold-yolo26s', 'yolo26n', 'yolo26s')
        (RES / 'paired_yolo26n_vs_yolo26s.json').write_text(json.dumps(r, indent=1))


SEEDS, FOLDS = ((0,), (0,)) if SMOKE else ((0, 1), range(5))
JOBS = [(zoo, ('yolo26', 'n', 'musgd-s2'), {'seed': 2})]
JOBS += [(zoo, ('rtdetr', 'l', f'{a}-s{s}'), {'seed': s, 'cache': False}) for s in SEEDS for a in ('letterbox', 'stretch')]
JOBS += [(kfold, (v, f, s), {}) for s in SEEDS for f in FOLDS for v in ('s', 'n')]
JOBS += [(loso, (season, s), {}) for s in ((0,) if SMOKE else (0, 1, 2))
         for season in (('winter',) if SMOKE else ('winter', 'summer', 'autumn'))]

if __name__ == '__main__':
    half = next((a for a in sys.argv[1:] if a in ('yolo', 'rtdetr')), None)
    if half:
        JOBS = [j for j in JOBS if half == ('rtdetr' if j[0] is loso or j[1][0] == 'rtdetr' else 'yolo')]
    failed = []
    for i, (fn, a, kw) in enumerate(JOBS, 1):
        print(f'=== [{i}/{len(JOBS)}] {fn.__name__} {a} {kw}', flush=True)
        try:
            fn(*a, **kw)
        except Exception as e:
            failed.append((fn.__name__, a, repr(e)))
            print('=== FAILED', failed[-1], flush=True)
        finally:
            T._release()
    if failed:
        sys.exit(f'=== {len(failed)} FAILED, re-run to retry: {failed}')
    if not half:
        summarise()
    print('=== ALL DONE', flush=True)
