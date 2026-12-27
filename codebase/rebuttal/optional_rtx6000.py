"""Supplementary runs on the RTX 6000 that trained the paper; controls are the paper's own models.

22 runs: RT-DETR-l letterboxed (seeds 0, 1) and resized (seed 1; seed 0 is Table 3), YOLO26s
k-fold (5 folds x 2 seeds), RT-DETR-l leave-one-season-out (3 x 3). Finished runs (eval.json)
are skipped, so re-running resumes. From codebase/, with WANDB_MODE=disabled and YOLO_CONFIG_DIR:

    python rebuttal/optional_rtx6000.py check | loso | rest | summary
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CB = HERE.parent
sys.path[:0] = [str(HERE)] + [str(CB / d) for d in ('train', 'kfold', 'loso')]
import evalkit as ek  # noqa: E402
import kfold_analysis as KA  # noqa: E402
import kfold_train as K  # noqa: E402
import loso_train as L  # noqa: E402
import train as T  # noqa: E402
from loso_strata import LOSO, SEASONS, WORK, ms, stems  # noqa: E402
from ultralytics.models.rtdetr.val import RTDETRDataset  # noqa: E402

RUN = CB / 'run'
OUT = RUN / 'optional-rtx6000'
RES = HERE / 'result_optional_rtx6000'
EPOCHS = {}                                   # {'epochs': 1} in a smoke test
STRETCH = RTDETRDataset.load_image
KFOLD = {'yolo26n': RUN / 'kfold-baseline', 'rtdetr-l': RUN / 'kfold-rtdetr-l', 'yolo26s': OUT / 'kfold-yolo26s'}
W = '{0}/{0}/weights/best.pt'
ZOO = {'resized-s0': RUN / 'recipe' / W.format('rtdetr-l'), 'resized-s1': OUT / W.format('rtdetr-l-resized-s1'),
       'letterbox-s0': OUT / W.format('rtdetr-l-letterbox-s0'), 'letterbox-s1': OUT / W.format('rtdetr-l-letterbox-s1')}
SEASON = {'yolo26n': (RUN / 'loso', [RUN / 'recipe' / W.format('yolo26n')]),
          'rtdetr-l': (OUT / 'loso-rtdetr-l', [ZOO['resized-s0'], ZOO['resized-s1']])}
PAPER = {'loso': {'summer': .211, 'winter': .082, 'autumn': .292}, 'kfold': {'yolo26n': .449, 'rtdetr-l': .450},
         'resized-s0': .465}


def letterbox(self, i, rect_mode=False):
    """Long side to imgsz; the train and val transforms already pad to a square."""
    return super(RTDETRDataset, self).load_image(i=i, rect_mode=True)


def zoo(arm, seed):
    name = f'rtdetr-l-{arm}-s{seed}'
    if (OUT / name / 'eval.json').exists():
        return
    cfg = T.load_config()
    cfg['common'].update(project=str(OUT), min_batch=cfg['common']['batch'])
    RTDETRDataset.load_image = letterbox if arm == 'letterbox' else STRETCH
    try:
        T.train('rtdetr', 'l', cfg, f'{arm}-s{seed}', {'seed': seed, 'cache': False, **EPOCHS})
    finally:
        RTDETRDataset.load_image = STRETCH


def kfold_cfg():
    cfg = K.load_config(CB / 'kfold' / 'kfold.yaml')
    cfg['recipe']['variant'] = 's'
    cfg['common'].update(project=str(OUT / 'kfold-yolo26s'), result_dir=str(RES), min_batch=16)
    cfg['wandb']['summary_run'] = False
    K.resolve_recipe(cfg)
    cfg['recipe']['resolved'].update(EPOCHS)
    return cfg


def kfold(fold, seed):
    cfg = kfold_cfg()
    if not (OUT / 'kfold-yolo26s' / f'fold_{fold}-seed_{seed}' / 'eval.json').exists():
        K.train_fold(fold, dict(K.discover_folds(cfg['common']['folds_dir']))[fold], seed, cfg)


def loso(season, seed):
    cfg = L.load_config(HERE / 'loso_rebuttal.yaml')
    cfg['recipe'].update(family='rtdetr', variant='l')
    cfg['common'].update(project=str(OUT / 'loso-rtdetr-l'), result_dir=str(RES), min_batch=16,
                         pooled_weights=str(ZOO['resized-s0']))
    cfg['provenance'] = {'check': K.resolve_recipe(cfg)}
    cfg['recipe']['resolved'].update(EPOCHS)
    if not (OUT / 'loso-rtdetr-l' / f'{season}-seed_{seed}' / 'eval.json').exists():
        L.train_fold(season, dict(L.discover_folds(cfg, [season]))[season], seed, cfg, L.fold_facts(cfg))


JOBS = {'loso': [(loso, s, i) for i in (0, 1, 2) for s in ('winter', 'summer', 'autumn')],
        'rest': [(zoo, 'letterbox', 0), (zoo, 'resized', 1), (zoo, 'letterbox', 1)]
        + [(kfold, f, s) for s in (0, 1) for f in range(5)]}
JOBS['rest'].append(JOBS['loso'].pop())       # evens out the two GPUs


def check():
    """Nothing is trained unless the paper's own models and data are here."""
    need = [ZOO['resized-s0'], *SEASON['yolo26n'][1]]
    need += [KFOLD['yolo26n'] / f'fold_{f}-seed_{s}/weights/best.pt' for f in range(5) for s in (0, 1)]
    need += [SEASON['yolo26n'][0] / f'{s}-seed_{i}/weights/best.pt' for s in SEASONS for i in (0, 1, 2)]
    missing = [str(p) for p in need if not p.exists()]
    assert not missing, missing
    import torch
    import ultralytics
    print(torch.cuda.get_device_name(0), torch.__version__, ultralytics.__version__)
    n = {s: len(list((CB / 'data' / s / 'images').glob('*.jpg'))) for s in ('train', 'valid', 'test')}
    assert n == {'train': 977, 'valid': 210, 'test': 229}, n
    print('CHECK OK')


def maps(w, data, tag, subsets):
    # a model is scored with the input transform it was trained with
    RTDETRDataset.load_image = letterbox if tag.startswith('letterbox') else STRETCH
    try:
        rec = ek.capture(w, data, 'test', cache=WORK / 'cache' / f'{OUT.name}-{tag}.npz', workdir=WORK / 'val')[0]
    finally:
        RTDETRDataset.load_image = STRETCH
    return {k: ek.evaluate(rec, ims)['map'] for k, ims in subsets.items()}


def summary():
    small = [str(p) for p in OUT.rglob('verify.json') if json.loads(p.read_text())['batch_actual'] != 16]
    assert not small, f'batch was reduced: {small}'
    located = {r['image'].rsplit('.', 1)[0] for r in ek.metadata() if r['geo_source'] != 'none'}
    data, subs = CB / 'data' / 'data.yaml', {'all': None, 'located': located}
    out = {'zoo': {k: maps(w, data, k, subs) for k, w in ZOO.items()}, 'kfold': {}, 'loso': {}}
    for arm, d in KFOLD.items():
        runs = [[maps(w, data, f'kfold-{arm}-{f}-{w.parent.parent.name}', subs)
                 for w in sorted(d.glob(f'fold_{f}-seed_*/weights/best.pt'))] for f in range(5)]
        assert all(runs), f'{arm}: a fold is missing'
        out['kfold'][arm] = {k: [ms([r[k] for r in fold])['mean'] for fold in runs] for k in subs}
        out['kfold'][arm]['seeds'] = [len(f) for f in runs]
    for a, b in (('yolo26n', 'yolo26s'), ('yolo26s', 'rtdetr-l')):
        out['kfold'][f'{a} minus {b}'] = {k: KA.paired(
            [x - y for x, y in zip(out['kfold'][a][k], out['kfold'][b][k])], rho=0.25) for k in subs}
    for arm, (d, pooled) in SEASON.items():
        for s in SEASONS:
            m = stems(LOSO / s / 'matched')
            sub = {'matched': m, 'matched_located': [x for x in m if x in located]}
            held = {'held_out': None, 'strict_located': [x for x in stems(LOSO / s / 'test_strict') if x in located]}
            ws = sorted(d.glob(f'{s}-seed_*/weights/best.pt'))
            assert len(ws) == 3, (arm, s, len(ws))
            runs = [maps(w, LOSO / s / 'data.yaml', f'loso-{arm}-{w.parent.parent.name}', {**held, **sub}) for w in ws]
            pool = [maps(w, LOSO / s / 'data_matched.yaml', f'pooled-{arm}{i}-{s}', sub) for i, w in enumerate(pooled)]
            r = {k: ms([x[k] for x in runs]) for k in runs[0]}
            for k in sub:
                p = ms([x[k] for x in pool])
                r[k] = {'images': len(sub[k]), 'loso': r[k], 'pooled': p, 'change': r[k]['mean'] - p['mean']}
            out['loso'][f'{arm}/{s}'] = r
    got = {**{f'loso {s}': (out['loso'][f'yolo26n/{s}']['held_out']['mean'], v) for s, v in PAPER['loso'].items()},
           **{f'kfold {a}': (ms(out['kfold'][a]['all'])['mean'], v) for a, v in PAPER['kfold'].items()},
           'resized-s0': (out['zoo']['resized-s0']['all'], PAPER['resized-s0'])}
    # each new run must also score what its own training script measured
    for k in ('resized-s1', 'letterbox-s0', 'letterbox-s1'):
        ev = json.loads((ZOO[k].parents[2] / 'eval.json').read_text())['splits']['test']['default']['mAP50-95']
        assert abs(ev - out['zoo'][k]['all']) < 1e-3, (k, ev, out['zoo'][k]['all'])
    out['reproduces_paper'] = {k: abs(a - b) < 0.0006 for k, (a, b) in got.items()}
    RES.mkdir(exist_ok=True)
    (RES / 'summary.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode not in JOBS:
        {'check': check, 'summary': summary}[mode]()
        sys.exit()
    check()
    failed = []
    for i, (fn, *a) in enumerate(JOBS[mode], 1):
        print(f'=== [{i}/{len(JOBS[mode])}] {fn.__name__} {a}', flush=True)
        try:
            fn(*a)
        except Exception as e:
            failed.append((fn.__name__, a, repr(e)))
            print('=== FAILED', failed[-1], flush=True)
        finally:
            T._release()
    sys.exit(f'=== FAILED, re-run to retry: {failed}' if failed else print('=== ALL DONE'))
