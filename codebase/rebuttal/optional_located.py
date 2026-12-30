"""Optional runs (optional_rtx4500.py) on image subsets: the LOSO drop on matched and on
matched-located images and the held-out score on strict-located ones, for RT-DETR-l and for
YOLO26n of the same machine, and the paired k-fold difference on located test images.

    YOLO_CONFIG_DIR=rebuttal/.ultralytics python rebuttal/optional_located.py   # from codebase/
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'kfold')]
import evalkit as ek  # noqa: E402
from kfold_analysis import paired  # noqa: E402
from loso_strata import LOSO, SEASONS, WORK, ms, stems  # noqa: E402

OPT, OPTIM = ek.CODEBASE / 'run/optional-rtx4500', ek.CODEBASE / 'run/rebuttal-optim'
Y = 'yolo26n-musgd-s{0}/yolo26n-musgd-s{0}/weights/best.pt'
R = 'rtdetr-l-stretch-s{0}/rtdetr-l-stretch-s{0}/weights/best.pt'
ARMS = {'rtdetr-l': (OPT / 'loso-rtdetr-l', [OPT / R.format(s) for s in (0, 1)]),
        'yolo26n': (ek.CODEBASE / 'run/rebuttal-loso',
                    [OPTIM / Y.format(0), OPTIM / Y.format(1), OPT / Y.format(2)])}


def cap(w, data, tag):
    return ek.capture(w, data, 'test', cache=WORK / 'cache' / f'optional-{tag}.npz', workdir=WORK / 'val')[0]


def main():
    located = {r['image'].rsplit('.', 1)[0] for r in ek.metadata() if r['geo_source'] != 'none'}
    out = {}
    for arm, (runs, pooled) in ARMS.items():
        for season in SEASONS:
            fold = LOSO / season
            subs = {'matched': stems(fold / 'matched')}
            subs['matched_located'] = [s for s in subs['matched'] if s in located]
            held = {'held_out': None, 'strict_located': [s for s in stems(fold / 'test_strict') if s in located]}
            recs = [cap(w, fold / 'data.yaml', f'{arm}-loso-{w.parent.parent.name}')
                    for w in sorted(runs.glob(f'{season}-seed_*/weights/best.pt'))]
            prec = [cap(w, fold / 'data_matched.yaml', f'{arm}-pooled{i}-{season}') for i, w in enumerate(pooled)]
            assert len(recs) == 3
            d = {k: ms([ek.evaluate(r, ims)['map'] for r in recs]) for k, ims in {**held, **subs}.items()}
            for k, ims in subs.items():
                p = ms([ek.evaluate(r, ims)['map'] for r in prec])
                d[k] = {'images': len(ims), 'loso': d[k], 'pooled': p, 'drop': d[k]['mean'] - p['mean'],
                        'drop_map50': ms([ek.evaluate(r, ims)['map50'] for r in recs])['mean']
                        - ms([ek.evaluate(r, ims)['map50'] for r in prec])['mean']}
            out[f'{arm}/{season}'] = d
    data = ek.CODEBASE / 'data/data.yaml'
    score = {v: [ms([ek.evaluate(cap(OPT / f'kfold-yolo26{v}/fold_{f}-seed_{s}/weights/best.pt', data,
                                     f'kfold-{v}-{f}-{s}'), located)['map'] for s in (0, 1)])['mean']
                 for f in range(5)] for v in 'ns'}
    out['kfold_located'] = {**score, 'n_minus_s': paired([a - b for a, b in zip(score['n'], score['s'])], rho=0.25)}
    (HERE / 'result_optional' / 'located.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
