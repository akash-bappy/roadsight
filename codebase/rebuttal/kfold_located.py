"""R1.2 consequence for the model comparison: the paired k-fold difference YOLO26n minus
RT-DETR-l (the paper's k-fold checkpoints) on all 229 test images and on the 184 located ones.
Seeds are averaged within a fold, then the mean over folds is taken, as in kfold_analysis.

    YOLO_CONFIG_DIR=rebuttal/.ultralytics python rebuttal/kfold_located.py   # from codebase/
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evalkit as ek  # noqa: E402

CB = ek.CODEBASE
# the paper's own k-fold checkpoints (RTX 6000; per-fold test mAP equals kfold/result exactly)
ARMS = {'yolo26n': 'kfold-baseline', 'rtdetr-l': 'kfold-rtdetr-l'}


def main():
    meta = [r for r in ek.metadata() if r['split'] == 'test']
    located = [r['image'].rsplit('.', 1)[0] for r in meta if r['geo_source'] != 'none']
    fold = {}
    for arm, d in ARMS.items():
        for w in sorted((CB / 'run' / d).glob('fold_*-seed_*/weights/best.pt')):
            run = w.parent.parent.name
            rec, _ = ek.capture(w, CB / 'data' / 'data.yaml', 'test',
                                cache=HERE / 'work' / 'cache' / f'{d}-{run}.npz',
                                workdir=HERE / 'work' / 'val')
            f = run.split('-')[0]
            for subset, ims in (('all', None), ('located', located)):
                fold.setdefault((arm, subset, f), []).append(ek.evaluate(rec, ims)['map'])
    out = {}
    folds = sorted({k[2] for k in fold})
    for subset in ('all', 'located'):
        y = np.array([np.mean(fold[('yolo26n', subset, f)]) for f in folds])
        r = np.array([np.mean(fold[('rtdetr-l', subset, f)]) for f in folds])
        d = y - r
        out[subset] = {'yolo26n': float(y.mean()), 'rtdetr_l': float(r.mean()), 'delta': float(d.mean()),
                       'delta_sd': float(d.std(ddof=1)), 'yolo_wins': int((d > 0).sum()),
                       'per_fold_delta': d.tolist()}
    (HERE / 'result_test' / 'kfold_located.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
