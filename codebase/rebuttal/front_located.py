"""R1.2 for Table 3: located-only scores. Default: the 8 Pareto-front reruns (batch 3).
--table3: the 17 original Table 3 checkpoints (run/recipe), written to table3_located.json.

Each rerun (run/rebuttal-front, trained on the RTX 6000 Ada by run_rtx6000.sh) is scored
on all / located / unlocated test and validation images, NMS head. The published Table 3 number
is listed beside it; compare located with the rerun's own all-image score, not with Table 3.
Latency is not measured: Table 3 keeps its RTX 6000 latency.

    YOLO_CONFIG_DIR=rebuttal/.ultralytics python rebuttal/front_located.py   # from codebase/
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evalkit as ek  # noqa: E402

CB = ek.CODEBASE
PAPER = json.loads((CB / 'result' / 'baseline' / 'baseline_results.json').read_text())['models']
RUNS = {m: f'rebuttal-front/{m}' for m in
        ('yolov8n', 'yolo11n', 'yolo11s', 'yolo26n', 'yolo26s', 'yolo26x', 'rtdetr-l', 'rtdetr-x')}
OUT = 'front_located.json'
if '--table3' in sys.argv:
    # the original Table 3 checkpoints, all 17 (run/recipe on the RTX 6000); 'rerun_minus_paper'
    # is then a check that these are the Table 3 models (should be ~0)
    RUNS = {m: f'recipe/{m}' for m in PAPER}
    RUNS['rtdetr-x'] = 'recipe/rtdetr-x-lr1e4'
    OUT = 'table3_located.json'


def subsets(split):
    rows = [r for r in ek.metadata() if r['split'] == {'val': 'valid'}.get(split, split)]
    st = lambda r: r['image'].rsplit('.', 1)[0]  # noqa: E731
    return {'all': None, 'located': [st(r) for r in rows if r['geo_source'] != 'none'],
            'unlocated': [st(r) for r in rows if r['geo_source'] == 'none']}


def main():
    res = {}
    for m, run in RUNS.items():
        ev = CB / 'run' / run / 'eval.json'
        if not ev.exists():
            print('missing', run)
            continue
        w = Path(json.loads(ev.read_text())['weights'])
        r = {'run': run, 'paper': {sp: PAPER[m]['splits'][sp]['mAP50-95'] for sp in ('test', 'val')}}
        for split in ('test', 'val'):
            rec, _ = ek.capture(w, CB / 'data' / 'data.yaml', split,
                                cache=HERE / 'work' / 'cache' / f'{run.replace("/", "__")}-{split}.npz',
                                workdir=HERE / 'work' / 'val')
            r[split] = {}
            for k, ims in subsets(split).items():
                e = ek.evaluate(rec, ims)
                r[split][k] = {'map': e['map'], 'ap': {c: e['per_class'].get(c, {}).get('ap') for c in ek.NAMES}}
        res[m] = r
    ms = list(res)
    out = {'models': res}
    if len(ms) >= 3:
        g = lambda sp, k: np.array([res[m][sp][k]['map'] for m in ms])  # noqa: E731
        p = np.array([res[m]['paper']['test'] for m in ms])
        out['test_all_minus_located'] = {'mean': float((g('test', 'all') - g('test', 'located')).mean()),
                                         'min': float((g('test', 'all') - g('test', 'located')).min()),
                                         'max': float((g('test', 'all') - g('test', 'located')).max())}
        out['val_all_minus_located_mean'] = float((g('val', 'all') - g('val', 'located')).mean())
        out['rerun_minus_paper_test'] = {'mean': float((g('test', 'all') - p).mean()),
                                         'sd': float((g('test', 'all') - p).std(ddof=1)),
                                         'max_abs': float(np.abs(g('test', 'all') - p).max())}
        pv = np.array([res[m]['paper']['val'] for m in ms])
        out['rerun_minus_paper_val'] = {'mean': float((g('val', 'all') - pv).mean()),
                                        'max_abs': float(np.abs(g('val', 'all') - pv).max())}
        out['spearman'] = {'test_all_vs_located': float(spearmanr(g('test', 'all'), g('test', 'located'))[0]),
                           'paper_vs_rerun_test_all': float(spearmanr(p, g('test', 'all'))[0]),
                           'paper_vs_rerun_located': float(spearmanr(p, g('test', 'located'))[0])}
    (HERE / 'result_front').mkdir(exist_ok=True)
    (HERE / 'result_front' / OUT).write_text(json.dumps(out, indent=1))
    print(f'{"model":9s} {"T3":>6s} {"all":>6s} {"loc":>6s} {"unloc":>6s} | val all {"loc":>6s}')
    for m in ms:
        r = res[m]
        print(f'{m:9s} {r["paper"]["test"]:6.3f} {r["test"]["all"]["map"]:6.3f} {r["test"]["located"]["map"]:6.3f} '
              f'{r["test"]["unlocated"]["map"]:6.3f} | val {r["val"]["all"]["map"]:6.3f} {r["val"]["located"]["map"]:6.3f}')
    for k in ('test_all_minus_located', 'val_all_minus_located_mean', 'rerun_minus_paper_test',
              'rerun_minus_paper_val', 'spearman'):
        print(k, out.get(k))


if __name__ == '__main__':
    main()
