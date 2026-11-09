"""R1.5 control deltas (batch 2 plus the YOLO26n optimiser runs of batch 1).

  optimiser  AdamW minus MuSGD. n: paired by seed (run/rebuttal-optim). s/m/l/x: AdamW run
             minus the paper's Table 3 MuSGD number (baseline_results.json, other GPU, one run),
             so read against the seed SD 0.014.
  mosaic     YOLO26n mosaic 0 minus mosaic 0.5, paired by seed.

Each arm is rescored from its checkpoint on test and validation, all and located images, NMS
head; the Table 3 partner only has all-image scores.

    YOLO_CONFIG_DIR=rebuttal/.ultralytics python rebuttal/control_eval.py   # from codebase/
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evalkit as ek  # noqa: E402

CB = ek.CODEBASE
RUN = CB / 'run'
PAPER = json.loads((CB / 'result' / 'baseline' / 'baseline_results.json').read_text())['models']
PAIRS = {f'rebuttal-optim/yolo26n-adamw-s{s}': f'rebuttal-optim/yolo26n-musgd-s{s}' for s in (0, 1)}
PAIRS.update({f'rebuttal-optim/yolo26{v}-adamw-s0': f'paper:yolo26{v}' for v in 'smlx'})
PAIRS.update({f'rebuttal-mosaic/yolo26n-mosaic0-s{s}': f'rebuttal-optim/yolo26n-musgd-s{s}' for s in (0, 1)})


def subsets(split):
    rows = [r for r in ek.metadata() if r['split'] == {'val': 'valid'}.get(split, split)]
    st = lambda r: r['image'].rsplit('.', 1)[0]  # noqa: E731
    return {'all': None, 'located': [st(r) for r in rows if r['geo_source'] != 'none']}


def score(run):
    if run.startswith('paper:'):
        s = PAPER[run[6:]]['splits']
        return {sp: {'all': s[sp]['mAP50-95'], 'located': None} for sp in ('test', 'val')}
    ev = RUN / run / 'eval.json'
    if not ev.exists():
        return None
    w = Path(json.loads(ev.read_text())['weights'])
    out = {}
    for split in ('test', 'val'):
        rec, _ = ek.capture(w, CB / 'data' / 'data.yaml', split,
                            cache=HERE / 'work' / 'cache' / f'{run.replace("/", "__")}-{split}.npz',
                            workdir=HERE / 'work' / 'val')
        out[split] = {k: ek.evaluate(rec, ims)['map'] for k, ims in subsets(split).items()}
    return out


def main():
    res = {}
    for a, b in PAIRS.items():
        sa, sb = score(a), score(b)
        if sa is None or sb is None:
            print('missing', a if sa is None else b)
            continue
        d = {'vs': b, 'arm': sa, 'ref': sb}
        for sp in ('test', 'val'):
            for k in ('all', 'located'):
                if sb[sp][k] is not None:
                    d[f'delta_{sp}_{k}'] = sa[sp][k] - sb[sp][k]
        res[a] = d
        print(f'{a:42s} vs {b:32s} ' + ' '.join(f'{k[6:]} {v:+.3f}' for k, v in d.items() if k.startswith('delta')))
    (HERE / 'result_control').mkdir(exist_ok=True)
    (HERE / 'result_control' / 'control_eval.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
