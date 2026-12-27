"""Sec. 5.2 controls for YOLO26n on the RTX 6000 (s to x already ran there, control_train.py table3cfg).

5 runs at Table 3's cache=false: MuSGD seed 1, AdamW and mosaic 0 at seeds 0 and 1. MuSGD seed 0 is
the Table 3 model itself. From codebase/, with WANDB_MODE=disabled and YOLO_CONFIG_DIR:

    python rebuttal/controls_n_rtx6000.py train [--reverse|--list] | summary
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import control_eval as CE  # noqa: E402
import control_train as CT  # noqa: E402

P = 'rebuttal-n-c0'
JOBS = [(P, 'yolo26', 'n', f'{arm}-s{s}', {'seed': s, **ov, **CT.C0})
        for arm, ov, seeds in (('mosaic0', {'mosaic': 0.0}, (0, 1)), ('adamw', CT.ADAMW, (0, 1)), ('musgd', {}, (1,)))
        for s in seeds]
REF = {0: 'recipe/yolo26n', 1: f'{P}/yolo26n-musgd-s1'}


def score(run):
    w, ek = CE.RUN / run / Path(run).name / 'weights' / 'best.pt', CE.ek
    out = {}
    for sp in ('test', 'val'):
        rec, _ = ek.capture(w, CE.CB / 'data' / 'data.yaml', sp, cache=HERE / 'work' / 'cache' / f'{run.replace("/", "__")}-{sp}.npz',
                            workdir=HERE / 'work' / 'val')
        out[sp] = {k: ek.evaluate(rec, ims)['map'] for k, ims in CE.subsets(sp).items()}
    return out


def summary():
    recs = list((CE.RUN / P).rglob('verify.json'))
    assert len(recs) == len(JOBS), f'{len(recs)} of {len(JOBS)} runs finished'
    assert all(json.loads(p.read_text())['batch_actual'] == 16 for p in recs), 'batch was reduced'
    ref = {s: score(r) for s, r in REF.items()}
    assert abs(ref[0]['test']['all'] - 0.433) < 0.0006, ('Table 3 not reproduced', ref[0])
    out = {'musgd': ref}
    for arm in ('adamw', 'mosaic0'):
        runs = {s: score(f'{P}/yolo26n-{arm}-s{s}') for s in (0, 1)}
        d = {f'{sp}_{k}': [runs[s][sp][k] - ref[s][sp][k] for s in (0, 1)] for sp in ('test', 'val') for k in ('all', 'located')}
        out[arm] = {'runs': runs, 'delta': d, 'mean_delta': {k: sum(v) / 2 for k, v in d.items()}}
    (HERE / 'result_control' / 'control_n_rtx6000.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'summary':
        summary()
    else:
        CT.STREAMS['n_c0'] = JOBS
        sys.argv[1:] = ['--stream', 'n_c0', *sys.argv[2:]]
        CT.main()
