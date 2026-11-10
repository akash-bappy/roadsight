"""R1.3 / R1.4 on the paper's LOSO checkpoints (3 seasons x 3 seeds, NMS head).

  R1.3  held-out mAP on the full season, on `strict` (sites shared with the training
        seasons removed) and on strict-located (also without the unlocated images,
        whose site is unknown)
  R1.4  held-out AP per box-area tertile (edges from all 3,133 boxes), a scale-
        standardised mAP that re-weights every season's per-tertile AP to the winter
        box-size mix, per altitude band, and the LOSO-minus-pooled gap per tertile on
        the matched subset

    YOLO_CONFIG_DIR=rebuttal/.ultralytics python rebuttal/loso_strata.py   # from codebase/
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evalkit as ek  # noqa: E402

CB = ek.CODEBASE
LOSO = CB / 'data' / 'loso'
# the paper's own LOSO checkpoints (RTX 6000; matched mAP equals loso/result_loso exactly);
# POOLED is the Table 3 YOLO26n, the paper's pooled control
RUNS = CB / 'run' / 'loso'
POOLED = CB / 'run' / 'recipe' / 'yolo26n' / 'yolo26n' / 'weights' / 'best.pt'
WORK = HERE / 'work'
SEASONS = ['summer', 'winter', 'autumn']


def area_edges():
    a = []
    for split in ('train', 'valid', 'test'):
        for f in (CB / 'data' / split / 'labels').glob('*.txt'):
            for ln in f.read_text().split('\n'):
                if ln.strip():
                    _, _, _, w, h = map(float, ln.split())
                    a.append(w * h)
    a = np.array(a)
    return len(a), np.percentile(a, [100 / 3, 200 / 3])


def area_stratum(lo, hi):
    def f(b, shape):
        if not len(b):
            return np.zeros(0, bool)
        a = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) / (shape[0] * shape[1])
        return (a >= lo) & (a < hi)
    return f


def stems(d):
    return [p.stem for p in (d / 'images').iterdir()]


def ms(xs):
    xs = np.asarray([x for x in xs if x == x], float)
    return {'mean': float(xs.mean()), 'sd': float(xs.std(ddof=1)) if len(xs) > 1 else 0.0, 'n': int(len(xs))}


def gt_share(rec, bins):
    n = np.array([sum(int(s(r['gt'], r['shape']).sum()) for r in rec.values()) for s in bins], float)
    return n / n.sum()


def main():
    n_boxes, (e1, e2) = area_edges()
    bins = [area_stratum(0, e1), area_stratum(e1, e2), area_stratum(e2, 10)]
    bin_names = [f'small (<{100 * e1:.1f}%)', f'medium ({100 * e1:.1f}-{100 * e2:.1f}%)', f'large (>={100 * e2:.1f}%)']
    meta = {r['image'].rsplit('.', 1)[0]: r for r in ek.metadata()}
    out = {'area_tertile_edges_pct_of_frame': [100 * e1, 100 * e2], 'n_boxes_for_edges': n_boxes,
           'bins': bin_names, 'seasons': {}}
    recs = {}
    for season in SEASONS:
        fold = LOSO / season
        strict = set(stems(fold / 'test_strict'))
        matched = stems(fold / 'matched')
        strict_loc = [s for s in strict if meta[s]['geo_source'] != 'none']
        # matched holds unlocated images that may be near-duplicates of the pooled model's
        # training frames (rebuttal R1.2), so the paired gap is also taken on located ones
        matched_loc = [s for s in matched if meta[s]['geo_source'] != 'none']
        alt = {b: [s for s in stems(fold / 'test') if meta[s]['alt_band'] == b]
               for b in ('low_lt40m', 'mid_40to70m', 'high_ge70m', 'unknown')}
        prec, _ = ek.capture(POOLED, fold / 'data_matched.yaml', 'test',
                             cache=WORK / 'cache' / f'pooled-{season}-matched.npz', workdir=WORK / 'val')
        per = {}
        for w in sorted(RUNS.glob(f'{season}-seed_*/weights/best.pt')):
            run = w.parent.parent.name
            rec, vmap = ek.capture(w, fold / 'data.yaml', 'test',
                                   cache=WORK / 'cache' / f'{RUNS.name}-{run}.npz', workdir=WORK / 'val')
            recs[run] = rec
            d = {'plain': ek.evaluate(rec)['map'], 'strict': ek.evaluate(rec, strict)['map'],
                 'strict_located': ek.evaluate(rec, strict_loc)['map'],
                 'matched': ek.evaluate(rec, matched)['map'],
                 'matched_gap': ek.evaluate(rec, matched)['map'] - ek.evaluate(prec)['map'],
                 'matched_located_gap': ek.evaluate(rec, matched_loc)['map'] - ek.evaluate(prec, matched_loc)['map'],
                 'bins': [ek.evaluate(rec, stratum=s)['map'] for s in bins],
                 'bins_matched_gap': [ek.evaluate(rec, matched, stratum=s)['map'] -
                                      ek.evaluate(prec, stratum=s)['map'] for s in bins],
                 'alt': {b: (ek.evaluate(rec, im)['map'] if len(im) >= 20 else None) for b, im in alt.items()},
                 'per_class': ek.evaluate(rec)['per_class']}
            per[run] = d
        if not per:
            continue
        rr = list(per)
        out['seasons'][season] = {
            'runs': rr, 'n_images': {'plain': len(stems(fold / 'test')), 'strict': len(strict),
                                     'strict_located': len(strict_loc), 'matched': len(matched),
                                     'matched_located': len(matched_loc),
                                     **{f'alt_{b}': len(v) for b, v in alt.items()}},
            'gt_share_per_bin': gt_share(recs[rr[0]], bins).tolist(),
            'plain': ms([per[r]['plain'] for r in rr]), 'strict': ms([per[r]['strict'] for r in rr]),
            'strict_located': ms([per[r]['strict_located'] for r in rr]),
            'pooled_matched': ek.evaluate(prec)['map'],
            'pooled_matched_located': ek.evaluate(prec, matched_loc)['map'],
            'matched_gap': ms([per[r]['matched_gap'] for r in rr]),
            'matched_located_gap': ms([per[r]['matched_located_gap'] for r in rr]),
            'plain_minus_strict': ms([per[r]['plain'] - per[r]['strict'] for r in rr]),
            'plain_minus_strict_located': ms([per[r]['plain'] - per[r]['strict_located'] for r in rr]),
            'bins': [ms([per[r]['bins'][i] for r in rr]) for i in range(3)],
            'bins_matched_gap_vs_pooled': [ms([per[r]['bins_matched_gap'][i] for r in rr]) for i in range(3)],
            'alt': {b: (ms([per[r]['alt'][b] for r in rr]) if per[rr[0]]['alt'][b] is not None else None)
                    for b in alt},
            'per_class': {c: ms([per[r]['per_class'].get(c, {}).get('ap', np.nan) for r in rr])
                          for c in ek.NAMES},
            'per_run': per}
    if 'winter' in out['seasons']:
        wshare = np.array(out['seasons']['winter']['gt_share_per_bin'])
        for season, d in out['seasons'].items():
            std = [float(np.dot(wshare, [d['per_run'][r]['bins'][i] for i in range(3)])) for r in d['runs']]
            d['scale_standardised_to_winter'] = ms(std)
    (HERE / 'result_loso').mkdir(exist_ok=True)
    (HERE / 'result_loso' / 'loso_strata.json').write_text(json.dumps(out, indent=1))
    for s, d in out['seasons'].items():
        print(s, {k: round(d[k]['mean'], 3) for k in ('plain', 'strict', 'strict_located')},
              'bins', [round(b['mean'], 3) for b in d['bins']],
              'std', round(d.get('scale_standardised_to_winter', {}).get('mean', np.nan), 3))


if __name__ == '__main__':
    main()
