"""Rebuttal analyses on the official test split with the paper's ten k-fold YOLO26n checkpoints
(5 folds x 2 seeds, NMS head). Inference only; the dataset is read, never written.

  R1.2  test mAP on located images (site-disjoint by construction) vs the 45 unlocated
  R1.6  per-class AP50/AP75, T+X merged AP, error breakdown and confusion matrix at 0.25,
        T/X AP by camera pitch (oblique -60 deg vs nadir -90 deg)
  R2.5  AP for boxes centred in the middle fifth vs outside, and mAP under horizontal and
        vertical shifts of the image content (vertical = control for border/clipping)

    YOLO_CONFIG_DIR=rebuttal/.ultralytics python rebuttal/test_analyses.py   # from codebase/
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evalkit as ek  # noqa: E402

CB = ek.CODEBASE
# the paper's own k-fold checkpoints (RTX 6000; per-fold test mAP equals kfold/result exactly)
KF = 'kfold-baseline'
CKPTS = sorted((CB / 'run' / KF).glob('fold_*-seed_*/weights/best.pt'))
TEST = CB / 'data' / 'test'
WORK = HERE / 'work'
OUT = HERE / 'result_test'
SHIFTS = [0.1, 0.2, 0.3]


def make_shift(axis, frac):
    """Shifted copy of the test split in WORK; returns (data.yaml, ignore boxes per image)."""
    sign = 1 if frac > 0 else -1
    tag = f'{axis}{"+" if sign > 0 else "-"}{abs(frac):.1f}'
    root = WORK / 'shift' / tag
    ign_path = root / 'ignore.json'
    if ign_path.exists():
        ign = {k: np.array(v).reshape(-1, 4) for k, v in json.loads(ign_path.read_text()).items()}
        return root / 'data.yaml', ign, tag
    (root / 'images').mkdir(parents=True, exist_ok=True)
    (root / 'labels').mkdir(parents=True, exist_ok=True)
    ign = {}
    for p in sorted((TEST / 'images').glob('*.jpg')):
        im = Image.open(p).convert('RGB'); W, H = im.size
        dx = int(round(frac * W)) if axis == 'h' else 0
        dy = int(round(frac * H)) if axis == 'v' else 0
        can = Image.new('RGB', (W, H), (114, 114, 114)); can.paste(im, (dx, dy))
        can.save(root / 'images' / p.name, quality=95)
        lines, ig = [], []
        lab = TEST / 'labels' / (p.stem + '.txt')
        for ln in (lab.read_text().split('\n') if lab.exists() else []):
            if not ln.strip():
                continue
            c, x, y, w, h = map(float, ln.split())
            x1, y1, x2, y2 = (x - w / 2) * W + dx, (y - h / 2) * H + dy, (x + w / 2) * W + dx, (y + h / 2) * H + dy
            cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
            vis = max(cx2 - cx1, 0) * max(cy2 - cy1, 0) / ((x2 - x1) * (y2 - y1))
            if vis >= 0.5:
                lines.append(f'{int(c)} {(cx1 + cx2) / 2 / W:.6f} {(cy1 + cy2) / 2 / H:.6f} '
                             f'{(cx2 - cx1) / W:.6f} {(cy2 - cy1) / H:.6f}')
            elif vis > 0:
                ig.append([cx1, cy1, cx2, cy2])
        (root / 'labels' / (p.stem + '.txt')).write_text('\n'.join(lines) + ('\n' if lines else ''))
        if ig:
            ign[p.stem] = ig
    (root / 'data.yaml').write_text(f'train: {root / "images"}\ntest: {root / "images"}\nval: {root / "images"}\nnc: 3\n'
                                    f'names: {ek.NAMES}\n')
    ign_path.write_text(json.dumps(ign))
    return root / 'data.yaml', {k: np.array(v) for k, v in ign.items()}, tag


def centre_stratum(inside):
    def f(b, shape):
        if not len(b):
            return np.zeros(0, bool)
        cx = (b[:, 0] + b[:, 2]) / 2 / shape[1]
        m = (cx >= 0.4) & (cx <= 0.6)
        return m if inside else ~m
    return f


def ms(xs):
    xs = np.asarray([x for x in xs if x == x], float)
    return {'mean': float(xs.mean()), 'sd': float(xs.std(ddof=1)) if len(xs) > 1 else 0.0, 'n': int(len(xs))}


def main():
    assert len(CKPTS) == 10, CKPTS
    meta = [r for r in ek.metadata() if r['split'] == 'test']
    stems = {r['image'].rsplit('.', 1)[0]: r for r in meta}
    located = [s for s, r in stems.items() if r['geo_source'] != 'none']
    unlocated = [s for s, r in stems.items() if r['geo_source'] == 'none']
    pitch = {s: r['gimbal_pitch_deg'] for s, r in stems.items()}
    oblique = [s for s, p in pitch.items() if p is not None and -70 <= p <= -50]
    nadir = [s for s, p in pitch.items() if p is not None and p <= -85]
    shifted = [make_shift(a, s * f) for a in ('h', 'v') for f in SHIFTS for s in (1, -1)]

    per = {}
    for w in CKPTS:
        run = w.parent.parent.name
        rec, vmap = ek.capture(w, CB / 'data' / 'data.yaml', 'test',
                               cache=WORK / 'cache' / f'{KF}-{run}.npz', workdir=WORK / 'val')
        d = {'val_map': vmap,
             'all': ek.evaluate(rec), 'located': ek.evaluate(rec, located),
             'unlocated': ek.evaluate(rec, unlocated),
             'tx_merged': ek.evaluate(rec, cmap=[0, 1, 1]),
             'oblique': ek.evaluate(rec, oblique), 'nadir': ek.evaluate(rec, nadir),
             'centre_in': ek.evaluate(rec, stratum=centre_stratum(True)),
             'centre_out': ek.evaluate(rec, stratum=centre_stratum(False))}
        eb, cm = ek.error_breakdown(rec)
        d['errors'], d['confusion'] = eb, cm.tolist()
        d['shift'] = {}
        for yml, ign, tag in shifted:
            r2, v2 = ek.capture(w, yml, 'test', cache=WORK / 'cache' / f'{KF}-{run}-{tag}.npz',
                                workdir=WORK / 'val')
            d['shift'][tag] = {'val_map': v2, 'map_ignore': ek.evaluate(r2, ignore=ign)['map']}
        per[run] = d
        print(run, f"all {d['all']['map']:.4f} loc {d['located']['map']:.4f} "
                   f"unloc {d['unlocated']['map']:.4f}", flush=True)

    runs = list(per)
    agg = {'checkpoints': runs, 'n_images': {'all': len(stems), 'located': len(located),
           'unlocated': len(unlocated), 'oblique': len(oblique), 'nadir': len(nadir)}}
    for key in ('all', 'located', 'unlocated', 'tx_merged', 'oblique', 'nadir', 'centre_in', 'centre_out'):
        agg[key] = {'map': ms([per[r][key]['map'] for r in runs]),
                    'map50': ms([per[r][key]['map50'] for r in runs]),
                    'map75': ms([per[r][key]['map75'] for r in runs]),
                    'n_gt': per[runs[0]][key]['n_gt'],
                    'per_class': {c: {m: ms([per[r][key]['per_class'].get(c, {}).get(m, np.nan) for r in runs])
                                      for m in ('ap50', 'ap75', 'ap')}
                                  for c in per[runs[0]][key]['per_class']}}
    agg['located_minus_unlocated'] = ms([per[r]['located']['map'] - per[r]['unlocated']['map'] for r in runs])
    agg['all_minus_located'] = ms([per[r]['all']['map'] - per[r]['located']['map'] for r in runs])
    agg['centre_in_minus_out'] = ms([per[r]['centre_in']['map'] - per[r]['centre_out']['map'] for r in runs])
    agg['errors'] = {c: {k: int(sum(per[r]['errors'][c][k] for r in runs)) for k in per[runs[0]]['errors'][c]}
                     for c in ek.NAMES}
    agg['confusion_sum'] = np.sum([per[r]['confusion'] for r in runs], 0).tolist()
    agg['shift'] = {}
    base = [per[r]['all']['map'] for r in runs]
    for _, _, tag in shifted:
        vals = [per[r]['shift'][tag]['map_ignore'] for r in runs]
        agg['shift'][tag] = {'map': ms(vals), 'drop': ms([b - v for b, v in zip(base, vals)])}
    for a in ('h', 'v'):
        for f in SHIFTS:
            d = [np.mean([base[i] - per[r]['shift'][f'{a}{s}{f:.1f}']['map_ignore'] for s in '+-'])
                 for i, r in enumerate(runs)]
            agg['shift'][f'{a}_{f:.1f}_mean_drop'] = ms(d)
    for f in SHIFTS:
        agg['shift'][f'h_minus_v_drop_{f:.1f}'] = ms(
            [np.mean([per[r]['shift'][f'v{s}{f:.1f}']['map_ignore'] - per[r]['shift'][f'h{s}{f:.1f}']['map_ignore']
                      for s in '+-']) for r in runs])
    OUT.mkdir(exist_ok=True)
    (OUT / 'test_analyses.json').write_text(json.dumps({'aggregate': agg, 'per_checkpoint': per}, indent=1))
    print(json.dumps({k: agg[k] for k in ('n_images', 'located_minus_unlocated', 'all_minus_located',
                                          'centre_in_minus_out', 'errors')}, indent=1))


if __name__ == '__main__':
    main()
