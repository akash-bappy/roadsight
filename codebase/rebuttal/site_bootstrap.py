"""Task 4: site-level bootstrap of the paired k-fold difference on the test split.

Each checkpoint is scored once on the test split with the same model.val() call that
kfold_train.py uses, and the per-image match statistics (tp at 10 IoU thresholds, conf,
pred_cls, target_cls) are captured and cached. Resampling units are the capture sites of
the test split (metadata.json `location_id`); images without a site (`unknown`) are each
their own unit. Every bootstrap replicate draws units with replacement, applies the SAME
draw to every checkpoint, recomputes mAP50-95 from the pooled per-image statistics, and
forms the paired difference exactly as kfold_analysis.py does: seeds averaged within fold,
then the mean over folds of (arm A - arm B).

Needs Ultralytics >= 8.4.131 (per-image `im_name` in DetMetrics.update_stats).

    python site_bootstrap.py --out OUT_DIR \
        --arm "yolo26n:one2many:run/kfold-baseline/fold_*-seed_*/weights/best.pt" \
        --arm "rtdetr-l:default:run/kfold-rtdetr-l/fold_*-seed_*/weights/best.pt"
"""
import argparse, glob, json, re
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

CODEBASE = Path(__file__).resolve().parents[1]
DATA = CODEBASE / 'data' / 'data.yaml'
META = CODEBASE / 'data' / 'metadata.json'


def score_checkpoint(weights, head, cache):
    """Per-image stats of one checkpoint on the test split, cached as .npz."""
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z['per_image'].item(), float(z['map'])
    from ultralytics import RTDETR, YOLO
    from ultralytics.utils.metrics import DetMetrics
    per_image = {}
    orig = DetMetrics.update_stats

    def capture(self, stat):
        per_image[Path(stat['im_name']).stem] = {k: np.asarray(stat[k]) for k in
                                                ('tp', 'conf', 'pred_cls', 'target_cls')}
        return orig(self, stat)

    DetMetrics.update_stats = capture
    try:
        m = (RTDETR if 'rtdetr' in str(weights) else YOLO)(str(weights))
        if head in ('one2one', 'one2many'):
            m.model.model[-1].end2end = head == 'one2one'
        r = m.val(data=str(DATA), split='test', device=0, plots=False, verbose=False,
                  project=str((cache.parent / 'val').resolve()), name=cache.stem, exist_ok=True)
    finally:
        DetMetrics.update_stats = orig
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, per_image=np.array(per_image, dtype=object), map=float(r.box.map))
    return per_image, float(r.box.map)


def map5095(flat, idx_pred, idx_tgt):
    from ultralytics.utils.metrics import ap_per_class
    tp, conf, pcls, tcls = flat
    ap = ap_per_class(tp[idx_pred], conf[idx_pred], pcls[idx_pred], tcls[idx_tgt])[5]
    return float(ap.mean()) if len(ap) else 0.0


def flatten(per_image, images):
    """Concatenate per-image arrays in `images` order; return arrays and per-image slices."""
    tp, conf, pcls, tcls, sp, st = [], [], [], [], {}, {}
    npred = ntgt = 0
    for im in images:
        s = per_image[im]
        k, t = len(s['conf']), len(s['target_cls'])
        tp.append(s['tp'].reshape(k, -1) if k else np.zeros((0, 10), bool))
        conf.append(s['conf']); pcls.append(s['pred_cls']); tcls.append(s['target_cls'])
        sp[im] = np.arange(npred, npred + k); st[im] = np.arange(ntgt, ntgt + t)
        npred += k; ntgt += t
    return (np.concatenate(tp), np.concatenate(conf), np.concatenate(pcls),
            np.concatenate(tcls)), sp, st


_W = {}


def _init(flats, unit_pred, unit_tgt):
    _W.update(flats=flats, up=unit_pred, ut=unit_tgt)


def _replicate(draw):
    ip = np.concatenate([_W['up'][u] for u in draw])
    it = np.concatenate([_W['ut'][u] for u in draw])
    return [map5095(f, ip, it) for f in _W['flats']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', action='append', required=True,
                    help='NAME:HEAD:GLOB; exactly two arms, the difference is first - second')
    ap.add_argument('--out', required=True)
    ap.add_argument('--resamples', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    meta = json.loads(META.read_text())['metadata']
    test = sorted(k for k, r in meta.items() if r['split'] == 'test')
    units = defaultdict(list)
    for im in test:
        loc = str(meta[im]['location_id'])
        units[f'img_{im}' if loc == 'unknown' else loc].append(im)
    unit_names = sorted(units)

    arms, ckpts = [], []   # arms: (name, {fold: [ckpt index]})
    for spec in a.arm:
        name, head, pattern = spec.split(':', 2)
        paths = sorted(glob.glob(pattern))
        if not paths:
            raise SystemExit(f'no checkpoints match {pattern}')
        folds = defaultdict(list)
        for p in paths:
            f = re.search(r'fold_(\d+)', p)
            folds[int(f.group(1)) if f else 0].append(len(ckpts))
            ckpts.append((name, head, p))
        arms.append((name, dict(folds)))
    if len(arms) != 2:
        raise SystemExit('give exactly two --arm')

    flats, unit_tgt, full = [], None, []
    for i, (name, head, p) in enumerate(ckpts):
        tag = re.sub(r'[^A-Za-z0-9]+', '_', f'{name}_{head}_{p}')[-120:]
        per_image, m = score_checkpoint(p, head, out / 'cache' / f'{tag}.npz')
        missing = set(test) - set(per_image)
        if missing:
            raise SystemExit(f'{p}: {len(missing)} test images without stats')
        flat, sp, st = flatten(per_image, test)
        flats.append(flat)
        if unit_tgt is None:   # target slices are identical across checkpoints
            unit_tgt = {u: np.concatenate([st[im] for im in units[u]]) for u in unit_names}
        # prediction slices differ per checkpoint
        unit_pred_i = {u: np.concatenate([sp[im] for im in units[u]]) for u in unit_names}
        full.append((m, unit_pred_i))
        print(f'[{i+1}/{len(ckpts)}] {name} {head} {p}: val() mAP50-95 {m:.4f}')

    # one draw of units per replicate, shared by every checkpoint (paired resampling)
    rng = np.random.default_rng(a.seed)
    draws = [rng.choice(unit_names, size=len(unit_names), replace=True)
             for _ in range(a.resamples)]

    def diff(scores):
        fa = {f: np.mean([scores[i] for i in ix]) for f, ix in arms[0][1].items()}
        fb = {f: np.mean([scores[i] for i in ix]) for f, ix in arms[1][1].items()}
        common = sorted(set(fa) & set(fb))
        return float(np.mean([fa[f] - fb[f] for f in common])), common

    point = []
    for flat, (_, up) in zip(flats, full):
        ip = np.concatenate([up[u] for u in unit_names])
        it = np.concatenate([unit_tgt[u] for u in unit_names])
        point.append(map5095(flat, ip, it))
    d0, common = diff(point)

    reps = np.empty((a.resamples, len(ckpts)))
    for i, (flat, (_, up)) in enumerate(zip(flats, full)):
        with Pool(a.workers, initializer=_init, initargs=([flat], up, unit_tgt)) as pool:
            reps[:, i] = [r[0] for r in pool.map(_replicate, draws, chunksize=64)]
        print(f'bootstrap {i+1}/{len(ckpts)} done')
    deltas = np.array([diff(r)[0] for r in reps])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    arm_means = {n: [float(np.mean([np.mean([r[i] for i in ix]) for ix in folds.values()]))
                     for r in reps] for n, folds in arms}

    res = {
        'arms': {n: {str(f): [ckpts[i][2] for i in ix] for f, ix in folds.items()}
                 for n, folds in arms},
        'heads': {ckpts[i][0]: ckpts[i][1] for i in range(len(ckpts))},
        'folds_paired': common,
        'units': {u: len(units[u]) for u in unit_names},
        'n_units': len(unit_names), 'n_images': len(test),
        'resamples': a.resamples, 'seed': a.seed,
        'point': {'per_checkpoint_recomputed': point,
                  'per_checkpoint_val': [m for m, _ in full], 'delta': d0},
        'bootstrap': {'delta_mean': float(deltas.mean()), 'delta_sd': float(deltas.std(ddof=1)),
                      'ci95_percentile': [float(lo), float(hi)],
                      'half_width': float((hi - lo) / 2),
                      'p_two_sided': float(min(1.0, 2 * min((deltas <= 0).mean(),
                                                           (deltas >= 0).mean()))),
                      'arm_sd': {n: float(np.std(v, ddof=1)) for n, v in arm_means.items()}},
    }
    (out / 'site_bootstrap.json').write_text(json.dumps(res, indent=2))
    b = res['bootstrap']
    (out / 'site_bootstrap.md').write_text(
        f"# Site-level bootstrap: {arms[0][0]} - {arms[1][0]} (test mAP50-95)\n\n"
        f"Units: {len(unit_names)} ({sum(1 for u in unit_names if not u.startswith('img_'))} "
        f"located sites + {sum(1 for u in unit_names if u.startswith('img_'))} single images), "
        f"{len(test)} images; {a.resamples} resamples, seed {a.seed}; folds paired: {common}.\n\n"
        f"| Quantity | Value |\n|---|---|\n"
        f"| Point Δ (full test split) | {d0:+.4f} |\n"
        f"| Bootstrap mean Δ | {b['delta_mean']:+.4f} |\n"
        f"| Bootstrap sd of Δ | {b['delta_sd']:.4f} |\n"
        f"| 95% percentile CI | [{lo:+.4f}, {hi:+.4f}] (±{b['half_width']:.4f}) |\n"
        f"| Two-sided bootstrap p | {b['p_two_sided']:.3f} |\n")
    print(json.dumps(res['point'], indent=1)); print(json.dumps(b, indent=1))


if __name__ == '__main__':
    main()
