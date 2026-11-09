"""Shared evaluation kit for the rebuttal analyses.

capture() runs Ultralytics' own model.val() once and records, per image, the ground truth
and the post-NMS predictions in native pixels. evaluate() then recomputes AP on any image
subset, with merged classes, per-box strata (size, position) or ignore regions, using the
same greedy matching and ap_per_class as the validator. capture() checks that the
recomputed mAP equals val()'s before any number is used.
"""
import json
from pathlib import Path

import numpy as np
import torch

CODEBASE = Path(__file__).resolve().parent.parent
META = CODEBASE / 'data' / 'metadata.json'
IOUV = np.linspace(0.5, 0.95, 10)
NAMES = ['roundabout', 't_intersection', 'x_intersection']


def metadata():
    rows = json.loads(META.read_text())['metadata']
    rows = rows if isinstance(rows, list) else list(rows.values())
    return rows


def capture(weights, data_yaml, split='test', head='one2many', cache=None, workdir=None):
    """Per-image records {stem: {gt, gcls, pr, conf, pcls, shape}} plus val() mAP."""
    if cache is not None and Path(cache).exists():
        z = np.load(cache, allow_pickle=True)
        return z['rec'].item(), float(z['map'])
    from ultralytics import RTDETR, YOLO
    from ultralytics.models.yolo.detect.val import DetectionValidator

    rec = {}
    orig = DetectionValidator.update_metrics

    def hook(self, preds, batch):
        for si, pred in enumerate(preds):
            pb = self._prepare_batch(si, batch)
            def native(b):
                # Un-letterbox without scale_boxes' clipping: a uniform affine map keeps
                # every IoU, so the recomputed matching equals the validator's.
                (gain, _), (pw, ph) = pb['ratio_pad']
                b = b.detach().cpu().double().numpy()
                return (b - np.array([pw, ph, pw, ph])) / gain
            rec[Path(pb['im_file']).stem] = {
                'gt': native(pb['bboxes']) if len(pb['cls']) else np.zeros((0, 4)),
                'gcls': pb['cls'].cpu().numpy().astype(int),
                'pr': native(pred['bboxes']) if len(pred['cls']) else np.zeros((0, 4)),
                'conf': pred['conf'].cpu().numpy(),
                'pcls': pred['cls'].cpu().numpy().astype(int),
                'shape': tuple(int(x) for x in pb['ori_shape'])}
        return orig(self, preds, batch)

    DetectionValidator.update_metrics = hook
    try:
        m = (RTDETR if 'rtdetr' in str(weights) else YOLO)(str(weights))
        if head in ('one2one', 'one2many') and hasattr(m.model.model[-1], 'end2end'):
            m.model.model[-1].end2end = head == 'one2one'
        r = m.val(data=str(data_yaml), split=split, device=0, imgsz=640, batch=16,
                  conf=0.001, iou=0.7, max_det=300, half=False, plots=False, verbose=False,
                  project=str(workdir or Path(cache or '.').parent / 'val'), name='v', exist_ok=True)
    finally:
        DetectionValidator.update_metrics = orig
    vmap = float(r.box.map)
    got = evaluate(rec)['map']
    if abs(got - vmap) > 1e-4:
        raise RuntimeError(f'{weights}: recomputed mAP {got:.5f} != val() {vmap:.5f}')
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, rec=np.array(rec, dtype=object), map=vmap)
    return rec, vmap


def box_iou(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    from ultralytics.utils.metrics import box_iou as biou
    return biou(torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32)).numpy()


def match(pcls, gcls, iou):
    """Validator.match_predictions (greedy, highest IoU first): (npred, 10) bool and the
    matched gt index per prediction and threshold (-1 if none)."""
    n = len(pcls)
    tp = np.zeros((n, len(IOUV)), bool)
    gi = -np.ones((n, len(IOUV)), int)
    if not n or not len(gcls):
        return tp, gi
    iou = iou * (gcls[:, None] == pcls[None, :])
    for i, t in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= t)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            tp[m[:, 1], i] = True
            gi[m[:, 1], i] = m[:, 0]
    return tp, gi


def _nms_merge(r, cmap):
    """Map classes through cmap, then class-aware NMS at 0.7 (the val() setting) so that a
    T and an X box on one object do not count as a duplicate after merging."""
    from torchvision.ops import batched_nms
    pcls = cmap[r['pcls']] if len(r['pcls']) else r['pcls']
    if len(pcls) > 1:
        keep = batched_nms(torch.as_tensor(r['pr'], dtype=torch.float32),
                           torch.as_tensor(r['conf'], dtype=torch.float32),
                           torch.as_tensor(pcls), 0.7).numpy()
        keep = np.sort(keep)
    else:
        keep = np.arange(len(pcls))
    return {**r, 'pr': r['pr'][keep], 'conf': r['conf'][keep], 'pcls': pcls[keep],
            'gcls': cmap[r['gcls']] if len(r['gcls']) else r['gcls']}


def evaluate(rec, images=None, cmap=None, stratum=None, ignore=None):
    """AP over `images` (default all).

    cmap     class remapping array, e.g. [0, 1, 1] merges T and X.
    stratum  f(boxes_xyxy, shape) -> bool mask; restricts to boxes in the stratum, COCO
             style: out-of-stratum gt are ignored, predictions matched to them are dropped,
             unmatched predictions are kept only if they fall in the stratum themselves.
    ignore   {stem: boxes}: unmatched predictions with IoU >= 0.5 to these are dropped
             (objects cut by a shift that lost their label).
    Returns {'map', 'map50', 'map75', 'per_class': {name: {ap50, ap75, ap}}, 'n_img', 'n_gt'}.
    """
    from ultralytics.utils.metrics import ap_per_class
    images = list(rec) if images is None else [i for i in images if i in rec]
    cols = [[] for _ in IOUV]   # per threshold: (tp, conf, pcls) chunks
    tcls = []
    for im in images:
        r = rec[im]
        if cmap is not None:
            r = _nms_merge(r, np.asarray(cmap))
        iou = box_iou(r['gt'], r['pr'])
        tp, gi = match(r['pcls'], r['gcls'], iou)
        gin = stratum(r['gt'], r['shape']) if stratum else np.ones(len(r['gcls']), bool)
        pin = stratum(r['pr'], r['shape']) if stratum else np.ones(len(r['pcls']), bool)
        drop_ign = np.zeros(len(r['pcls']), bool)
        if ignore and im in ignore and len(ignore[im]) and len(r['pr']):
            drop_ign = box_iou(ignore[im], r['pr']).max(0) >= 0.5
        tcls.append(r['gcls'][gin])
        for i in range(len(IOUV)):
            matched = gi[:, i] >= 0
            keep = np.where(matched, gin[np.maximum(gi[:, i], 0)] if len(gin) else False,
                            pin & ~drop_ign)
            cols[i].append((tp[keep, i], r['conf'][keep], r['pcls'][keep]))
    tcls = np.concatenate(tcls) if tcls else np.zeros(0)
    if not len(tcls):
        return {'map': float('nan'), 'n_img': len(images), 'n_gt': 0}
    ap = []
    classes = None
    for i in range(len(IOUV)):
        tp = np.concatenate([c[0] for c in cols[i]])[:, None]
        conf = np.concatenate([c[1] for c in cols[i]])
        pcls = np.concatenate([c[2] for c in cols[i]])
        res = ap_per_class(tp, conf, pcls, tcls)
        ap.append(res[5][:, 0]); classes = res[6]
    ap = np.stack(ap, 1)   # (nc_present, 10)
    names = NAMES if cmap is None else [f'c{c}' for c in range(max(cmap) + 1)]
    return {'map': float(ap.mean()), 'map50': float(ap[:, 0].mean()), 'map75': float(ap[:, 5].mean()),
            'per_class': {names[int(c)]: {'ap50': float(a[0]), 'ap75': float(a[5]), 'ap': float(a.mean())}
                          for c, a in zip(classes, ap)},
            'n_img': len(images), 'n_gt': int(len(tcls))}


def error_breakdown(rec, images=None, conf=0.25):
    """Per gt instance at the deployment threshold: the best-IoU prediction of any class
    decides the outcome.  correct: same class, IoU>=0.5;  confused: other class, IoU>=0.5;
    loc_same: same class, 0.1<=IoU<0.5 (extent disagreement);  loc_other: other class,
    0.1<=IoU<0.5;  missed: no prediction with IoU>=0.1."""
    images = list(rec) if images is None else [i for i in images if i in rec]
    out = {n: dict(correct=0, confused=0, loc_same=0, loc_other=0, missed=0, n=0) for n in NAMES}
    cm = np.zeros((4, 4), int)   # rows: predicted (0-2, 3 = background), cols: gt (0-2, 3 = background)
    for im in images:
        r = rec[im]
        k = r['conf'] >= conf
        pr, pc = r['pr'][k], r['pcls'][k]
        iou = box_iou(r['gt'], pr)
        used = set()
        for g, c in enumerate(r['gcls']):
            d = out[NAMES[c]]; d['n'] += 1
            if not len(pr) or iou[g].max() < 0.1:
                d['missed'] += 1; cm[3, c] += 1; continue
            j = int(iou[g].argmax()); v = iou[g, j]
            same = pc[j] == c
            if v >= 0.5:
                d['correct' if same else 'confused'] += 1; cm[pc[j], c] += 1; used.add(j)
            else:
                d['loc_same' if same else 'loc_other'] += 1; cm[3, c] += 1
        for j in range(len(pr)):
            if j not in used and (not len(r['gt']) or iou[:, j].max() < 0.5):
                cm[pc[j], 3] += 1
    return out, cm
