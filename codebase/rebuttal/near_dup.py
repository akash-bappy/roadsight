"""R1.2: could the 45 unlocated test images show sites that are in train/val?

Each image is embedded with an ImageNet ResNet-50 (global average pool, L2-normalised), and
its nearest train/val neighbour by cosine similarity is found. Two reference distributions
come from images whose site is known:
  null      located test images -> nearest train/val image (site-disjoint by construction)
  same-site located train images -> nearest other train image of the SAME site
An unlocated test image whose similarity falls in the same-site range and above the null
range is a candidate shared site. A perceptual-hash distance is reported alongside.

    python rebuttal/near_dup.py      # from codebase/
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evalkit as ek  # noqa: E402

DATA = ek.CODEBASE / 'data'
SPLIT_DIR = {'train': 'train', 'valid': 'valid', 'test': 'test'}


def embed(paths):
    import torchvision
    from torchvision.models import ResNet50_Weights
    w = ResNet50_Weights.IMAGENET1K_V2
    net = torchvision.models.resnet50(weights=w).eval().cuda()
    net.fc = torch.nn.Identity()
    tf = w.transforms()
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 64):
            x = torch.stack([tf(Image.open(p).convert('RGB')) for p in paths[i:i + 64]]).cuda()
            out.append(torch.nn.functional.normalize(net(x), dim=1).cpu())
    return torch.cat(out).numpy()


def phash(paths):
    import imagehash
    return np.array([imagehash.phash(Image.open(p)).hash.flatten() for p in paths])


def pct(x, q):
    return float(np.percentile(x, q))


def main():
    rows = ek.metadata()
    for r in rows:
        r['path'] = DATA / SPLIT_DIR[r['split']] / 'images' / r['image']
        r['loc'] = r['location_id'] if r['geo_source'] != 'none' else None
    E = embed([r['path'] for r in rows])
    Hh = phash([r['path'] for r in rows])
    idx = {k: [i for i, r in enumerate(rows) if r['split'] in k] for k in [('train', 'valid'), ('test',), ('train',)]}
    pool = np.array(idx[('train', 'valid')])
    S = E[idx[('test',)]] @ E[pool].T
    test = idx[('test',)]
    nn_sim = S.max(1); nn = pool[S.argmax(1)]
    ham = np.array([(Hh[t] != Hh[n]).sum() for t, n in zip(test, nn)])
    loc_t = np.array([rows[t]['loc'] is not None for t in test])

    # same-site reference within train: nearest OTHER image of the same site
    tr = [i for i in idx[('train',)] if rows[i]['loc'] is not None]
    St = E[tr] @ E[tr].T
    np.fill_diagonal(St, -1)
    site = np.array([rows[i]['loc'] for i in tr])
    same = np.where(site[:, None] == site[None, :], St, -1).max(1)
    same = same[same > -1]
    diff = np.where(site[:, None] != site[None, :], St, -1).max(1)

    null = nn_sim[loc_t]; unl = nn_sim[~loc_t]
    thr95, thr99 = pct(null, 95), pct(null, 99)
    res = {
        'n_test_located': int(loc_t.sum()), 'n_test_unlocated': int((~loc_t).sum()),
        'null_located_test': {'median': pct(null, 50), 'p95': thr95, 'p99': thr99, 'max': float(null.max())},
        'same_site_train': {'p5': pct(same, 5), 'p25': pct(same, 25), 'median': pct(same, 50)},
        'other_site_train': {'median': pct(diff, 50), 'p95': pct(diff, 95)},
        'unlocated_test': {'median': pct(unl, 50), 'p95': pct(unl, 95), 'max': float(unl.max()),
                           'n_above_null_p95': int((unl > thr95).sum()),
                           'n_above_null_p99': int((unl > thr99).sum()),
                           'n_above_null_max': int((unl > null.max()).sum()),
                           'n_above_same_site_p25': int((unl > pct(same, 25)).sum()),
                           'nn_is_unlocated_train': int(sum(rows[n]['loc'] is None for n in nn[~loc_t]))},
        'phash_hamming_nn': {'located_min': int(ham[loc_t].min()), 'unlocated_min': int(ham[~loc_t].min()),
                             'unlocated_le_10': int((ham[~loc_t] <= 10).sum()),
                             'located_le_10': int((ham[loc_t] <= 10).sum())},
        'flagged_unlocated': [{'test': rows[t]['image'], 'nn': rows[n]['image'], 'nn_split': rows[n]['split'],
                               'sim': float(s), 'phash': int(h)}
                              for t, n, s, h, l in zip(test, nn, nn_sim, ham, loc_t) if not l and s > thr99],
    }
    out = HERE / 'result_test'; out.mkdir(exist_ok=True)
    (out / 'near_dup.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'flagged_unlocated'}, indent=1))
    print('flagged:', len(res['flagged_unlocated']))


if __name__ == '__main__':
    main()
