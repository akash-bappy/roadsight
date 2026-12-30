"""Run Algorithm 1 of the paper as printed (Eqs. 1-3) and compare it with the released split.

Independent of dataset_prepare.py on purpose. Read-only: uses data/metadata.json and the
label files, writes nothing. Exits with an error if any image lands in another split.

    python codebase/rebuttal/verify_split.py
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
RATIO = {"train": 0.70, "valid": 0.15, "test": 0.15}  # r_j
W, SEED = 0.5, 42

rows = json.loads((DATA / "metadata.json").read_text())["metadata"]


def boxes(stem):
    text = (DATA / rows[stem]["split"] / "labels" / f"{stem}.txt").read_text()
    return Counter(line.split()[0] for line in text.splitlines() if line.strip())


groups = defaultdict(list)
for stem in sorted(rows):
    site = rows[stem]["location_id"]
    groups[f"img:{stem}" if site == "unknown" else f"loc:{site}"].append(stem)

# n_g for the image strata and for the object classes
n_g = {g: {"img": Counter((rows[s]["season"], rows[s]["background"]) for s in stems),
           "cls": sum(map(boxes, stems), Counter())} for g, stems in groups.items()}
n = {K: sum((counts[K] for counts in n_g.values()), Counter()) for K in ("img", "cls")}


def J(j, K, a):  # Eq. 1
    return sum((a[k] - RATIO[j] * n_k) ** 2 / (RATIO[j] * n_k)
               for k, n_k in n[K].items()) / sum(n[K].values())


order = sorted(groups)
random.Random(SEED).shuffle(order)
order.sort(key=lambda g: -len(groups[g]))

a = {j: {"img": Counter(), "cls": Counter()} for j in RATIO}
split_of, negative = {}, 0
for g in order:
    gamma = {}
    for j in RATIO:
        delta = {K: J(j, K, a[j][K] + n_g[g][K]) - J(j, K, a[j][K]) for K in n}  # Eq. 2
        gamma[j] = (1 - W) * delta["img"] + W * delta["cls"]  # Eq. 3
    # Rounded so that exact ties between valid and test are not decided by float noise.
    best = min(gamma, key=lambda j: (round(gamma[j], 12), j))
    negative += gamma[best] < 0
    for K in n:
        a[best][K] += n_g[g][K]
    split_of.update(dict.fromkeys(groups[g], best))

same = sum(split_of[s] == rows[s]["split"] for s in rows)
print(f"{same}/{len(rows)} images match the released split; "
      f"gamma of the chosen split is negative for {negative}/{len(groups)} groups")
assert same == len(rows), "Algorithm 1 does not reproduce the released split"
