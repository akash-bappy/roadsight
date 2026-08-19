"""Site-grouped stratified K-fold cross-validation folds over the prepared dataset.

The companion to dataset_prepare.stratified_split(). That function answers "which
images form train/valid/test"; this one answers "given that partition, how do I
cross-validate on it without reintroducing the leakage the partition exists to
prevent". Both share one objective (_deviation_delta) and one grouping rule, so a
fold boundary is exactly as site-disjoint as a split boundary.

Two decisions are worth stating up front.

The test split is held out, not folded. Cross-validation here estimates variance in
the training procedure, so folding the test images in would spend the one partition
reserved for a final unbiased estimate. --include-test overrides this for the case
where the folds are the only evaluation being reported.

Folds are materialised as SYMLINKS, never copies. K folds over ~1200 images would
otherwise write K-1 redundant copies of a 3 GB dataset; the links cost bytes and the
YOLO loaders follow them transparently. The link targets are relative, so the whole
data/ tree stays movable.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

from dataset_prepare import (CLASS_BALANCE_WEIGHT, DATA_DIR, SEED, SPLITS,
                             _deviation_delta)
from image_metadata import class_counts

# Where the fold trees are written. One directory per fold, each with the train/ and
# val/ layout the YOLO loaders expect, so a fold is a drop-in replacement for data/.
FOLDS_DIR = DATA_DIR / "folds"
METADATA_PATH = DATA_DIR / "metadata.json"
DATA_YAML = DATA_DIR / "data.yaml"
PAPER_DATASET_DIR = Path(__file__).resolve().parent.parent / "paper" / "fig" / "dataset"
SEASON_ORDER = ("summer", "winter", "autumn")
# 5 is the default because per-fold validation size tracks the 15% validation share
# the 70:15:15 partition already uses (1/5 = 20%), so a fold's val set is close in
# size to the one the reported hyperparameters were tuned against.
DEFAULT_K = 5


def load_rows(include_test: bool) -> dict[str, dict]:
    """{stem: metadata row} for the images the folds are built from.

    Keyed by stem rather than filename because that is what pairs an image with its
    label file everywhere else in this codebase.
    """
    if not METADATA_PATH.exists():
        raise SystemExit(f"{METADATA_PATH} not found -- run dataset_prepare.py first")
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))["metadata"]
    wanted = set(SPLITS) if include_test else {"train", "valid"}
    return {Path(row["image"]).stem: row
            for row in meta.values() if row["split"] in wanted}


def source_paths(stem: str, row: dict) -> tuple[Path, Path]:
    """(image, label) for a stem, inside whichever split dataset_prepare put it in."""
    split = row["split"]
    return (DATA_DIR / split / "images" / row["image"],
            DATA_DIR / split / "labels" / f"{stem}.txt")


def build_groups(rows: dict[str, dict]) -> dict[str, list[str]]:
    """Capture sites as indivisible groups; an unlocated image is its own group.

    Same rule as stratified_split(): a site whose location never resolved would
    otherwise have every one of its images land together for no reason, so those
    stems stay free to distribute.
    """
    groups: dict[str, list[str]] = {}
    for stem in sorted(rows):
        site = rows[stem].get("location_id")
        key = f"loc:{site}" if site and site != "unknown" else f"img:{stem}"
        groups.setdefault(key, []).append(stem)
    return groups


def assign_folds(rows: dict[str, dict], k: int, seed: int,
                 weight: float) -> dict[str, int]:
    """Greedy scored assignment of groups to K folds. Returns {group key: fold}.

    The objective is dataset_prepare's, with K equal targets in place of the three
    unequal ones: each fold wants 1/K of every image stratum and 1/K of every class's
    instances, and a group goes wherever its arrival raises the blended deviation
    least. Largest group first, because a large group placed late overshoots with
    nothing left to compensate.
    """
    stratum_of = {stem: (row.get("season") or "untagged",
                         "bg" if row.get("background") else "fg")
                  for stem, row in rows.items()}
    boxes_of = {stem: class_counts(source_paths(stem, row)[1])
                for stem, row in rows.items()}

    stratum_totals = Counter(stratum_of.values())
    class_totals: Counter = Counter()
    for counts in boxes_of.values():
        class_totals.update(counts)

    groups = build_groups(rows)
    # Size first, then a seeded shuffle to break ties without letting dict order
    # decide, then the key itself -- the same three-level order stratified_split()
    # uses, so both procedures are reproducible from the seed alone.
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda key: -len(groups[key]))

    folds = list(range(k))
    share = 1.0 / k
    placed = {f: Counter() for f in folds}
    wanted = {f: Counter({s: share * n for s, n in stratum_totals.items()})
              for f in folds}
    class_placed = {f: Counter() for f in folds}
    class_wanted = {f: Counter({cid: share * n for cid, n in class_totals.items()})
                    for f in folds}

    # Divisors that put the two halves of the objective on one scale, exactly as in
    # stratified_split(): instances outnumber images several-fold, so unnormalised
    # the class term would decide every placement on its own.
    image_scale = float(max(1, len(rows)))
    class_scale = float(max(1, sum(class_totals.values())))
    weight = weight if class_totals else 0.0

    assigned: dict[str, int] = {}
    for key in order:
        members = groups[key]
        profile = Counter(stratum_of[stem] for stem in members)
        class_profile: Counter = Counter()
        for stem in members:
            class_profile.update(boxes_of.get(stem, ()))

        def cost_increase(fold: int) -> tuple[float, int]:
            delta = (1.0 - weight) * _deviation_delta(
                placed[fold], wanted[fold], profile) / image_scale
            if weight:
                delta += weight * _deviation_delta(
                    class_placed[fold], class_wanted[fold],
                    class_profile) / class_scale
            # Returning the fold index keeps ties broken by index rather than by
            # iteration order, so the assignment is stable across runs.
            return (delta, fold)

        fold = min(folds, key=cost_increase)
        assigned[key] = fold
        placed[fold].update(profile)
        class_placed[fold].update(class_profile)

    report(rows, groups, assigned, placed, class_placed,
           stratum_totals, class_totals, k)
    return assigned


def report(rows, groups, assigned, placed, class_placed,
           stratum_totals, class_totals, k: int) -> None:
    """Print what the assignment achieved, including the cells it left empty.

    An empty cell is printed rather than buried because it silently removes a term
    from any per-season or per-class average taken over the folds.
    """
    sites = sum(1 for key in groups if key.startswith("loc:"))
    print(f"{len(rows)} images, {len(groups)} groups "
          f"({sites} capture sites, {len(groups) - sites} unlocated) -> {k} folds")
    for fold in range(k):
        n = sum(len(groups[key]) for key, f in assigned.items() if f == fold)
        print(f"  fold {fold}: {n} images ({n / max(1, len(rows)):.1%})")

    empty: list[str] = []
    for stratum, total in sorted(stratum_totals.items()):
        counts = ", ".join(f"f{f}={placed[f][stratum]}" for f in range(k))
        print(f"stratum {stratum[0]}/{stratum[1]}: n={total} -> {counts}")
        empty += [f"{stratum[0]}/{stratum[1]} missing from fold {f}"
                  for f in range(k) if not placed[f][stratum]]
    for cid, total in sorted(class_totals.items()):
        counts = ", ".join(
            f"f{f}={class_placed[f][cid]} ({class_placed[f][cid] / total:.0%})"
            for f in range(k))
        print(f"class {cid}: n={total} instances -> {counts}")
        empty += [f"class {cid} missing from fold {f}"
                  for f in range(k) if not class_placed[f][cid]]
    if empty:
        print("warning: " + "; ".join(empty)
              + "\n  (those folds can report no AP for the missing key; lower K or "
                "accept the gap)")


def link(src: Path, dest: Path) -> None:
    """Relative symlink dest -> src, replacing whatever is already there.

    Relative rather than absolute so the data/ tree survives being moved or mounted
    at a different path inside a container.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or dest.exists():
        dest.unlink()
    os.symlink(os.path.relpath(src, start=dest.parent), dest)


def write_folds(rows: dict[str, dict], assigned: dict[str, int],
                groups: dict[str, list[str]], k: int, dry_run: bool) -> None:
    """Materialise fold_0..fold_{k-1}, each a train/ + val/ tree of symlinks."""
    fold_of = {stem: assigned[key] for key, members in groups.items()
               for stem in members}
    # Only the class block is inherited. The rest of data/data.yaml is the split
    # layout and the Roboflow export coordinates, both of which would be wrong here.
    classes = "\n".join(
        line for line in DATA_YAML.read_text(encoding="utf-8").splitlines()
        if line.startswith(("nc:", "names:"))) if DATA_YAML.exists() else ""

    if not dry_run and FOLDS_DIR.exists():
        shutil.rmtree(FOLDS_DIR)
    for fold in range(k):
        root = FOLDS_DIR / f"fold_{fold}"
        for stem, row in rows.items():
            # The held-out fold is this fold's val; every other fold trains it.
            part = "val" if fold_of[stem] == fold else "train"
            image, label = source_paths(stem, row)
            if dry_run:
                continue
            link(image, root / part / "images" / row["image"])
            link(label, root / part / "labels" / f"{stem}.txt")
        if dry_run:
            continue
        # Paths are relative to the yaml, matching data/data.yaml's convention, so a
        # fold directory is a drop-in --data argument for train.py.
        (root / "data.yaml").write_text(
            f"train: ../train/images\nval: ../val/images\n\n{classes}\n",
            encoding="utf-8")
    verb = "would write" if dry_run else "wrote"
    print(f"{verb} {k} folds of symlinks under {FOLDS_DIR}")


def verify_disjoint(rows: dict[str, dict], assigned: dict[str, int],
                    groups: dict[str, list[str]]) -> None:
    """Abort if a capture site reaches two folds.

    Enforced rather than assumed, and raising rather than warning: a site spanning a
    fold boundary is the exact failure the grouping exists to prevent, and a warning
    would be read past.
    """
    fold_of = {stem: assigned[key] for key, members in groups.items()
               for stem in members}
    sites: dict[str, set[int]] = {}
    for stem, row in rows.items():
        site = row.get("location_id")
        if site and site != "unknown":
            sites.setdefault(site, set()).add(fold_of[stem])
    spanning = {site: sorted(f) for site, f in sites.items() if len(f) > 1}
    if spanning:
        raise SystemExit(f"site leakage across folds: {spanning}")
    print(f"verified: {len(sites)} capture sites, none spanning a fold")


def build_composition(rows: dict[str, dict], groups: dict[str, list[str]],
                      assigned: dict[str, int], k: int, seed: int,
                      weight: float, include_test: bool) -> dict:
    """Machine-readable validation-fold composition from the assignment itself.

    This deliberately does not inspect the materialised symlink tree: the table
    and the tree are two outputs of the same verified assignment, so neither can
    silently become the other's stale source of truth.
    """
    payload = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8")) or {}
    class_names = payload.get("names", [])
    if isinstance(class_names, dict):
        class_names = [class_names[key] for key in sorted(class_names)]
    class_names = list(class_names)

    fold_of = {stem: assigned[key] for key, members in groups.items()
               for stem in members}
    fold_rows = []
    for fold in range(k):
        stems = sorted(stem for stem, value in fold_of.items() if value == fold)
        seasons = Counter(rows[stem].get("season") for stem in stems)
        known_sites = {
            rows[stem].get("location_id") for stem in stems
            if rows[stem].get("location_id") not in (None, "", "unknown")
        }
        unlocated = sum(
            rows[stem].get("location_id") in (None, "", "unknown")
            for stem in stems)
        classes: Counter = Counter()
        for stem in stems:
            classes.update(class_counts(source_paths(stem, rows[stem])[1]))
        fold_rows.append({
            "fold": fold,
            "images": len(stems),
            "groups": len(known_sites) + unlocated,
            "known_sites": len(known_sites),
            "unlocated_singletons": unlocated,
            "background_images": sum(bool(rows[stem].get("background")) for stem in stems),
            "seasons": {season: seasons[season] for season in SEASON_ORDER},
            "classes": {name: classes[index]
                        for index, name in enumerate(class_names)},
            "instances": sum(classes.values()),
        })

    all_metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))["metadata"]
    test_images = sum(row.get("split") == "test" for row in all_metadata.values())
    validation_stems = [
        {stem for stem, value in fold_of.items() if value == fold}
        for fold in range(k)
    ]
    union = set().union(*validation_stems)
    overlaps = sum(map(len, validation_stems)) - len(union)
    if union != set(rows) or overlaps:
        raise SystemExit("fold validation sets are incomplete or overlapping")

    return {
        "source": "codebase/data/metadata.json and kfold_split.py assignment",
        "algorithm": {
            "folds": k,
            "seed": seed,
            "class_balance_weight": weight,
            "site_grouped": True,
            "include_test": include_test,
        },
        "k": k,
        "folded_images": len(rows),
        "pooled_train_valid_images": sum(
            row.get("split") in {"train", "valid"}
            for row in all_metadata.values()),
        "test_images_excluded": 0 if include_test else test_images,
        "validation_sets_disjoint_and_complete": True,
        "known_sites_spanning_folds": 0,
        "folds": fold_rows,
    }


def write_composition(summary: dict) -> tuple[Path, Path]:
    """Write the K-fold composition as JSON and a paper-ready booktabs table."""
    PAPER_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    json_path = PAPER_DATASET_DIR / "table_kfold_composition.json"
    tex_path = PAPER_DATASET_DIR / "table_kfold_composition.tex"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    names = list(summary["folds"][0]["classes"]) if summary["folds"] else []
    tex = [
        "% table_kfold_composition -- generated by kfold_split.py; do not edit by hand.",
        "% Source of record: fig/dataset/table_kfold_composition.json",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"Fold & Images & Groups & Bg. & S/W/A & R/T/X & Inst. \\",
        r"\midrule",
    ]
    for row in summary["folds"]:
        seasons = "/".join(str(row["seasons"][key]) for key in SEASON_ORDER)
        classes = "/".join(str(row["classes"][key]) for key in names)
        tex.append(
            f'{row["fold"] + 1} & {row["images"]} & {row["groups"]} & '
            f'{row["background_images"]} & {seasons} & {classes} & '
            f'{row["instances"]} \\\\'
        )
    tex.extend([r"\bottomrule", r"\end{tabular}"])
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"wrote fold composition: {json_path} and {tex_path}")
    return json_path, tex_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-k", "--folds", type=int, default=DEFAULT_K,
                        help=f"number of folds (default {DEFAULT_K})")
    parser.add_argument("--seed", type=int, default=SEED,
                        help=f"tie-break seed (default {SEED})")
    parser.add_argument("--weight", type=float, default=CLASS_BALANCE_WEIGHT,
                        help="instance-balance weight w (default "
                             f"{CLASS_BALANCE_WEIGHT})")
    parser.add_argument("--include-test", action="store_true",
                        help="fold the test split in as well (default: hold it out)")
    parser.add_argument("--dry-run", action="store_true",
                        help="report the assignment without writing any links")
    parser.add_argument("--stats-only", action="store_true",
                        help="write composition JSON/TeX without rebuilding the fold symlinks")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.folds < 2:
        raise SystemExit("--folds must be at least 2")
    rows = load_rows(args.include_test)
    if not rows:
        raise SystemExit("no images to fold")
    assigned = assign_folds(rows, args.folds, args.seed, args.weight)
    groups = build_groups(rows)
    verify_disjoint(rows, assigned, groups)
    summary = build_composition(rows, groups, assigned, args.folds, args.seed,
                                args.weight, args.include_test)
    if not args.stats_only:
        write_folds(rows, assigned, groups, args.folds, args.dry_run)
    if not args.dry_run:
        write_composition(summary)


if __name__ == "__main__":
    main()
