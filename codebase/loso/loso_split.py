"""Leave-one-season-out fold trees: train on two seasons, test on the third.

WHAT THIS IS, AND HOW IT DIFFERS FROM season_split.py
-----------------------------------------------------
season_split.py slices the EXISTING val and test splits by season and season_val.py scores
one already-trained checkpoint on each slice. Every number there is a SEEN-season number:
that checkpoint trained on all three seasons, so the rows say how well it does on each
season's images, not how it would do on a season it had never seen.

This builds the other experiment. Three folds, one per season:

    data/loso/summer/   train+val = winter + autumn   test = every summer image
    data/loso/winter/   train+val = summer + autumn   test = every winter image
    data/loso/autumn/   train+val = summer + winter   test = every autumn image

Nothing is scored here either -- loso_train.py trains a model per fold -- but unlike
season_split.py this DOES move images: the train/valid/test partition is discarded and the
1416 images are regrouped by season alone. That partition exists to give one pooled model
an unbiased test set; once a fold retrains from scratch it is irrelevant, and keeping it
would waste 70% of each held-out season on a train split no LOSO model is allowed to see.

THE INVARIANT THAT MATTERS
--------------------------
The held-out season must not reach the model through ANY door, and the quiet one is
validation. Ultralytics selects best.pt on the val set, so a val slice containing held-out
season images would leak the test domain into model selection -- the exact failure this
experiment exists to detect -- while every reported number still looked clean. The val
slice is therefore carved out of the two TRAINING seasons only, with kfold_split's
site-grouped stratified assigner, and train/val/test membership is verified rather than
assumed. Violations raise; they are not warned about.

WHAT A PLAIN FOLD STILL CANNOT CLAIM
------------------------------------
13 of the 62 known capture sites were photographed in more than one season, covering 16%
of summer, 27% of winter and 35% of autumn images. For those, a LOSO fold measures "known
junction under unseen conditions", which is a weaker claim than "unseen junction, unseen
season". Each fold therefore also gets a `test_strict/` tree with those images removed, so
the paper can report the plain number and show what happens when the overlap goes.

Strict is a subset, not a better test set: it drops the sites that recur, which are exactly
the sites that were worth revisiting, and 263 summer images have no verified GPS at all, so
their disjointness is unprovable either way. Those are kept -- the codebase already treats
an unlocated image as its own group (kfold_split.build_groups) -- and counted separately in
the report, so nobody reads the strict row as stronger than it is.

WHAT IT IS COMPARED AGAINST
---------------------------
A LOSO number needs a control, and the obvious one -- season_val.py's per-season rows for
the pooled checkpoint -- is measured on different images: 120-193 per season, against the
386-610 a LOSO fold tests on. So each fold also gets a `matched/` tree holding the
held-out season's `valid`+`test` images, the subset the POOLED model never trained on
either. Score both models there and the difference is the seasonal generalisation gap on
one set of images, rather than a gap between two test sets that happens to have a sign.

Symlinks, never copies, and relative ones, exactly as kfold_split.py and season_split.py do
it: three folds over 1416 images would otherwise write three redundant copies of the
dataset.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent      # codebase/season
CODEBASE = HERE.parent                      # codebase -- where the shared modules live
# kfold_split lives in its own folder alongside this one, so both directories go on
# the path: CODEBASE for dataset_prepare/image_metadata, CODEBASE/kfold for kfold_split.
for _p in (CODEBASE, CODEBASE / 'kfold'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dataset_prepare import CLASS_BALANCE_WEIGHT, DATA_DIR, SEED, VAL_RATIO
from image_metadata import class_counts
from kfold_split import (DATA_YAML, METADATA_PATH, SEASON_ORDER, _md_table, assign_folds,
                         build_groups, link, source_paths, verify_disjoint)
from season_split import THIN_INSTANCES

LOSO_DIR = DATA_DIR / "loso"
PAPER_DATASET_DIR = CODEBASE.parent / "wacv" / "fig" / "dataset"

# The val slice is one fold of a K-way split of the two training seasons, so its share is
# 1/K. 7 gives 14.3%, the closest to the 15% VAL_RATIO the tuned hyperparameters were
# selected against -- a fold whose val set is a different size than the one `patience` and
# `lrf` were tuned for is a different recipe, not the same recipe on new data.
DEFAULT_VAL_K = 7
VAL_FOLD = 0

# The parts of a fold tree, in the order the report lists them.
PARTS = ("train", "val", "test", "test_strict", "matched")

# `matched/` is the held-out season's valid+test images -- the subset of the season that
# the POOLED tuned checkpoint never trained on either. It exists so the two models can be
# scored on one identical data.yaml: the LOSO model (never saw the season) against the
# pooled model (trained on it), same images, same settings. Scoring the LOSO model on the
# full season and quoting it against a pooled number measured on 120 images would compare
# two different test sets and call the difference generalisation.
MATCHED_SPLITS = ("valid", "test")


def load_rows() -> dict[str, dict]:
    """{stem: metadata row} for every image, whatever split it currently sits in.

    Unlike kfold_split.load_rows(), nothing is held out: LOSO's held-out unit is a season,
    and the season of an image is independent of the split it landed in.
    """
    if not METADATA_PATH.exists():
        raise SystemExit(f"{METADATA_PATH} not found -- run dataset_prepare.py first")
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))["metadata"]
    rows = {Path(row["image"]).stem: row for row in meta.values()}
    untagged = sorted(stem for stem, row in rows.items()
                      if (row.get("season") or "untagged") not in SEASON_ORDER)
    if untagged:
        # A season-blind image cannot be held out or trained on without deciding which,
        # and either choice silently biases a fold. Fix metadata.json instead.
        raise SystemExit(
            f"{len(untagged)} image(s) carry no season in metadata.json, so they belong "
            f"to no LOSO fold: {untagged[:5]}. Re-run dataset_prepare.py with the tags "
            "available, or drop them from the dataset.")
    return rows


def site_of(row: dict) -> str | None:
    """The verified capture site, or None when GPS never resolved for this image."""
    site = row.get("location_id")
    return site if site and site != "unknown" else None


def carve_val(pool: dict[str, dict], val_k: int, seed: int,
              weight: float) -> tuple[list[str], list[str], dict]:
    """Split the two training seasons into train and val stems, site-grouped.

    Delegates to kfold_split.assign_folds() rather than repeating the objective: the val
    slice wants the same properties a fold does -- capture sites indivisible, season x
    foreground/background image counts balanced, per-class instance counts balanced -- and
    a second implementation of that is a second thing to keep in step with
    dataset_prepare.stratified_split().

    Its console report is swallowed. It describes a K-way split of one fold's training
    pool, and printed three times over it reads as though LOSO had 21 folds; the numbers
    that matter are recomputed per part in compose().
    """
    with contextlib.redirect_stdout(io.StringIO()):
        assigned, diagnostics = assign_folds(pool, val_k, seed, weight)
        groups = build_groups(pool)
        # Guarantees no capture site spans the train/val boundary. Stronger than needed
        # (it checks all K parts) and free, since the assignment already exists.
        verify_disjoint(pool, assigned, groups)
    val = sorted(stem for key, members in groups.items() if assigned[key] == VAL_FOLD
                 for stem in members)
    train = sorted(set(pool) - set(val))
    return train, val, diagnostics


def strict_subset(rows: dict[str, dict], held: list[str],
                  pool: list[str]) -> tuple[list[str], list[str], int]:
    """(kept, dropped, unverifiable) -- held-out stems whose site is not in the pool.

    `dropped` is the held-out images standing at a capture site the training seasons also
    contain. `unverifiable` counts what is left with no GPS at all: those cannot be shown
    to be site-disjoint, are kept anyway, and are reported so the strict row is read for
    what it is.
    """
    pool_sites = {site_of(rows[stem]) for stem in pool} - {None}
    kept, dropped = [], []
    for stem in held:
        site = site_of(rows[stem])
        (dropped if site in pool_sites and site is not None else kept).append(stem)
    unverifiable = sum(1 for stem in kept if site_of(rows[stem]) is None)
    return kept, dropped, unverifiable


def load_class_names() -> list:
    """Class names in class-id order, from data/data.yaml -- the same read
    season_split.py does, so a report here and a report there index classes alike."""
    payload = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8")) or {}
    names = payload.get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return list(names)


def classes_block() -> str:
    """`nc:` and `names:` lifted from data/data.yaml.

    Only the class block is inherited; the rest of that file is the split layout and the
    Roboflow export coordinates, both of which would be wrong in a fold.
    """
    if not DATA_YAML.exists():
        return ""
    return "\n".join(line for line in DATA_YAML.read_text(encoding="utf-8").splitlines()
                     if line.startswith(("nc:", "names:")))


def write_fold(rows: dict[str, dict], season: str, parts: dict[str, list[str]],
               dry_run: bool) -> Path:
    """Materialise data/loso/<season>/ as five symlinked trees plus three data yamls."""
    root = LOSO_DIR / season
    if dry_run:
        return root
    for part, stems in parts.items():
        for stem in stems:
            image, label = source_paths(stem, rows[stem])
            link(image, root / part / "images" / rows[stem]["image"])
            link(label, root / part / "labels" / f"{stem}.txt")

    # `../x/images` rather than `x/images`, matching data/data.yaml and the fold trees:
    # Ultralytics resolves a `../`-prefixed path against the yaml's own directory when the
    # literal parent path does not exist (check_det_dataset), and every dataset yaml in
    # this repo is written in that dialect. One dialect, so a path that works in data/
    # works here.
    block = classes_block()
    header = (f"# loso/{season} -- generated by loso_split.py; do not edit.\n"
              f"# train+val: the other two seasons. test: all {len(parts['test'])} "
              f"{season} images, none of which any model trained here has seen.\n")
    (root / "data.yaml").write_text(
        f"{header}train: ../train/images\nval: ../val/images\ntest: ../test/images\n\n"
        f"{block}\n", encoding="utf-8")
    # Further yamls for the other two eval passes, differing only in `test:`. Separate
    # files rather than one with a swapped key, so loso_train.py picks the variant by path
    # and a run's args.yaml records which one it scored.
    (root / "data_strict.yaml").write_text(
        f"# loso/{season} (strict) -- generated by loso_split.py; do not edit.\n"
        f"# test is the {len(parts['test_strict'])} {season} images left after removing "
        f"every image at a capture site the training seasons also contain.\n"
        f"train: ../train/images\nval: ../val/images\ntest: ../test_strict/images\n\n"
        f"{block}\n", encoding="utf-8")
    (root / "data_matched.yaml").write_text(
        f"# loso/{season} (matched) -- generated by loso_split.py; do not edit.\n"
        f"# test is the {len(parts['matched'])} {season} images that sit in data/valid or "
        f"data/test, i.e. the ones the POOLED tuned checkpoint also never trained on.\n"
        f"# Score both models here and the difference is the seasonal generalisation gap,\n"
        f"# measured on one set of images rather than quoted across two.\n"
        f"train: ../train/images\nval: ../val/images\ntest: ../matched/images\n\n"
        f"{block}\n", encoding="utf-8")
    return root


def verify(rows: dict[str, dict], season: str, parts: dict[str, list[str]],
           all_stems: set[str]) -> dict:
    """Abort unless the fold holds the properties the experiment rests on.

    Raising rather than warning, for season_split.py's reason: a fold that leaks the
    held-out season produces numbers that look exactly like clean ones, and a warning in a
    3-hour sweep's log is a warning nobody reads.
    """
    train, val, test = set(parts["train"]), set(parts["val"]), set(parts["test"])
    checks: dict = {}

    expected_test = {stem for stem in all_stems if rows[stem]["season"] == season}
    if test != expected_test:
        raise SystemExit(f"{season}: test is not the whole season "
                         f"({len(test)} stems vs {len(expected_test)} tagged {season})")
    for name, part in (("train", train), ("val", val)):
        bleed = sorted(stem for stem in part if rows[stem]["season"] == season)
        if bleed:
            raise SystemExit(f"{season}: {len(bleed)} held-out image(s) reached {name} -- "
                             f"{bleed[:5]}")
    if train & val or train & test or val & test:
        raise SystemExit(f"{season}: train/val/test overlap")
    if train | val | test != all_stems:
        missing = all_stems - (train | val | test)
        raise SystemExit(f"{season}: {len(missing)} image(s) in no part -- {sorted(missing)[:5]}")

    # Site disjointness inside the fold. train/val is already guaranteed by carve_val();
    # re-checked here because that guarantee lives in another function and this is the
    # place a reader looks for it.
    sites: dict[str, set[str]] = {}
    for name, part in (("train", train), ("val", val)):
        for stem in part:
            site = site_of(rows[stem])
            if site:
                sites.setdefault(site, set()).add(name)
    spanning = sorted(site for site, names in sites.items() if len(names) > 1)
    if spanning:
        raise SystemExit(f"{season}: site leakage across train/val: {spanning}")

    for name in ("test_strict", "matched"):
        if not set(parts[name]) <= test:
            raise SystemExit(f"{season}: {name} is not a subset of test")
    off_split = sorted(stem for stem in parts["matched"]
                       if rows[stem]["split"] not in MATCHED_SPLITS)
    if off_split:
        raise SystemExit(f"{season}: matched holds {len(off_split)} image(s) from the "
                         f"pooled model's TRAIN split -- {off_split[:5]}")
    checks = {"test_is_whole_season": True, "held_out_season_absent_from_train_val": True,
              "parts_partition_dataset": True, "sites_spanning_train_val": 0,
              "known_sites_in_train_val": len(sites)}
    return checks


def part_facts(rows: dict[str, dict], stems: list[str], class_names: list) -> dict:
    """Images, backgrounds, sites and per-class instance counts for one part."""
    classes: Counter = Counter()
    for stem in stems:
        classes.update(class_counts(source_paths(stem, rows[stem])[1]))
    sites = {site_of(rows[stem]) for stem in stems} - {None}
    seasons = Counter(rows[stem]["season"] for stem in stems)
    return {"images": len(stems),
            "background_images": sum(bool(rows[stem].get("background")) for stem in stems),
            "unlocated_images": sum(1 for stem in stems if site_of(rows[stem]) is None),
            "known_sites": len(sites),
            "seasons": {s: seasons[s] for s in SEASON_ORDER if seasons[s]},
            "classes": {name: classes[i] for i, name in enumerate(class_names)},
            "instances": sum(classes.values()),
            "thin_classes": [name for i, name in enumerate(class_names)
                             if 0 < classes[i] < THIN_INSTANCES],
            "empty_classes": [name for i, name in enumerate(class_names) if not classes[i]]}


def compose(rows: dict[str, dict], folds: dict[str, dict], class_names: list,
            val_k: int, seed: int, weight: float) -> dict:
    """Machine-readable composition of all three folds, plus the pooled row."""
    out = []
    for season in SEASON_ORDER:
        fold = folds[season]
        parts = fold["parts"]
        entry = {"held_out_season": season, "directory": f"loso/{season}",
                 "data_yaml": f"loso/{season}/data.yaml",
                 "strict_data_yaml": f"loso/{season}/data_strict.yaml",
                 "train_pool_images": len(parts["train"]) + len(parts["val"]),
                 "shared_sites_with_training_seasons": fold["shared_sites"],
                 "matched_data_yaml": f"loso/{season}/data_matched.yaml",
                 "strict_dropped_images": len(fold["dropped"]),
                 "strict_unverifiable_images": fold["unverifiable"],
                 "checks": fold["checks"],
                 "parts": {part: part_facts(rows, parts[part], class_names)
                           for part in PARTS}}
        out.append(entry)
    pooled: Counter = Counter()
    for stem in rows:
        pooled.update(class_counts(source_paths(stem, rows[stem])[1]))
    return {
        "source": "codebase/data/metadata.json, regrouped by `season`",
        "design": "leave-one-season-out; the train/valid/test partition is discarded",
        "algorithm": {"val_fold_k": val_k, "val_share": round(1 / val_k, 4),
                      "seed": seed, "class_balance_weight": weight,
                      "val_source": "the two training seasons only",
                      "grouping": "capture site, indivisible; unlocated images are "
                                  "singleton groups"},
        "thin_instance_threshold": THIN_INSTANCES,
        "folds": out,
        "pooled": {"images": len(rows),
                   "classes": {n: pooled[i] for i, n in enumerate(class_names)},
                   "instances": sum(pooled.values())},
    }


def write_reports(summary: dict) -> tuple[Path, Path, Path]:
    """Composition as JSON + Markdown in the tree, and a table for the paper."""
    LOSO_DIR.mkdir(parents=True, exist_ok=True)
    json_path = LOSO_DIR / "loso_report.json"
    md_path = LOSO_DIR / "loso_report.md"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    names = list(summary["folds"][0]["parts"]["test"]["classes"])
    algo = summary["algorithm"]
    total = summary["pooled"]["images"]

    def part_row(fold, part):
        f = fold["parts"][part]
        return [f'`{part}/`', f["images"], f["instances"],
                "/".join(str(f["classes"][n]) for n in names),
                f["background_images"], f["known_sites"],
                ", ".join(f'{s} {n}' for s, n in f["seasons"].items())]

    lines = [
        "# Leave-one-season-out folds",
        "",
        "Generated by `codebase/season/loso_split.py`; do not edit by hand. Rebuild with "
        f"`python loso_split.py --val-k {algo['val_fold_k']} --seed {algo['seed']} "
        f"--weight {algo['class_balance_weight']}`.",
        "",
        "Each `<season>/` is a drop-in `--data` argument: `train/`, `val/`, `test/`, "
        "`test_strict/` and `matched/` trees of relative symlinks plus `data.yaml`, "
        "`data_strict.yaml` and `data_matched.yaml`. A fold trains on two seasons and is tested on the third, so "
        "unlike `data/season/` these are RESPLITS -- the train/valid/test partition is "
        "discarded, because a fold retrains from scratch and nothing it trains on was "
        "ever seen by the model that partition was built for.",
        "",
        "## Configuration",
        "",
        *_md_table(["Setting", "Value"], [
            ["Folds", f"{len(summary['folds'])} (one per season)"],
            ["Val slice", f"1/{algo['val_fold_k']} = {algo['val_share']:.1%} of the two "
                          "training seasons, never the held-out one"],
            ["Seed", algo["seed"]],
            ["Class-balance weight *w*", algo["class_balance_weight"]],
            ["Grouping", algo["grouping"]],
            ["Images", f"{total}, every one of them in every fold"],
        ]),
        "",
        "## Guarantees, verified at build time",
        "",
        "- The held-out season appears in **no** train or val tree. Validation is the "
        "door that matters: `best.pt` is selected on val, so a leak there would bias "
        "model selection toward the test domain while every reported number still looked "
        "clean.",
        "- `train`, `val` and `test` partition the whole dataset exactly, in every fold.",
        "- No capture site spans the train/val boundary "
        f"(`sites_spanning_train_val: {summary['folds'][0]['checks']['sites_spanning_train_val']}`).",
        "- `test_strict` and `matched` are subsets of `test`, and `matched` contains no "
        "image from the pooled model's train split.",
        "",
        "## Folds",
        "",
        *_md_table(
            ["Held out", "Test images", "Test instances", "Train pool", "Shared sites",
             "Strict test", "Dropped", "No GPS", "Matched"],
            [[f'`{f["held_out_season"]}/`', f["parts"]["test"]["images"],
              f["parts"]["test"]["instances"], f["train_pool_images"],
              f["shared_sites_with_training_seasons"],
              f["parts"]["test_strict"]["images"], f["strict_dropped_images"],
              f["strict_unverifiable_images"], f["parts"]["matched"]["images"]]
             for f in summary["folds"]]),
        "",
        "*Shared sites* are capture sites the held-out season has in common with the two "
        "training seasons; `test_strict/` is `test/` with those images removed. *No GPS* "
        "counts strict-test images whose site never resolved -- they are kept, because an "
        "unlocated image is its own group everywhere else in this codebase, but their "
        "disjointness is unproven and the strict row should not be read as if it were. "
        "*Matched* is the held-out season's `valid`+`test` images -- the ones the pooled "
        "tuned checkpoint never trained on either, so scoring both models there measures "
        "the seasonal generalisation gap on one set of images instead of quoting across "
        "two.",
        "",
        "## Parts",
        "",
    ]
    for fold in summary["folds"]:
        lines += [f"### Held out: {fold['held_out_season']}", "",
                  *_md_table(["Part", "Images", "Instances", "/".join(names),
                              "Bg.", "Sites", "Seasons"],
                             [part_row(fold, part) for part in PARTS]),
                  ""]
        thin = {part: fold["parts"][part]["thin_classes"] for part in PARTS
                if fold["parts"][part]["thin_classes"]}
        if thin:
            lines += [f"Thin (< {summary['thin_instance_threshold']} instances): "
                      + "; ".join(f"{p}: {', '.join(c)}" for p, c in thin.items()), ""]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    PAPER_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    table_path = PAPER_DATASET_DIR / "table_loso_composition.md"
    (PAPER_DATASET_DIR / "table_loso_composition.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    table = [
        "<!-- table_loso_composition -- generated by codebase/season/loso_split.py; "
        "do not edit by hand. -->",
        "<!-- Source of record: codebase/data/loso/loso_report.json -->",
        "",
        "| Held out | Train | Val | Test | Inst. | Strict |",
        "|---|---|---|---|---|---|",
    ]
    for fold in summary["folds"]:
        p = fold["parts"]
        table.append(f'| {fold["held_out_season"].capitalize()} | {p["train"]["images"]} | '
                     f'{p["val"]["images"]} | {p["test"]["images"]} | '
                     f'{p["test"]["instances"]} | {p["test_strict"]["images"]} |')
    table_path.write_text("\n".join(table) + "\n", encoding="utf-8")
    print(f"wrote {json_path}, {md_path} and {table_path}")
    return json_path, md_path, table_path


def print_folds(summary: dict) -> None:
    """The table a reader needs before trusting anything downstream of this script."""
    print(f"\n{'held out':10} {'test':>12} {'strict':>12} {'train':>8} {'val':>6} "
          f"{'shared':>7} {'matched':>8}")
    for fold in summary["folds"]:
        p = fold["parts"]
        print(f'{fold["held_out_season"]:10} '
              f'{p["test"]["images"]:5} img {p["test"]["instances"]:5} inst  '
              f'{p["test_strict"]["images"]:5} img {p["test_strict"]["instances"]:5} '
              f'inst  {p["train"]["images"]:6} {p["val"]["images"]:6} '
              f'{fold["shared_sites_with_training_seasons"]:7} '
              f'{p["matched"]["images"]:8}')
    print("\nshared  = capture sites the held-out season shares with the training seasons"
          "\nstrict  = test with those images removed"
          "\nmatched = the held-out season's valid+test images, which the pooled tuned "
          "checkpoint\n          never trained on either -- the paired comparison is "
          "measured there.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # The percentages have to be escaped: argparse runs every help string through
    # %-formatting, so a literal '%' from the f-string raises ValueError and takes --help
    # down with it. Building the text first and doubling the signs afterwards keeps the
    # formatting readable.
    _val_k_help = (f"val slice is 1/K of the training seasons (default {DEFAULT_VAL_K} = "
                   f"{1 / DEFAULT_VAL_K:.1%}, closest to the {VAL_RATIO:.0%} the pooled "
                   f"train/valid/test partition uses)").replace('%', '%%')
    parser.add_argument("--val-k", type=int, default=DEFAULT_VAL_K, help=_val_k_help)
    parser.add_argument("--seed", type=int, default=SEED,
                        help=f"tie-break seed for the val carve-out (default {SEED})")
    parser.add_argument("--weight", type=float, default=CLASS_BALANCE_WEIGHT,
                        help=f"instance-balance weight w (default {CLASS_BALANCE_WEIGHT})")
    parser.add_argument("--seasons", default=",".join(SEASON_ORDER),
                        help="comma-separated folds to build (default: all)")
    parser.add_argument("--dry-run", action="store_true",
                        help="report the folds without writing any links")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.val_k < 2:
        raise SystemExit("--val-k must be at least 2")
    seasons = [s.strip() for s in args.seasons.split(",") if s.strip()]
    unknown = [s for s in seasons if s not in SEASON_ORDER]
    if unknown:
        raise SystemExit(f"unknown season(s) {unknown}; known: {list(SEASON_ORDER)}")

    rows = load_rows()
    all_stems = set(rows)
    class_names = load_class_names()
    print(f"{len(rows)} images, {len(seasons)} LOSO fold(s): {', '.join(seasons)}")

    folds: dict[str, dict] = {}
    for season in seasons:
        held = sorted(stem for stem in rows if rows[stem]["season"] == season)
        pool = {stem: row for stem, row in rows.items() if row["season"] != season}
        train, val, diagnostics = carve_val(pool, args.val_k, args.seed, args.weight)
        kept, dropped, unverifiable = strict_subset(rows, held, list(pool))
        matched = [stem for stem in held if rows[stem]["split"] in MATCHED_SPLITS]
        parts = {"train": train, "val": val, "test": held, "test_strict": kept,
                 "matched": matched}
        checks = verify(rows, season, parts, all_stems)
        shared = len({site_of(rows[stem]) for stem in dropped} - {None})
        folds[season] = {"parts": parts, "dropped": dropped, "shared_sites": shared,
                         "unverifiable": unverifiable, "checks": checks,
                         "diagnostics": diagnostics}

    summary = compose(rows, folds, class_names, args.val_k, args.seed, args.weight)
    print_folds(summary)

    if args.dry_run:
        print("\ndry run: no links written")
        return
    # Wipe and rebuild rather than patch: a stale symlink from an earlier season
    # assignment is invisible on disk and would put held-out images in a train tree.
    if LOSO_DIR.exists() and set(seasons) == set(SEASON_ORDER):
        shutil.rmtree(LOSO_DIR)
    for season in seasons:
        root = write_fold(rows, season, folds[season]["parts"], dry_run=False)
        print(f"wrote {root}")
    write_reports(summary)


if __name__ == "__main__":
    main()
