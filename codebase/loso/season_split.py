"""Per-season slices of the existing val and test splits, for cross-season evaluation.

RECOVERED 2026-09-13 from d8e2329^, alongside season_val.py: the season/ -> loso/
rename deleted both instead of moving them. loso_split.py imports THIN_INSTANCES
from here, so the LOSO stage could not build its fold trees without it.

WHAT THIS IS FOR
----------------
Not training. The model is already trained -- the tuned yolo26n checkpoint from the
100-trial search -- and this answers a question a single pooled mAP cannot: does that one
number hide a season the detector is bad at?

    data/season/val/summer/     data/season/test/summer/
    data/season/val/winter/     data/season/test/winter/
    data/season/val/autumn/     data/season/test/autumn/

Each cell is a drop-in `--data` argument holding one season of one split, so season_val.py
scores the same checkpoint six times and reports the spread. Nothing is retrained and no
split boundary moves: these are slices of dataset_prepare's partition, taken along the
`season` field of metadata.json, so the union of the three val cells IS data/valid and the
union of the three test cells IS data/test. That is what makes the per-season rows
comparable to the pooled number the paper already quotes.

WHY SLICING IS SAFE HERE, WHEN A RESPLIT WOULD NOT BE
-----------------------------------------------------
kfold_split.py has to worry about capture sites spanning a boundary, because it MOVES
images between train and validation. This moves nothing. Every image stays in the split
dataset_prepare.stratified_split() assigned it to, and the model never trained on any of
them, so a site appearing in two seasons is not leakage -- it is simply a site that was
photographed twice. The only property that matters is that the slices partition each split
exactly, which is checked at build time.

WHAT THE CELLS COST YOU
-----------------------
The slices are small and unequal (val: 63/57/90, test: 63/63/103 images), so per-season mAP
carries real sampling noise and per-CLASS per-season AP carries a lot -- test/autumn holds
only 7 roundabout instances. The report prints every cell's instance count next to it and
flags the thin ones, because an AP computed over 7 instances will otherwise be read as if
it meant the same thing as one computed over 98.

Symlinks, never copies, and relative ones, exactly as kfold_split.py does it: the whole
data/ tree stays movable and the slices cost bytes rather than a duplicated dataset.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent      # codebase/loso
CODEBASE = HERE.parent                      # codebase -- where the shared modules live
# Same bootstrap as season_val.py and loso_split.py: CODEBASE for dataset_prepare and
# image_metadata, CODEBASE/kfold for kfold_split. Prepending rather than appending so a
# stray same-named module elsewhere on the path cannot shadow the project's own.
for _p in (CODEBASE, CODEBASE / 'kfold'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dataset_prepare import DATA_DIR
from image_metadata import class_counts
from kfold_split import DATA_YAML, METADATA_PATH, SEASON_ORDER, _md_table, link, source_paths

SEASON_DIR = DATA_DIR / "season"
PAPER_DATASET_DIR = Path(__file__).resolve().parents[2] / "paper-cvc" / "fig" / "dataset"
# metadata.json calls it 'valid'; the tree is named 'val' to match the Ultralytics split
# name that season_val.py passes, so the directory reads the same as the argument.
SPLIT_DIRS = {"valid": "val", "test": "test"}
# Below this many instances, a per-class AP in a cell is noise dressed as a measurement.
THIN_INSTANCES = 20


def load_rows() -> dict[str, dict]:
    """{stem: metadata row} for the val and test images only.

    Train is deliberately absent: the checkpoint was fit on those images, so a per-season
    score over them measures memorisation, not seasonal robustness.
    """
    if not METADATA_PATH.exists():
        raise SystemExit(f"{METADATA_PATH} not found -- run dataset_prepare.py first")
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))["metadata"]
    return {Path(row["image"]).stem: row
            for row in meta.values() if row["split"] in SPLIT_DIRS}


def group_cells(rows: dict[str, dict], seasons: list[str]) -> dict[tuple[str, str], list[str]]:
    """{(split, season): [stem]} -- the six cells, from the metadata alone."""
    cells: dict[tuple[str, str], list[str]] = {}
    for stem, row in sorted(rows.items()):
        season = row.get("season") or "untagged"
        if season in seasons:
            cells.setdefault((row["split"], season), []).append(stem)
    return cells


def verify(rows: dict[str, dict], cells: dict[tuple[str, str], list[str]]) -> dict:
    """Abort unless the cells partition each split exactly; return what was checked.

    The one invariant this tree has to hold. If a cell is missing images, the per-season
    rows silently stop summing to the pooled number the paper quotes, and the two tables
    disagree with no error anywhere. Raising rather than warning, for the usual reason.
    """
    checks = {}
    for split in SPLIT_DIRS:
        expected = {stem for stem, row in rows.items() if row["split"] == split}
        got: list[str] = []
        for (cell_split, _), stems in cells.items():
            if cell_split == split:
                got += stems
        missing, overlap = expected - set(got), len(got) - len(set(got))
        if missing or overlap:
            raise SystemExit(
                f"{split}: cells do not partition the split -- {len(missing)} image(s) "
                f"in no cell, {overlap} in more than one. Most likely an image with no "
                f"`season` in metadata.json: {sorted(missing)[:5]}")
        checks[split] = {"images": len(expected), "cells": sum(
            1 for cell_split, _ in cells if cell_split == split)}
    return checks


def write_cell(rows: dict[str, dict], stems: list[str], split: str, season: str,
               classes_block: str, dry_run: bool) -> Path:
    """Materialise data/season/<val|test>/<season>/ as images/ + labels/ + data.yaml."""
    root = SEASON_DIR / SPLIT_DIRS[split] / season
    if dry_run:
        return root
    for stem in stems:
        image, label = source_paths(stem, rows[stem])
        link(image, root / "images" / rows[stem]["image"])
        link(label, root / "labels" / f"{stem}.txt")
    # `train:` is a required key in every Ultralytics data yaml (check_det_dataset raises
    # without it) but is never read here -- season_val.py only ever calls val(split='val'),
    # and nothing in this tree is trained on. It points at the same images so the path
    # resolves rather than dangling.
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(
        f"# {SPLIT_DIRS[split]}/{season} -- generated by season_split.py; do not edit.\n"
        f"# {len(stems)} images sliced from data/{split} by metadata.json `season`.\n"
        f"train: images   # required by Ultralytics, never read: nothing trains here\n"
        f"val: images\n\n{classes_block}\n", encoding="utf-8")
    return root


def compose(rows: dict[str, dict], cells: dict[tuple[str, str], list[str]],
            class_names: list, checks: dict) -> dict:
    """Machine-readable composition of every cell, plus the pooled row it must sum to."""
    out = []
    for (split, season), stems in cells.items():
        classes: Counter = Counter()
        for stem in stems:
            classes.update(class_counts(source_paths(stem, rows[stem])[1]))
        sites = {rows[stem].get("location_id") for stem in stems}
        sites -= {None, "", "unknown"}
        out.append({
            "split": SPLIT_DIRS[split], "season": season,
            "directory": f"{SPLIT_DIRS[split]}/{season}",
            "images": len(stems),
            "background_images": sum(bool(rows[stem].get("background")) for stem in stems),
            "known_sites": len(sites),
            "classes": {n: classes[i] for i, n in enumerate(class_names)},
            "instances": sum(classes.values()),
            "thin_classes": [n for i, n in enumerate(class_names)
                             if 0 < classes[i] < THIN_INSTANCES],
            "empty_classes": [n for i, n in enumerate(class_names) if not classes[i]],
        })
    pooled = []
    for split in SPLIT_DIRS:
        stems = [stem for stem, row in rows.items() if row["split"] == split]
        classes: Counter = Counter()
        for stem in stems:
            classes.update(class_counts(source_paths(stem, rows[stem])[1]))
        pooled.append({"split": SPLIT_DIRS[split], "season": "all", "images": len(stems),
                       "classes": {n: classes[i] for i, n in enumerate(class_names)},
                       "instances": sum(classes.values())})
    return {"source": "codebase/data/metadata.json, sliced by `season`",
            "slices_not_resplits": True, "checks": checks,
            "thin_instance_threshold": THIN_INSTANCES,
            "cells": out, "pooled": pooled}


def write_reports(summary: dict) -> tuple[Path, Path, Path]:
    """Composition as JSON + Markdown in the tree, and a table for the paper."""
    SEASON_DIR.mkdir(parents=True, exist_ok=True)
    json_path = SEASON_DIR / "season_report.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    names = list(summary["cells"][0]["classes"]) if summary["cells"] else []
    rows = [[c["split"], c["season"], f"`{c['directory']}/`", c["images"],
             c["background_images"], c["known_sites"],
             *[c["classes"][n] for n in names], c["instances"]]
            for c in summary["cells"]]
    for p in summary["pooled"]:
        rows.append([p["split"], "**all**", "`data/data.yaml`", p["images"], "", "",
                     *[p["classes"][n] for n in names], p["instances"]])

    thin = [f"`{c['directory']}` -- {n} has "
            f"{c['classes'][n]} instance{'s' if c['classes'][n] != 1 else ''}"
            for c in summary["cells"] for n in c["thin_classes"]]
    empty = [f"`{c['directory']}` -- {n} has no instances at all"
             for c in summary["cells"] for n in c["empty_classes"]]

    lines = [
        "# Cross-season evaluation slices",
        "",
        "Generated by `codebase/loso/season_split.py`; do not edit by hand. Rebuild with "
        "`python season_split.py`.",
        "",
        "Per-season slices of the **existing** val and test splits, for evaluating an "
        "already-trained checkpoint. Nothing is retrained and no split boundary moves: "
        "the three val cells partition `data/valid` exactly and the three test cells "
        "partition `data/test` exactly, so a per-season row and the pooled row the paper "
        "quotes describe the same images. Machine-readable in "
        "[`season_report.json`](season_report.json).",
        "",
        "Score them with `python season_val.py`. Each cell is a drop-in `--data` "
        "argument; `train:` in its `data.yaml` is a required Ultralytics key that is "
        "never read.",
        "",
        "## Cells",
        "",
        *_md_table(["Split", "Season", "Directory", "Images", "Bg.", "Sites",
                    *names, "Instances"], rows),
        "",
    ]
    if thin or empty:
        lines += [
            "## Thin cells",
            "",
            f"Per-class AP over fewer than {summary['thin_instance_threshold']} instances "
            "is dominated by sampling noise. These cells are reported by `season_val.py` "
            "but should not carry a claim on their own:",
            "",
            *[f"- {t}" for t in empty + thin],
            "",
            "The per-season **mean** over all classes is on firmer ground -- every cell "
            "has at least 90 instances -- but the slices are still 57-103 images, so "
            "treat small season-to-season gaps as ties.",
            "",
        ]
    md_path = SEASON_DIR / "season_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    header = ["Split", "Season", "Images", "Bg.", "Sites"] + names
    table = ["<!-- table_season_slices -- generated by season_split.py; "
             "do not edit by hand. -->",
             "<!-- Source of record: fig/dataset/table_season_slices.json -->",
             "",
             "| " + " | ".join(header) + " |",
             "|" + "---|" * len(header)]
    for c in summary["cells"]:
        table.append(f"| {c['split']} | {c['season']} | {c['images']} | "
                     f"{c['background_images']} | {c['known_sites']} | "
                     + " | ".join(str(c["classes"][n]) for n in names) + " |")
    PAPER_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    table_path = PAPER_DATASET_DIR / "table_season_slices.md"
    table_path.write_text("\n".join(table) + "\n", encoding="utf-8")
    (PAPER_DATASET_DIR / "table_season_slices.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {md_path}, {json_path} and {table_path}")
    return md_path, json_path, table_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seasons", default=",".join(SEASON_ORDER),
                        help=f"seasons to slice (default {','.join(SEASON_ORDER)})")
    parser.add_argument("--dry-run", action="store_true",
                        help="report the slices without writing any links")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seasons = [s.strip() for s in args.seasons.split(",") if s.strip()]

    rows = load_rows()
    if not rows:
        raise SystemExit(f"no val/test images in {METADATA_PATH}")
    cells = group_cells(rows, seasons)
    checks = verify(rows, cells)

    payload = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8")) or {}
    class_names = payload.get("names", [])
    if isinstance(class_names, dict):
        class_names = [class_names[k] for k in sorted(class_names)]
    classes_block = "\n".join(
        line for line in DATA_YAML.read_text(encoding="utf-8").splitlines()
        if line.startswith(("nc:", "names:")))

    print(f"{len(rows)} val+test images -> {len(cells)} cells")
    counts = ", ".join(f"{k}={v['images']}" for k, v in checks.items())
    print(f"  partition check: {counts}")

    if not args.dry_run and SEASON_DIR.exists():
        shutil.rmtree(SEASON_DIR)
    for (split, season), stems in sorted(cells.items()):
        root = write_cell(rows, stems, split, season, classes_block, args.dry_run)
        print(f"  {SPLIT_DIRS[split]}/{season:<8} {len(stems):>4} images -> {root}")

    summary = compose(rows, cells, list(class_names), checks)
    if args.dry_run:
        print("dry run: no links written")
        return
    write_reports(summary)
    print(f"wrote {len(cells)} evaluation slices under {SEASON_DIR}")


if __name__ == "__main__":
    main()
