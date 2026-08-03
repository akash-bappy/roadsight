"""Evaluate a trained detector separately on each value of an image attribute.

Aggregate mAP over a test split hides the thing the paper actually claims: that
the detector holds up across capture conditions. A single number cannot say
whether winter costs accuracy, whether low-altitude passes are harder, or whether
one intersection carries the whole score. Those attributes are not in the YOLO
labels -- they are in data/metadata.json, written by dataset_prepare.py -- so this
script joins the two and reports metrics per attribute value.

    python eval_attributes.py --weights run/baseline/yolo11s/weights/best.pt \
        --split test --by season,alt_band,location_id

For each attribute value it materialises a subset of the split as symlinks, points
a generated data.yaml at it, and lets Ultralytics compute the metrics -- so the
numbers come from exactly the same code path as a normal `model.val()` run, with
no AP implementation of its own to disagree with it.

On small splits, read the counts before the metrics. The test split is 70 images;
cut by season that is roughly 35 a side, and by location it is single digits. An AP
over four images is noise, so groups below --min-images are skipped by default and
every number reported carries its own n. To get usable per-location numbers, widen
the pool: `--split valid,test`.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from dataset_analysis import FIGURE_DIR, _apply_style, _save, load_classes_from_yaml
from image_metadata import METADATA_PATH, load_metadata

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DATA_YAML = DATA_DIR / "data.yaml"
# Subsets and Ultralytics' own run output land in the gitignored scratch area, not
# in data/ -- they are derived from it and are rebuilt on every run.
WORK_DIR = ROOT_DIR / ".draft" / "eval"

REPORT_NAME = "eval_by_attribute"
# A field with this many distinct values is a measurement, not a category. lat and
# captured_at would otherwise produce one single-image "group" per image.
MAX_GROUPS = 25
# Fields that are never groupable, whatever their cardinality. `tags` is excluded
# because it is a list -- the per-tag booleans (tag_crosswalk, ...) are the
# groupable form of the same information.
CONTINUOUS_FIELDS = {
    "stem",
    "image",
    "tags",
    "n_boxes",
    "lat",
    "lon",
    "abs_alt_m",
    "rel_alt_m",
    "gimbal_pitch_deg",
    "gimbal_yaw_deg",
    "flight_yaw_deg",
    "captured_at",
}


def group_label(field: str, value) -> str:
    """How a group prints: `tag_crosswalk=True` reads better as `crosswalk`."""
    if field.startswith("tag_"):
        name = field[len("tag_") :]
        return name if value else f"no_{name}"
    if isinstance(value, bool):
        return f"{field}" if value else f"not_{field}"
    return str(value) if value not in (None, "") else "unset"


def slug(text: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in text)


def rows_for_splits(metadata: dict[str, dict], splits: list[str]) -> list[dict]:
    """The manifest records for the requested splits, each carrying its own stem.

    The stem is the manifest's dict key rather than a field inside the record, so it
    is folded into a copy here and everything downstream can treat a row as
    self-describing.
    """
    wanted = set(splits)
    rows = [
        {"stem": stem, **record}
        for stem, record in sorted(metadata.items())
        if record["split"] in wanted
    ]
    if not rows:
        raise SystemExit(f"no images in {METADATA_PATH} for split(s) {', '.join(splits)}")
    return rows


def group_rows(rows: list[dict], field: str) -> dict[str, list[dict]]:
    if field not in rows[0]:
        raise SystemExit(
            f"no field {field!r} in {METADATA_PATH}. Available: "
            + ", ".join(sorted(set(rows[0]) - CONTINUOUS_FIELDS))
        )
    if field in CONTINUOUS_FIELDS:
        raise SystemExit(f"{field!r} is a continuous value, not a category; cannot group by it")

    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(group_label(field, row[field]), []).append(row)

    if len(groups) > MAX_GROUPS:
        raise SystemExit(
            f"{field!r} has {len(groups)} distinct values (limit {MAX_GROUPS}); "
            "it looks continuous rather than categorical"
        )
    return dict(sorted(groups.items()))


def build_subset(rows: list[dict[str, str]], dest: Path) -> int:
    """Symlink a group's images and labels into `dest`; return the instance count.

    Symlinks rather than copies: a per-location sweep would otherwise duplicate the
    split once per group for no benefit, and Ultralytics only ever reads them.
    """
    images_dir, labels_dir = dest / "images", dest / "labels"
    if dest.exists():
        shutil.rmtree(dest)
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    instances = 0
    for row in rows:
        split, stem, name = row["split"], row["stem"], row["image"]
        source_image = DATA_DIR / split / "images" / name
        source_label = DATA_DIR / split / "labels" / f"{stem}.txt"
        if not source_image.exists() or not source_label.exists():
            raise SystemExit(f"{METADATA_PATH} lists {stem} but {source_image} is missing")
        (images_dir / name).symlink_to(source_image)
        (labels_dir / f"{stem}.txt").symlink_to(source_label)
        instances += row["n_boxes"]
    return instances


def write_subset_yaml(dest: Path, class_names: list[str]) -> Path:
    """A data.yaml pointing train/val/test at the subset.

    All three keys point at the same directory and paths are absolute: Ultralytics
    resolves relative dataset paths against its own settings directory, not the
    yaml, which silently finds the wrong images.
    """
    yaml_path = dest / "data.yaml"
    names = ", ".join(f"'{name}'" for name in class_names)
    yaml_path.write_text(
        f"train: {dest / 'images'}\n"
        f"val: {dest / 'images'}\n"
        f"test: {dest / 'images'}\n"
        f"\nnc: {len(class_names)}\n"
        f"names: [{names}]\n",
        encoding="utf-8",
    )
    return yaml_path


def evaluate(model, yaml_path: Path, name: str, args) -> dict[str, float]:
    """Run Ultralytics validation over one subset and pull out the headline metrics."""
    metrics = model.val(
        data=str(yaml_path),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(WORK_DIR / "_runs"),
        name=slug(name),
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    box = metrics.box
    return {
        "map50_95": float(box.map),
        "map50": float(box.map50),
        "map75": float(box.map75),
        "precision": float(box.mp),
        "recall": float(box.mr),
        # box.maps is indexed by class id over all nc classes, unlike box.ap50 which
        # covers only the classes present in the subset.
        "ap50_95_per_class": [float(value) for value in box.maps],
    }


def run(args) -> dict:
    from ultralytics import YOLO

    metadata = load_metadata()
    if not metadata:
        raise SystemExit(
            f"{METADATA_PATH} not found. Run: python dataset_prepare.py --metadata-only"
        )

    # Already in class-id order, and the single source of the class list -- a
    # subset data.yaml that disagreed with data/data.yaml would silently remap ids.
    class_names = list(load_classes_from_yaml())
    if not class_names:
        raise SystemExit(f"no class names in {DATA_YAML}")
    rows = rows_for_splits(metadata, args.split)
    print(
        f"{len(rows)} images from split(s) {', '.join(args.split)}, "
        f"{sum(row['n_boxes'] for row in rows)} instances"
    )

    model = None if args.dry_run else YOLO(args.weights)
    results: list[dict] = []
    skipped: list[dict] = []

    # "overall" first: the ungrouped number every per-group figure is read against.
    plan: list[tuple[str, dict[str, list[dict[str, str]]]]] = [("overall", {"all": rows})]
    plan += [(column, group_rows(rows, column)) for column in args.by]

    for column, groups in plan:
        for value, group in groups.items():
            instances = sum(row["n_boxes"] for row in group)
            record = {
                "attribute": column,
                "value": value,
                "n_images": len(group),
                "n_instances": instances,
                "splits": sorted({row["split"] for row in group}),
            }

            if column != "overall" and len(group) < args.min_images:
                record["skipped"] = f"{len(group)} images < --min-images {args.min_images}"
                print(f"skip {column}={value}: {record['skipped']}")
                skipped.append(record)
                continue
            if instances == 0:
                record["skipped"] = "no annotated instances; AP is undefined"
                print(f"skip {column}={value}: {record['skipped']}")
                skipped.append(record)
                continue

            dest = WORK_DIR / slug(column) / slug(value)
            build_subset(group, dest)
            yaml_path = write_subset_yaml(dest, class_names)

            if args.dry_run:
                print(f"dry-run {column}={value}: {len(group)} images, {instances} instances")
                results.append(record)
                continue

            print(f"eval {column}={value}: {len(group)} images, {instances} instances")
            record.update(evaluate(model, yaml_path, f"{column}_{value}", args))
            results.append(record)

    return {
        "weights": args.weights,
        "splits": args.split,
        "attributes": args.by,
        "min_images": args.min_images,
        "imgsz": args.imgsz,
        "metadata": str(METADATA_PATH.relative_to(ROOT_DIR)),
        "classes": class_names,
        "results": results,
        "skipped": skipped,
    }


def write_reports(report: dict) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    classes = report["classes"]

    columns = [
        "attribute", "value", "n_images", "n_instances",
        "map50_95", "map50", "map75", "precision", "recall",
    ] + [f"ap50_95_{name}" for name in classes] + ["skipped"]

    csv_path = FIGURE_DIR / f"{REPORT_NAME}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for record in report["results"] + report["skipped"]:
            row = dict(record)
            for name, value in zip(classes, record.get("ap50_95_per_class", [])):
                row[f"ap50_95_{name}"] = f"{value:.4f}"
            for key in ("map50_95", "map50", "map75", "precision", "recall"):
                if key in row:
                    row[key] = f"{row[key]:.4f}"
            writer.writerow(row)

    json_path = FIGURE_DIR / f"{REPORT_NAME}.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Detection metrics by image attribute",
        "",
        f"Weights: `{report['weights']}`  ",
        f"Split(s): {', '.join(report['splits'])}  ",
        f"Attributes: {', '.join(report['attributes'])}  ",
        f"Metadata: `{report['metadata']}`",
        "",
        "Every row carries its own image and instance count. Groups below "
        f"`--min-images {report['min_images']}` are listed as skipped rather than "
        "reported, because AP over a handful of images is noise.",
        "",
        "| attribute | value | images | instances | mAP50-95 | mAP50 | P | R |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in report["results"]:
        if "map50_95" not in record:
            continue
        lines.append(
            f"| {record['attribute']} | {record['value']} | {record['n_images']} | "
            f"{record['n_instances']} | {record['map50_95']:.3f} | {record['map50']:.3f} | "
            f"{record['precision']:.3f} | {record['recall']:.3f} |"
        )
    if report["skipped"]:
        lines += ["", "## Skipped groups", "", "| attribute | value | images | reason |", "| --- | --- | ---: | --- |"]
        for record in report["skipped"]:
            lines.append(
                f"| {record['attribute']} | {record['value']} | {record['n_images']} | {record['skipped']} |"
            )
    (FIGURE_DIR / f"{REPORT_NAME}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"wrote {csv_path}, {json_path} and {FIGURE_DIR / (REPORT_NAME + '.md')}")


def plot(report: dict) -> None:
    """Grouped bars of mAP50-95 and mAP50 per attribute value, each labelled with n."""
    import matplotlib.pyplot as plt
    import numpy as np

    scored = [record for record in report["results"] if "map50_95" in record]
    if not scored:
        print("no scored groups; skipping figure")
        return

    _apply_style()
    labels = [f"{r['attribute']}\n{r['value']}" for r in scored]
    positions = np.arange(len(scored))
    width = 0.38

    height = max(3.2, 0.5 * len(scored))
    fig, ax = plt.subplots(figsize=(max(6.0, 1.05 * len(scored)), height))
    ax.bar(positions - width / 2, [r["map50_95"] for r in scored], width,
           label="mAP50-95", color="#3f6fb0")
    ax.bar(positions + width / 2, [r["map50"] for r in scored], width,
           label="mAP50", color="#c58a3d")

    for index, record in enumerate(scored):
        ax.annotate(
            f"n={record['n_images']}",
            (index, max(record["map50_95"], record["map50"])),
            textcoords="offset points", xytext=(0, 4),
            ha="center", fontsize=8, color="#52514e",
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("mAP")
    ax.set_title(f"Detection accuracy by image attribute ({', '.join(report['splits'])})")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, REPORT_NAME, report)
    plt.close(fig)
    print(f"wrote {FIGURE_DIR / (REPORT_NAME + '.png')}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Report detection metrics per value of an image attribute from data/metadata.json."
    )
    parser.add_argument("--weights", help="Path to the trained .pt weights (required unless --dry-run).")
    parser.add_argument(
        "--split", default="test",
        help="Comma-separated splits to evaluate over. Widen this (e.g. 'valid,test') "
             "when a per-group breakdown leaves too few images per cell (default: test).",
    )
    parser.add_argument(
        "--by", default="season",
        help="Comma-separated metadata.json fields to group by (default: season).",
    )
    parser.add_argument(
        "--min-images", type=int, default=15,
        help="Skip groups with fewer images than this; AP over a handful of images is "
             "noise (default: 15).",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Validation image size (default: 640).")
    parser.add_argument("--batch", type=int, default=16, help="Validation batch size (default: 16).")
    parser.add_argument("--device", default=None, help="Torch device passed to Ultralytics (default: auto).")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Build the subsets and report group sizes without loading a model or running validation.",
    )
    args = parser.parse_args(argv)

    args.split = [part.strip() for part in args.split.split(",") if part.strip()]
    args.by = [part.strip() for part in args.by.split(",") if part.strip()]
    if not args.dry_run and not args.weights:
        parser.error("--weights is required unless --dry-run is given")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    report = run(args)
    if args.dry_run:
        counts = Counter(record["attribute"] for record in report["results"])
        print("\ndry-run: subsets built, no model loaded")
        for attribute, count in counts.items():
            print(f"  {attribute}: {count} group(s) would be evaluated")
        print(f"  skipped: {len(report['skipped'])}")
        return
    write_reports(report)
    plot(report)


if __name__ == "__main__":
    sys.exit(main())
