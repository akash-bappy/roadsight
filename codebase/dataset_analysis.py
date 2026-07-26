#!/usr/bin/env python3
"""
Comprehensive Dataset Analysis Script (object detection)

Builds a fully structured statistical analysis of the YOLO object-detection
dataset — schema, instances, split distribution, image properties, bounding-box
geometry and annotation validity — and writes it as a readable Markdown report
plus a machine-readable JSON one. It also renders publication-quality figures,
each as a PNG accompanied by a JSON file holding the exact data that figure
plots. The Markdown report indexes every artefact by relative path, both from
itself (so images render inline) and from the paper root (for \\includegraphics).
Annotation problems additionally get a standalone, untruncated fix list —
``annotation_issue_report.json`` and ``.csv``, one row per offending label row.
Everything lands in ``paper/fig/dataset/``.

The self-contained HTML dashboard is opt-in via ``--html``: it base64-inlines
every figure, so it weighs ~10 MB and does not belong in a git repo by default.

Labels are YOLO bounding boxes (``class cx cy w h``, normalized). Polygon rows
(``class x1 y1 x2 y2 ... xn yn``) are not expected here, but if one appears it is
still parsed — its bounding box is taken from the polygon extent — and reported
as a ``polygon_row`` validation issue so the mismatch is visible rather than
silently averaged in. Geometry is reported in pixels as well as normalized units,
since normalized width and height are not comparable across axes on non-square
frames.

Coverage relative to NVIDIA TAO's Data Analytics module (analyze/validate):
  * object count, bounding-box area, image size, invalid-coordinate report and
    images-with-annotations are all produced here;
  * occlusion and truncation are KITTI-only fields that do not exist in YOLO
    labels, so they cannot be computed;
  * the kpi_analyze precision-recall curve needs model inference and belongs with
    the training pipeline (``train.py`` / Ultralytics ``val``), not a dataset
    analyser.
"""

import os
import csv
import json
import argparse
import datetime as dt
import yaml
import numpy as np
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
# Every generated artefact — figures, their companion JSON, and the JSON/HTML
# reports — goes here, so data/ holds only the dataset itself. `paper` is a
# relative symlink to the paper repo, so figures land where LaTeX picks them up.
OUTPUT_DIR = ROOT_DIR.parent / "paper" / "fig" / "dataset"
FIGURE_DIR = OUTPUT_DIR

SPLIT_ALIASES = {
    "train": ("train",),
    "val": ("valid", "val"),
    "valid": ("valid", "val"),
    "test": ("test",),
}

SPLITS = ["train", "valid", "test"]
IMAGE_EXTS = (".jpg", ".jpeg", ".png")

# Reported in the dataset summary; keep in sync with imgsz in train.py.
TRAINING_RESOLUTION = "640 x 640 pixels (resized)"

# Cap on how many offending files are named per validation issue type.
MAX_ISSUE_EXAMPLES = 10
# Cap on the per-row fix list inlined into the Markdown report; the JSON/CSV
# issue reports are always complete.
MAX_MD_ISSUE_ROWS = 200

# COCO's small/medium/large thresholds expressed as a fraction of the frame area
# (32^2 and 96^2 px on a 640x480 image), so they stay meaningful at any resolution.
SIZE_CATEGORY_THRESHOLDS = (1024 / 307200, 9216 / 307200)
SIZE_CATEGORIES = ["small", "medium", "large"]


def resolve_split_dir(split_name):
    for candidate in SPLIT_ALIASES.get(split_name, (split_name,)):
        candidate_dir = DATA_DIR / candidate
        if candidate_dir.exists():
            return candidate_dir
    return DATA_DIR / split_name


def load_classes_from_yaml():
    """Load class names from data.yaml."""
    yaml_file = DATA_DIR / "data.yaml"
    if yaml_file.exists():
        with open(yaml_file, "r") as f:
            data = yaml.safe_load(f)
            if data and "names" in data:
                return data["names"]
    return []


TRAIN_DIR = resolve_split_dir("train")
VAL_DIR = resolve_split_dir("valid")
TEST_DIR = resolve_split_dir("test")

# Class names and a fixed, CVD-safe categorical palette (visual reference
# palette slots 1-5, in fixed class-id order — never cycled/re-assigned).
CLASS_NAMES = load_classes_from_yaml()
CLASS_PALETTE = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7"]
SPLIT_PALETTE = {"train": "#2a78d6", "valid": "#1baf7a", "test": "#eda100"}


def class_name(class_id):
    if 0 <= class_id < len(CLASS_NAMES):
        return CLASS_NAMES[class_id]
    return f"class_{class_id}"


def class_color(class_id):
    return CLASS_PALETTE[class_id % len(CLASS_PALETTE)]


# ===== FILE HELPERS =====

def list_images(split):
    d = resolve_split_dir(split) / "images"
    if not d.exists():
        return []
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def source_image_name(split, stem):
    """Image filename for a label stem, so issues can be traced back to Roboflow."""
    images_dir = resolve_split_dir(split) / "images"
    for ext in IMAGE_EXTS:
        if (images_dir / f"{stem}{ext}").exists():
            return f"{stem}{ext}"
    return stem


def list_labels(split):
    d = resolve_split_dir(split) / "labels"
    if not d.exists():
        return []
    return sorted(d.rglob("*.txt"))


# ===== ANNOTATION PARSING =====

@dataclass
class Instance:
    """One annotated object: a YOLO bounding box in normalized coordinates."""

    split: str
    stem: str
    class_id: int
    cx: float
    cy: float
    w: float
    h: float

    @property
    def bbox_area(self):
        return self.w * self.h


def parse_label_file(path, split):
    """Parse one YOLO label file into instances plus any per-row issues found.

    Exactly 4 coordinates is a bounding box — the expected form. An even
    coordinate count >= 6 is a polygon: it does not belong in a detection
    dataset, so it is reduced to its extent box and flagged; anything else is
    malformed.

    Issues come back as ``(issue_type, lineno, detail)`` so the caller can emit
    a per-row fix list, not just aggregate counts.
    """
    instances, issues = [], []
    seen_rows = set()
    stem = path.stem

    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        try:
            class_id = int(float(parts[0]))
        except ValueError:
            issues.append(("malformed_row", lineno, "unparsable class id"))
            continue

        try:
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            issues.append(("malformed_row", lineno, "non-numeric coordinate"))
            continue

        if line in seen_rows:
            issues.append(("duplicate_row", lineno, ""))
        seen_rows.add(line)

        if not 0 <= class_id < len(CLASS_NAMES):
            issues.append(("class_id_out_of_range", lineno, f"class {class_id}"))

        n = len(coords)
        if n == 4:
            cx, cy, w, h = coords
        elif n >= 6 and n % 2 == 0:
            # Not expected in a detection dataset: keep the extent box so the
            # instance still counts, but surface the row.
            issues.append(("polygon_row", lineno, f"{n // 2} vertices"))
            xs = np.array(coords[0::2], dtype=float)
            ys = np.array(coords[1::2], dtype=float)
            x0, x1 = float(xs.min()), float(xs.max())
            y0, y1 = float(ys.min()), float(ys.max())
            cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        else:
            issues.append(("malformed_row", lineno, f"{n} coordinate(s)"))
            continue

        inst = Instance(split=split, stem=stem, class_id=class_id,
                        cx=cx, cy=cy, w=w, h=h)
        x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        if min(x0, y0) < 0 or max(x1, y1) > 1:
            # Record how far outside the frame it lands: a rounding artefact
            # (~1e-3) and a genuinely mis-drawn box need different fixes.
            over = max(-min(x0, y0, 0.0), max(x1, y1, 1.0) - 1.0)
            issues.append(("coord_out_of_range", lineno,
                           f"overflow {over:.2e} "
                           f"(x=[{x0:.6f},{x1:.6f}] y=[{y0:.6f},{y1:.6f}])"))

        if inst.w <= 0 or inst.h <= 0:
            issues.append(("degenerate_extent", lineno, f"w={inst.w:.6g} h={inst.h:.6g}"))
        instances.append(inst)

    return instances, issues


# ===== IMAGE PROPERTIES =====

def analyze_image_properties():
    """Probe every image for real pixel size, mode, format and file size.

    Only the header is decoded (PIL is lazy), so this stays cheap.
    """
    from PIL import Image

    by_image = {}
    widths, heights, sizes_kb = [], [], []
    resolutions, modes, formats = Counter(), Counter(), Counter()

    for split in SPLITS:
        for path in list_images(split):
            size_kb = path.stat().st_size / 1024
            try:
                with Image.open(path) as im:
                    w, h = im.size
                    mode, fmt = im.mode, im.format
            except OSError:
                by_image[f"{split}/{path.stem}"] = None
                continue
            by_image[f"{split}/{path.stem}"] = {
                "width": w, "height": h, "mode": mode,
                "format": fmt, "size_kb": size_kb,
            }
            widths.append(w)
            heights.append(h)
            sizes_kb.append(size_kb)
            resolutions[f"{w}x{h}"] += 1
            modes[mode] += 1
            formats[fmt or "unknown"] += 1

    return {
        "by_image": by_image,
        "widths": widths,
        "heights": heights,
        "sizes_kb": sizes_kb,
        "resolutions": dict(resolutions.most_common()),
        "modes": dict(modes.most_common()),
        "formats": dict(formats.most_common()),
        "total_files": len(widths),
    }


def _aspect_label(w, h):
    """Human-readable aspect ratio, e.g. '8:1 (8.00:1)'."""
    if not h:
        return "unknown"
    g = np.gcd(int(w), int(h))
    return f"{int(w) // g}:{int(h) // g} ({w / h:.2f}:1)"


def _mode_color_space(mode):
    return {
        "I;16": "16-bit grayscale (single channel)",
        "I": "32-bit integer grayscale",
        "L": "8-bit grayscale",
        "RGB": "RGB",
        "RGBA": "RGBA",
    }.get(mode, mode)


# ===== STATS =====

def calc_stats(data):
    """Basic descriptive statistics for a list of values."""
    data = [v for v in data if v is not None]
    if not data:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "median": 0.0}
    return {
        "mean": float(np.mean(data)),
        "std": float(np.std(data)),
        "min": float(np.min(data)),
        "max": float(np.max(data)),
        "median": float(np.median(data)),
    }


def size_category(area_fraction):
    small, medium = SIZE_CATEGORY_THRESHOLDS
    if area_fraction < small:
        return "small"
    if area_fraction < medium:
        return "medium"
    return "large"


# ===== VALIDATION =====

@dataclass
class Validation:
    counts: Counter = field(default_factory=Counter)
    by_split: dict = field(default_factory=lambda: defaultdict(Counter))
    examples: dict = field(default_factory=lambda: defaultdict(list))
    # Every issue, untruncated — `examples` stays capped for the summary views,
    # this is what the standalone issue report is written from.
    log: list = field(default_factory=list)

    def add(self, issue_type, split, file, line=None, detail=""):
        self.counts[issue_type] += 1
        self.by_split[issue_type][split] += 1
        where = f"{file} (line {line})" if line is not None else str(file)
        if detail:
            where = f"{where}: {detail}" if line is None else f"{file} (line {line}: {detail})"
        if len(self.examples[issue_type]) < MAX_ISSUE_EXAMPLES:
            self.examples[issue_type].append(where)
        self.log.append({
            "issue": issue_type,
            "description": ISSUE_DESCRIPTIONS.get(issue_type, issue_type),
            "split": split,
            # Roboflow indexes by source image name, not by label file — this is
            # what you search for in the app to fix the annotation upstream.
            "image": source_image_name(split, Path(file).stem),
            "file": str(file),
            "line": line,
            "detail": detail,
        })

    def to_dict(self):
        return {
            "total_issues": int(sum(self.counts.values())),
            "clean": not self.counts,
            "issues": {
                issue: {
                    "count": int(count),
                    "by_split": {s: int(n) for s, n in self.by_split[issue].items()},
                    "examples": self.examples[issue],
                    "truncated": count > len(self.examples[issue]),
                }
                for issue, count in self.counts.most_common()
            },
        }

    def sorted_log(self):
        """Full issue list, grouped by issue type then file/line for fixing."""
        order = {issue: i for i, (issue, _) in enumerate(self.counts.most_common())}
        return sorted(self.log, key=lambda r: (order.get(r["issue"], 99),
                                               r["split"], r["file"], r["line"] or 0))


ISSUE_DESCRIPTIONS = {
    "polygon_row": "Polygon row in a detection dataset (reduced to its extent box)",
    "malformed_row": "Malformed row (bad coordinate count or non-numeric value)",
    "coord_out_of_range": "Coordinate outside the normalized [0, 1] range",
    "degenerate_extent": "Zero or negative box extent",
    "subpixel_instance": "Instance smaller than one pixel in width or height",
    "class_id_out_of_range": "Class id not present in data.yaml",
    "duplicate_row": "Exact duplicate annotation row in the same file",
    "image_without_label": "Image with no label file",
    "label_without_image": "Label file with no matching image",
}


# ===== REPORT ASSEMBLY =====

def build_report():
    """Run the full analysis and return (report_dict, raw_arrays)."""
    class_ids_sorted = sorted(range(len(CLASS_NAMES)))
    image_props = analyze_image_properties()
    validation = Validation()

    # --- Parse every label file, collecting instances and validity issues ---
    instances_by_split = {}
    label_stems = {}
    for split in SPLITS:
        found = []
        stems = set()
        for path in list_labels(split):
            stems.add(path.stem)
            parsed, issues = parse_label_file(path, split)
            found.extend(parsed)
            rel = path.relative_to(DATA_DIR)
            for issue_type, lineno, detail in issues:
                validation.add(issue_type, split, rel, lineno, detail)
        instances_by_split[split] = found
        label_stems[split] = stems

    # --- Pair images with labels; flag orphans on both sides ---
    split_stats = {}
    for split in SPLITS:
        images = list_images(split)
        image_stems = {p.stem for p in images}
        annotated = 0
        for path in images:
            label_path = resolve_split_dir(split) / "labels" / f"{path.stem}.txt"
            if label_path.exists() and label_path.stat().st_size > 0:
                annotated += 1
            elif not label_path.exists():
                validation.add("image_without_label", split,
                               path.relative_to(DATA_DIR))
        for stem in sorted(label_stems[split] - image_stems):
            validation.add("label_without_image", split, f"{split}/labels/{stem}.txt")
        split_stats[split] = {
            "images": len(images),
            "labels": len(label_stems[split]),
            "annotated": annotated,
            "unannotated": len(images) - annotated,
        }

    # --- Attach pixel geometry to every instance ---
    raw = {k: [] for k in (
        "widths", "heights", "areas", "aspect_ratios", "widths_px", "heights_px",
        "bbox_areas_px", "aspect_px", "x_centers", "y_centers", "class_ids",
        "size_categories", "objects_per_image")}
    default_w = int(np.median(image_props["widths"])) if image_props["widths"] else 1
    default_h = int(np.median(image_props["heights"])) if image_props["heights"] else 1

    per_split_instances = {}
    for split in SPLITS:
        for inst in instances_by_split[split]:
            meta = image_props["by_image"].get(f"{split}/{inst.stem}")
            img_w = meta["width"] if meta else default_w
            img_h = meta["height"] if meta else default_h
            w_px, h_px = inst.w * img_w, inst.h * img_h
            if 0 < w_px < 1 or 0 < h_px < 1:
                validation.add("subpixel_instance", split,
                               f"{split}/labels/{inst.stem}.txt",
                               detail=f"{w_px:.3f}x{h_px:.3f} px")
            raw["widths"].append(inst.w)
            raw["heights"].append(inst.h)
            raw["areas"].append(inst.bbox_area)
            raw["aspect_ratios"].append(inst.w / inst.h if inst.h > 0 else 0.0)
            raw["widths_px"].append(w_px)
            raw["heights_px"].append(h_px)
            raw["bbox_areas_px"].append(w_px * h_px)
            raw["aspect_px"].append(w_px / h_px if h_px > 0 else 0.0)
            raw["x_centers"].append(inst.cx)
            raw["y_centers"].append(inst.cy)
            raw["class_ids"].append(inst.class_id)
            raw["size_categories"].append(size_category(inst.bbox_area))
        per_split_instances[split] = instances_by_split[split]

    # --- Per-image structure: density and class co-occurrence ---
    cooccurrence = Counter()
    for split in SPLITS:
        per_image = defaultdict(list)
        for inst in instances_by_split[split]:
            per_image[inst.stem].append(inst.class_id)
        for classes in per_image.values():
            raw["objects_per_image"].append(len(classes))
            present = sorted(set(classes))
            for i, a in enumerate(present):
                for b in present[i:]:
                    cooccurrence[f"{a},{b}"] += 1
    raw["cooccurrence"] = dict(cooccurrence)

    # --- Instance counts per class ---
    counts_by_split = {
        split: Counter(inst.class_id for inst in instances_by_split[split])
        for split in SPLITS
    }
    instances_per_split = {
        split: {cid: int(counts_by_split[split][cid]) for cid in class_ids_sorted}
        for split in SPLITS
    }
    overall_instances = {
        cid: sum(instances_per_split[s][cid] for s in SPLITS) for cid in class_ids_sorted
    }
    total_instances = sum(overall_instances.values())
    all_instances = [i for s in SPLITS for i in instances_by_split[s]]

    total_images = sum(s["images"] for s in split_stats.values())
    total_annotated = sum(s["annotated"] for s in split_stats.values())

    def pct(n, d):
        return round(n / d * 100, 2) if d else 0.0

    # --- Image properties block ---
    res_top = next(iter(image_props["resolutions"]), "unknown")
    mode_top = next(iter(image_props["modes"]), "unknown")
    fmt_top = next(iter(image_props["formats"]), "unknown")
    if image_props["widths"]:
        common_w, common_h = (int(v) for v in res_top.split("x"))
    else:
        common_w = common_h = 0

    bbox_summary = {
        "total_instances": len(all_instances),
        "width": calc_stats(raw["widths"]),
        "height": calc_stats(raw["heights"]),
        "area": calc_stats(raw["areas"]),
        "aspect_ratio": calc_stats(raw["aspect_ratios"]),
        "width_px": calc_stats(raw["widths_px"]),
        "height_px": calc_stats(raw["heights_px"]),
        "area_px": calc_stats(raw["bbox_areas_px"]),
        "aspect_px": calc_stats(raw["aspect_px"]),
        "objects_per_image": calc_stats(raw["objects_per_image"]),
        "per_split": {
            split: {
                "total_instances": len(instances_by_split[split]),
                "class_counts": instances_per_split[split],
                "width_px": calc_stats([i.w * common_w for i in instances_by_split[split]]),
                "height_px": calc_stats([i.h * common_h for i in instances_by_split[split]]),
            }
            for split in SPLITS
        },
    }

    # --- Per-class bounding-box geometry ---
    cls_arr = np.array(raw["class_ids"]) if raw["class_ids"] else np.array([], dtype=int)
    size_cat_arr = np.array(raw["size_categories"]) if raw["size_categories"] else np.array([], dtype=object)

    def class_mask(cid):
        if cls_arr.size == 0:
            return np.zeros(0, dtype=bool)
        return cls_arr == cid

    def sel(key, mask):
        vals = [v for v, keep in zip(raw[key], mask) if keep]
        return [v for v in vals if v is not None]

    geometry = {
        "size_category_thresholds": {
            "small": f"< {SIZE_CATEGORY_THRESHOLDS[0] * 100:.2f}% of frame area",
            "medium": f"{SIZE_CATEGORY_THRESHOLDS[0] * 100:.2f}–{SIZE_CATEGORY_THRESHOLDS[1] * 100:.2f}% of frame area",
            "large": f">= {SIZE_CATEGORY_THRESHOLDS[1] * 100:.2f}% of frame area",
        },
        "per_class": {
            class_name(cid): {
                "instances": int(overall_instances[cid]),
                # Normalized stats feed the paper table; pixel stats the figures.
                "width": calc_stats(sel("widths", class_mask(cid))),
                "height": calc_stats(sel("heights", class_mask(cid))),
                "area": calc_stats(sel("areas", class_mask(cid))),
                "aspect": calc_stats(sel("aspect_ratios", class_mask(cid))),
                "width_px": calc_stats(sel("widths_px", class_mask(cid))),
                "height_px": calc_stats(sel("heights_px", class_mask(cid))),
                "area_px": calc_stats(sel("bbox_areas_px", class_mask(cid))),
                "aspect_px": calc_stats(sel("aspect_px", class_mask(cid))),
                "size_categories": {
                    cat: int(np.count_nonzero(class_mask(cid) & (size_cat_arr == cat)))
                    for cat in SIZE_CATEGORIES
                },
            }
            for cid in class_ids_sorted
        },
    }

    report = {
        "dataset_overview": {
            "total_images": total_images,
            "total_annotations": total_instances,
            "images_with_annotations": total_annotated,
            "background_images": total_images - total_annotated,
            "num_classes": len(CLASS_NAMES),
            "class_names": CLASS_NAMES,
            "image_format": fmt_top,
            "annotation_format": "YOLO object detection (normalized bounding boxes)",
            "original_resolution": f"{common_w} x {common_h} pixels" if common_w else "unknown",
            "training_resolution": TRAINING_RESOLUTION,
            "aspect_ratio": _aspect_label(common_w, common_h) if common_w else "unknown",
            "color_space": _mode_color_space(mode_top),
            "dataset_type": "Object Detection",
            "file_size_kb": {
                "min": round(float(np.min(image_props["sizes_kb"])), 1) if image_props["sizes_kb"] else 0.0,
                "max": round(float(np.max(image_props["sizes_kb"])), 1) if image_props["sizes_kb"] else 0.0,
                "avg": round(float(np.mean(image_props["sizes_kb"])), 1) if image_props["sizes_kb"] else 0.0,
                "median": round(float(np.median(image_props["sizes_kb"])), 1) if image_props["sizes_kb"] else 0.0,
                "total_files": image_props["total_files"],
            },
        },
        "image_properties": {
            "resolutions": image_props["resolutions"],
            "modes": image_props["modes"],
            "formats": image_props["formats"],
            "width": calc_stats(image_props["widths"]),
            "height": calc_stats(image_props["heights"]),
            "total_files": image_props["total_files"],
        },
        "splits": {
            split: {
                **split_stats[split],
                "instances": instances_per_split[split],
                "total_instances": sum(instances_per_split[split].values()),
                "image_pct": pct(split_stats[split]["images"], total_images),
                "instance_pct": pct(sum(instances_per_split[split].values()), total_instances),
            }
            for split in SPLITS
        },
        "class_distribution": {
            class_name(cid): {
                "class_id": cid,
                "count": overall_instances[cid],
                "pct": pct(overall_instances[cid], total_instances),
                "color": class_color(cid),
            }
            for cid in class_ids_sorted
        },
        "bounding_boxes": bbox_summary,
        "class_geometry": geometry,
        "validation": validation.to_dict(),
    }
    raw["image_props"] = image_props
    raw["validation_log"] = validation.sorted_log()
    return report, raw


# ===== JSON OUTPUT =====

def write_issue_report(report, raw):
    """Write the full annotation-issue list as JSON + CSV.

    The summary in dataset_analysis_report.json caps examples at
    MAX_ISSUE_EXAMPLES per type; this is every offending row, so it can be
    worked through as a fix list or diffed between dataset revisions.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log = raw["validation_log"]
    val = report["validation"]

    json_path = OUTPUT_DIR / "annotation_issue_report.json"
    with open(json_path, "w") as f:
        json.dump({
            "generated": dt.datetime.now().isoformat(timespec="seconds"),
            "dataset_dir": str(DATA_DIR),
            "total_issues": val["total_issues"],
            "clean": val["clean"],
            "counts_by_type": {k: v["count"] for k, v in val["issues"].items()},
            "descriptions": {k: ISSUE_DESCRIPTIONS.get(k, k) for k in val["issues"]},
            "issues": log,
        }, f, indent=2)

    csv_path = OUTPUT_DIR / "annotation_issue_report.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["issue", "description", "split", "image", "file",
                         "line", "detail"])
        for r in log:
            writer.writerow([r["issue"], r["description"], r["split"],
                             r["image"], r["file"],
                             r["line"] if r["line"] is not None else "",
                             r["detail"]])
    return json_path, csv_path


def write_json_report(report):
    output_file = OUTPUT_DIR / "dataset_analysis_report.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(report, f, indent=2)
    return output_file


# ===== FIGURES =====

def _apply_style():
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb",
        "savefig.facecolor": "#fcfcfb",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 11,
        "text.color": "#0b0b0b",
        "axes.edgecolor": "#c3c2b7",
        "axes.labelcolor": "#52514e",
        "axes.titlecolor": "#0b0b0b",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": "#e1e0d9",
        "grid.linewidth": 0.8,
        "xtick.color": "#898781",
        "ytick.color": "#898781",
        "xtick.labelcolor": "#52514e",
        "ytick.labelcolor": "#52514e",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _save(fig, name, data):
    """Save a figure as PNG plus a companion JSON of the plotted data."""
    png_path = FIGURE_DIR / f"{name}.png"
    json_path = FIGURE_DIR / f"{name}.json"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)
    return png_path


def _style_boxplot(bp, colors):
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor("#fcfcfb")
    for element in ("whiskers", "caps"):
        for line in bp[element]:
            line.set_color("#898781")
    for line in bp["medians"]:
        line.set_color("#0b0b0b")
        line.set_linewidth(1.5)


def generate_figures(report, raw):
    """Render all figures + companion JSON into paper/fig/dataset/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()

    blue_ramp = LinearSegmentedColormap.from_list(
        "viz_blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#184f95", "#0d366b"])

    cd = report["class_distribution"]
    names = list(cd.keys())
    counts = [cd[n]["count"] for n in names]
    colors = [cd[n]["color"] for n in names]
    figures = []

    cls_arr = np.array(raw["class_ids"])
    present_ids = sorted(set(raw["class_ids"]))

    def values_for(key, cid):
        m = cls_arr == cid
        return np.array([v for v, keep in zip(raw[key], m) if keep and v is not None],
                        dtype=float)

    # 1. Overall class distribution (magnitude -> single-hue, sorted desc, direct labels)
    order = np.argsort(counts)[::-1]
    o_names = [names[i] for i in order]
    o_counts = [counts[i] for i in order]
    o_colors = [colors[i] for i in order]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(o_names[::-1], o_counts[::-1], color=o_colors[::-1], height=0.62)
    ax.set_xlabel("Instances")
    ax.set_title("Class distribution (all splits)")
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    total = sum(counts)
    for b, c in zip(bars, o_counts[::-1]):
        ax.text(b.get_width() + total * 0.01, b.get_y() + b.get_height() / 2,
                f"{c}  ({c/total*100:.1f}%)", va="center", ha="left",
                color="#52514e", fontsize=10)
    ax.set_xlim(0, max(counts) * 1.18)
    figures.append(_save(fig, "class_distribution_overall",
                         {"chart": "horizontal_bar", "measure": "instances",
                          "classes": o_names, "counts": o_counts, "total": total}))
    plt.close(fig)

    # 2. Class distribution by split (grouped bars; series = split)
    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.8))
    by_split_data = {}
    for i, split in enumerate(SPLITS):
        vals = [report["splits"][split]["instances"][cd[n]["class_id"]] for n in names]
        by_split_data[split] = vals
        ax.bar(x + (i - 1) * w, vals, w, label=split, color=SPLIT_PALETTE[split])
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Instances")
    ax.set_title("Class distribution by split")
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    ax.legend(frameon=False, title="Split")
    figures.append(_save(fig, "class_distribution_by_split",
                         {"chart": "grouped_bar", "measure": "instances",
                          "classes": names, "series": by_split_data}))
    plt.close(fig)

    # 3. Split distribution — images vs instances share per split
    img_counts = [report["splits"][s]["images"] for s in SPLITS]
    inst_counts = [report["splits"][s]["total_instances"] for s in SPLITS]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, vals, title in ((axes[0], img_counts, "Images"), (axes[1], inst_counts, "Instances")):
        b = ax.bar(SPLITS, vals, color=[SPLIT_PALETTE[s] for s in SPLITS], width=0.6)
        ax.set_title(title)
        ax.yaxis.grid(True)
        ax.xaxis.grid(False)
        tot = sum(vals)
        for bar, v in zip(b, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + tot * 0.01,
                    f"{v}\n{v/tot*100:.1f}%", ha="center", va="bottom",
                    color="#52514e", fontsize=9)
        ax.set_ylim(0, max(vals) * 1.18)
    fig.suptitle("Train / validation / test split", fontsize=13, fontweight="bold", color="#0b0b0b")
    figures.append(_save(fig, "split_distribution",
                         {"chart": "bar", "splits": SPLITS,
                          "images": img_counts, "instances": inst_counts}))
    plt.close(fig)

    # 4. Annotation coverage (stacked: annotated vs background per split)
    annotated = [report["splits"][s]["annotated"] for s in SPLITS]
    background = [report["splits"][s]["unannotated"] for s in SPLITS]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.bar(SPLITS, annotated, color="#2a78d6", label="Annotated", width=0.55)
    ax.bar(SPLITS, background, bottom=annotated, color="#e34948", label="Background", width=0.55)
    ax.set_ylabel("Images")
    ax.set_title("Annotation coverage per split")
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    ax.legend(frameon=False)
    for i, s in enumerate(SPLITS):
        ax.text(i, annotated[i] / 2, str(annotated[i]), ha="center", va="center",
                color="#ffffff", fontsize=10, fontweight="bold")
        if background[i] > 0:
            ax.text(i, annotated[i] + background[i] + max(annotated) * 0.01,
                    str(background[i]), ha="center", va="bottom", color="#52514e", fontsize=9)
    figures.append(_save(fig, "annotation_coverage",
                         {"chart": "stacked_bar", "splits": SPLITS,
                          "annotated": annotated, "background": background}))
    plt.close(fig)

    # 5. Instance geometry distributions, in pixels (small multiples of histograms)
    dims = [("widths_px", "Width (px)"), ("heights_px", "Height (px)"),
            ("bbox_areas_px", "Bounding-box area (px²)"),
            ("aspect_px", "Aspect ratio (w/h, pixel space)")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    hist_data = {}
    for ax, (key, label) in zip(axes.ravel(), dims):
        vals = np.array([v for v in raw[key] if v is not None], dtype=float)
        plot_vals = vals[vals <= np.percentile(vals, 99)] if vals.size else vals
        n, edges = np.histogram(plot_vals, bins=30)
        ax.hist(plot_vals, bins=30, color="#2a78d6", edgecolor="#fcfcfb", linewidth=0.5)
        med = float(np.median(vals)) if vals.size else 0.0
        ax.axvline(med, color="#e34948", linewidth=1.5, linestyle="--")
        ax.text(med, ax.get_ylim()[1] * 0.92, f"median {med:.2f}", color="#e34948",
                fontsize=9, ha="left" if med < np.mean(ax.get_xlim()) else "right")
        ax.set_title(label)
        ax.set_ylabel("Instances")
        ax.yaxis.grid(True)
        ax.xaxis.grid(False)
        hist_data[key] = {"bin_edges": [round(e, 4) for e in edges.tolist()],
                          "counts": n.tolist(), "median": round(med, 4),
                          "note": "histogram clipped at the 99th percentile"}
    fig.suptitle("Instance geometry distributions (pixels, from polygon extents)",
                 fontsize=13, fontweight="bold", color="#0b0b0b")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    figures.append(_save(fig, "bbox_dimension_distributions",
                         {"chart": "histogram_small_multiples", "unit": "pixels",
                          "histograms": hist_data}))
    plt.close(fig)

    # 6. Width vs height scatter, coloured by class (identity -> categorical)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    w_arr = np.array(raw["widths_px"])
    h_arr = np.array(raw["heights_px"])
    for cid in present_ids:
        m = cls_arr == cid
        ax.scatter(w_arr[m], h_arr[m], s=18, alpha=0.6, color=class_color(cid),
                   edgecolors="none", label=class_name(cid))
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.set_title("Instance width vs height by class")
    ax.legend(frameon=False, markerscale=1.5, fontsize=9)
    ax.grid(True)
    figures.append(_save(fig, "bbox_width_height_scatter",
                         {"chart": "scatter", "x": "width_px", "y": "height_px",
                          "points_by_class": {
                              class_name(cid): {
                                  "width_px": [round(float(v), 2) for v in w_arr[cls_arr == cid]],
                                  "height_px": [round(float(v), 2) for v in h_arr[cls_arr == cid]],
                              } for cid in present_ids}}))
    plt.close(fig)

    # 7. Image file-size distribution
    sizes = report["dataset_overview"]["file_size_kb"]
    all_sizes = raw["image_props"]["sizes_kb"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    n, edges, _ = ax.hist(all_sizes, bins=30, color="#1baf7a", edgecolor="#fcfcfb", linewidth=0.5)
    ax.axvline(sizes["avg"], color="#e34948", linewidth=1.5, linestyle="--")
    ax.text(sizes["avg"], ax.get_ylim()[1] * 0.92, f"avg {sizes['avg']:.0f} KB",
            color="#e34948", fontsize=9, ha="left")
    ax.set_xlabel("File size (KB)")
    ax.set_ylabel("Images")
    ax.set_title("Image file-size distribution")
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    figures.append(_save(fig, "image_file_size_distribution",
                         {"chart": "histogram", "unit": "KB",
                          "bin_edges": [round(e, 2) for e in edges.tolist()],
                          "counts": n.astype(int).tolist(),
                          "min": sizes["min"], "max": sizes["max"], "avg": sizes["avg"]}))
    plt.close(fig)

    # 8. Box-centre spatial heatmap (where objects sit in the frame)
    ip = report["image_properties"]
    frame_w = ip["width"]["median"] or 1
    frame_h = ip["height"]["median"] or 1
    frame_aspect = frame_h / frame_w
    ny = 12
    nx = max(int(round(ny / frame_aspect)), 12)
    xc = np.array(raw["x_centers"])
    yc = np.array(raw["y_centers"])
    heat, xedges, yedges = np.histogram2d(xc, yc, bins=[nx, ny], range=[[0, 1], [0, 1]])
    fig, ax = plt.subplots(figsize=(9, 2.6))
    im = ax.imshow(heat.T, origin="upper", extent=[0, 1, 1, 0],
                   cmap=blue_ramp, interpolation="nearest", aspect=frame_aspect)
    ax.set_xlabel("x centre (normalized)")
    ax.set_ylabel("y centre (normalized)")
    ax.set_title("Box centre spatial distribution")
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Instances", color="#52514e")
    cbar.outline.set_edgecolor("#c3c2b7")
    figures.append(_save(fig, "object_center_heatmap",
                         {"chart": "heatmap_2d", "x": "center_x", "y": "center_y",
                          "note": "grid matches the frame aspect ratio",
                          "x_edges": [round(e, 4) for e in xedges.tolist()],
                          "y_edges": [round(e, 4) for e in yedges.tolist()],
                          "counts": heat.astype(int).tolist()}))
    plt.close(fig)

    # 9. Objects-per-image distribution (annotation density)
    opi = np.array(raw["objects_per_image"])
    max_opi = int(opi.max()) if opi.size else 1
    n, _ = np.histogram(opi, bins=np.arange(0.5, max_opi + 1.5, 1))
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar(range(1, max_opi + 1), n, color="#2a78d6", width=0.85)
    med = float(np.median(opi)) if opi.size else 0.0
    ax.axvline(med, color="#e34948", linewidth=1.5, linestyle="--")
    ax.text(med, ax.get_ylim()[1] * 0.92, f"median {med:.0f}", color="#e34948",
            fontsize=9, ha="left")
    ax.set_xlabel("Instances per image")
    ax.set_ylabel("Images")
    ax.set_title("Annotation density (instances per image)")
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    figures.append(_save(fig, "objects_per_image",
                         {"chart": "histogram", "objects_per_image": list(range(1, max_opi + 1)),
                          "image_counts": n.tolist(), "median": round(med, 2),
                          "mean": round(float(opi.mean()), 2) if opi.size else 0.0}))
    plt.close(fig)

    # 10. Bounding-box area by class (size profile per class)
    fig, ax = plt.subplots(figsize=(9, 5))
    # Log scale cannot show zero-area annotations; those surface in the validation figure.
    data = [values_for("bbox_areas_px", cid) for cid in present_ids]
    data = [d[d > 0] for d in data]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=True,
                    flierprops=dict(marker="o", markersize=3, markerfacecolor="#898781",
                                    markeredgecolor="none", alpha=0.4))
    _style_boxplot(bp, [class_color(cid) for cid in present_ids])
    ax.set_xticklabels([class_name(cid) for cid in present_ids], rotation=20, ha="right")
    ax.set_ylabel("Bounding-box area (px²)")
    ax.set_yscale("log")
    ax.set_title("Bounding-box area by class")
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    figures.append(_save(fig, "bbox_area_by_class",
                         {"chart": "boxplot", "measure": "bbox_area_px", "scale": "log",
                          "classes": [class_name(cid) for cid in present_ids],
                          "stats_by_class": {
                              class_name(cid): calc_stats(list(values_for("bbox_areas_px", cid)))
                              for cid in present_ids}}))
    plt.close(fig)

    # 11. Bounding-box aspect ratio by class (shape profile per class)
    fig, ax = plt.subplots(figsize=(9, 5))
    data = [values_for("aspect_px", cid) for cid in present_ids]
    data = [d[d > 0] for d in data]  # degenerate boxes are reported by the validation figure
    keep = [i for i, d in enumerate(data) if d.size]
    if keep:
        bp = ax.boxplot([data[i] for i in keep], patch_artist=True, widths=0.6,
                        showfliers=True,
                        flierprops=dict(marker="o", markersize=3, markerfacecolor="#898781",
                                        markeredgecolor="none", alpha=0.4))
        _style_boxplot(bp, [class_color(present_ids[i]) for i in keep])
        ax.set_xticklabels([class_name(present_ids[i]) for i in keep], rotation=20, ha="right")
        ax.set_yscale("log")
    ax.axhline(1.0, color="#898781", linewidth=1.2, linestyle=":")
    ax.text(ax.get_xlim()[1], 1.0, " square (1.0)", color="#898781",
            fontsize=8, va="center", ha="left")
    ax.set_ylabel("Aspect ratio (width / height, px)")
    ax.set_title("Bounding-box aspect ratio by class")
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    figures.append(_save(fig, "bbox_aspect_ratio_by_class",
                         {"chart": "boxplot", "measure": "aspect_px", "scale": "log",
                          "note": "1.0 = square; >1 = wide; <1 = tall",
                          "classes": [class_name(present_ids[i]) for i in keep],
                          "stats_by_class": {
                              class_name(present_ids[i]): calc_stats(list(data[i]))
                              for i in keep}}))
    plt.close(fig)

    # 12. Instance size categories per class (COCO small/medium/large, relative)
    cat_colors = {"small": "#cde2fb", "medium": "#3987e5", "large": "#0d366b"}
    geo = report["class_geometry"]["per_class"]
    fig, ax = plt.subplots(figsize=(9, 5))
    left = np.zeros(len(names))
    cat_data = {}
    for cat in SIZE_CATEGORIES:
        vals = np.array([geo[n_]["size_categories"][cat] for n_ in names], dtype=float)
        cat_data[cat] = vals.astype(int).tolist()
        ax.barh(names, vals, left=left, color=cat_colors[cat], label=cat, height=0.62)
        for i, (v, l_val) in enumerate(zip(vals, left)):
            if v > 0 and v / max(sum(counts), 1) > 0.01:
                ax.text(l_val + v / 2, i, f"{int(v)}", ha="center", va="center",
                        color="#ffffff" if cat != "small" else "#0b0b0b",
                        fontsize=8, fontweight="bold")
        left += vals
    ax.set_xlabel("Instances", labelpad=8)
    ax.set_title("Instance size categories by class")
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.19),
              title="Size (share of frame area)")
    fig.subplots_adjust(bottom=0.32)
    figures.append(_save(fig, "instance_size_categories",
                         {"chart": "stacked_bar", "classes": names,
                          "thresholds": report["class_geometry"]["size_category_thresholds"],
                          "counts": cat_data}))
    plt.close(fig)

    # 13. Class composition across splits (100% stacked — stratification check)
    fig, ax = plt.subplots(figsize=(9, 5))
    left = np.zeros(len(names))
    comp_data = {
        split: np.array([report["splits"][split]["instances"][cd[n_]["class_id"]] for n_ in names],
                        dtype=float)
        for split in SPLITS
    }
    totals = sum(comp_data[s] for s in SPLITS)
    totals[totals == 0] = 1  # avoid div-by-zero
    for split in SPLITS:
        frac = comp_data[split] / totals * 100
        ax.barh(names, frac, left=left, color=SPLIT_PALETTE[split], label=split, height=0.62)
        for i, (f_val, l_val) in enumerate(zip(frac, left)):
            if f_val >= 6:
                ax.text(l_val + f_val / 2, i, f"{f_val:.0f}%", ha="center", va="center",
                        color="#ffffff", fontsize=8, fontweight="bold")
        left += frac
    ax.set_xlabel("Share of instances (%)", labelpad=8)
    ax.set_title("Class composition across splits")
    ax.set_xlim(0, 100)
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    fig.subplots_adjust(bottom=0.24)
    figures.append(_save(fig, "class_split_composition",
                         {"chart": "stacked_bar_100", "classes": names,
                          "split_percent": {s: (comp_data[s] / totals * 100).round(2).tolist() for s in SPLITS},
                          "split_counts": {s: comp_data[s].astype(int).tolist() for s in SPLITS}}))
    plt.close(fig)

    # 14. Class co-occurrence matrix (which classes share an image)
    k = len(names)
    matrix = np.zeros((k, k), dtype=int)
    for key, count in raw["cooccurrence"].items():
        a, b = (int(v) for v in key.split(","))
        if a < k and b < k:
            matrix[a, b] = count
            matrix[b, a] = count
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(matrix, cmap=blue_ramp)
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_yticklabels(names)
    ax.set_title("Class co-occurrence (images sharing both classes)")
    ax.grid(False)
    thresh = matrix.max() * 0.55 if matrix.max() else 1
    for i in range(k):
        for j in range(k):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=9,
                    color="#ffffff" if matrix[i, j] > thresh else "#0b0b0b")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Images", color="#52514e")
    cbar.outline.set_edgecolor("#c3c2b7")
    figures.append(_save(fig, "class_cooccurrence",
                         {"chart": "matrix", "classes": names,
                          "note": "diagonal = images containing the class; off-diagonal = images containing both",
                          "matrix": matrix.tolist()}))
    plt.close(fig)

    add_image_size_figure(figures, report, raw, plt)
    add_validation_figure(figures, report, plt)
    add_sample_montage(figures, plt)

    return figures


def add_image_size_figure(figures, report, raw, plt):
    """TAO's 'image size' graph: resolution mix plus width/height spread."""
    ip = report["image_properties"]
    resolutions = ip["resolutions"]
    if not resolutions:
        return
    top = list(resolutions.items())[:15]
    labels = [r for r, _ in top]
    values = [c for _, c in top]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    bars = ax.barh(labels[::-1], values[::-1], color="#2a78d6", height=0.6)
    ax.set_xlabel("Images")
    ax.set_title("Resolutions present")
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    for b, v in zip(bars, values[::-1]):
        ax.text(b.get_width() + max(values) * 0.01, b.get_y() + b.get_height() / 2,
                f"{v}  ({v/sum(values)*100:.1f}%)", va="center", ha="left",
                color="#52514e", fontsize=9)
    ax.set_xlim(0, max(values) * 1.25)
    # Keep bars readable when only one or two resolutions exist.
    ax.set_ylim(-0.5, max(len(labels), 3) - 0.5)

    ax = axes[1]
    pairs = Counter((w, h) for w, h in zip(raw["image_props"]["widths"],
                                           raw["image_props"]["heights"]))
    xs = [w for (w, _) in pairs]
    ys = [h for (_, h) in pairs]
    ss = [40 + 260 * (c / max(pairs.values())) for c in pairs.values()]
    ax.scatter(xs, ys, s=ss, color="#1baf7a", alpha=0.75, edgecolors="none")
    for (w, h), c in pairs.items():
        ax.annotate(f"{w}x{h} ({c})", (w, h), textcoords="offset points",
                    xytext=(10, 8), fontsize=9, color="#52514e")
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.set_title("Width vs height (marker size = image count)")
    ax.set_xlim(0, max(xs) * 1.35)
    ax.set_ylim(0, max(ys) * 1.45)
    ax.grid(True)

    fig.suptitle("Image size", fontsize=13, fontweight="bold", color="#0b0b0b")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    figures.append(_save(fig, "image_size_distribution",
                         {"chart": "bar_and_scatter", "resolutions": resolutions,
                          "modes": ip["modes"], "formats": ip["formats"],
                          "width": ip["width"], "height": ip["height"]}))
    plt.close(fig)


def add_validation_figure(figures, report, plt):
    """TAO's 'invalid bounding box coordinates' graph, generalised to all issues."""
    validation = report["validation"]
    issues = validation["issues"]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    if issues:
        labels = list(issues.keys())[::-1]
        display = [lbl.replace("_", " ") for lbl in labels]
        left = np.zeros(len(labels))
        for split in SPLITS:
            vals = np.array([issues[lbl]["by_split"].get(split, 0) for lbl in labels], dtype=float)
            ax.barh(display, vals, left=left, color=SPLIT_PALETTE[split], label=split, height=0.6)
            left += vals
        totals = left
        for i, total in enumerate(totals):
            ax.text(total + max(totals) * 0.01, i, f"{int(total)}", va="center",
                    ha="left", color="#52514e", fontsize=10)
        ax.set_xlim(0, max(totals) * 1.15)
        ax.set_xlabel("Annotations / files affected")
        ax.legend(frameon=False, title="Split")
    else:
        ax.text(0.5, 0.5, "No annotation issues found", ha="center", va="center",
                fontsize=14, color="#1baf7a", fontweight="bold", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title("Annotation validation issues")
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    figures.append(_save(fig, "annotation_issues",
                         {"chart": "stacked_bar", "total_issues": validation["total_issues"],
                          "descriptions": {k: ISSUE_DESCRIPTIONS.get(k, k) for k in issues},
                          "issues": {k: {"count": v["count"], "by_split": v["by_split"]}
                                     for k, v in issues.items()}}))
    plt.close(fig)


def _load_display(path):
    """Load an image as a 0-1 float array for display, preserving colour.

    RGB is kept as-is; single-channel images are contrast-stretched to the 2-98
    percentile and returned 2-D so imshow can apply a grayscale colormap.
    """
    from PIL import Image

    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB") if im.mode not in ("RGB", "L") else im)
    arr = arr.astype(np.float32)
    if arr.ndim == 3:
        return np.clip(arr[..., :3] / 255.0, 0.0, 1.0)
    lo, hi = np.percentile(arr, (2, 98))
    return np.clip((arr - lo) / (hi - lo + 1e-6), 0.0, 1.0)


def _select_sample_images(n=6):
    """Pick sample images that together cover as many classes as possible,
    preferring frames with several/varied objects. Returns [(img, split), ...]."""
    candidates = []
    for split in SPLITS:
        split_dir = resolve_split_dir(split)
        labels_dir = split_dir / "labels"
        for img in list_images(split):
            label = labels_dir / f"{img.stem}.txt"
            if not label.exists():
                continue
            instances, _ = parse_label_file(label, split)
            classes = {i.class_id for i in instances}
            if classes:  # skip background-only frames for the montage
                candidates.append((img, split, classes))

    chosen, covered = [], set()
    # Greedy: repeatedly take the frame adding the most uncovered classes.
    remaining = candidates[:]
    while remaining and len(chosen) < n:
        remaining.sort(key=lambda c: (len(c[2] - covered), len(c[2])), reverse=True)
        img, split, classes = remaining.pop(0)
        chosen.append((img, split))
        covered |= classes
    return chosen


def add_sample_montage(figures, plt, columns=2):
    """Qualitative Figure 1: real annotated frames with ground-truth boxes drawn.

    Laid out as a grid at each frame's true aspect ratio, so the images stay
    undistorted whatever their shape.
    """
    from matplotlib.patches import Rectangle

    samples = _select_sample_images(n=6)
    if not samples:
        return

    n = len(samples)
    cols = min(columns, n)
    rows = -(-n // cols)  # ceil
    # Size each cell from the first frame's aspect so the grid stays proportional.
    first = _load_display(samples[0][0])
    cell_aspect = first.shape[0] / first.shape[1]
    cell_w = 10.0 / cols
    fig, axes = plt.subplots(rows, cols,
                             figsize=(10, rows * cell_w * cell_aspect + 0.9))
    axes = np.atleast_1d(axes).ravel()

    used_classes, manifest = set(), []
    for ax, (img_path, split) in zip(axes, samples):
        disp = _load_display(img_path)
        h, w = disp.shape[:2]
        if disp.ndim == 2:
            ax.imshow(disp, cmap="gray", vmin=0, vmax=1)
        else:
            ax.imshow(disp)
        label_path = resolve_split_dir(split) / "labels" / f"{img_path.stem}.txt"
        instances, _ = parse_label_file(label_path, split)
        boxes = []
        for inst in instances:
            col = class_color(inst.class_id)
            x0, y0 = (inst.cx - inst.w / 2) * w, (inst.cy - inst.h / 2) * h
            ax.add_patch(Rectangle((x0, y0), inst.w * w, inst.h * h, fill=False,
                                   edgecolor=col, linewidth=1.6))
            ax.text(x0 + 1, max(y0 - 2, 8), class_name(inst.class_id), fontsize=7,
                    color="#ffffff", va="bottom",
                    bbox=dict(boxstyle="square,pad=0.12", fc=col, ec="none"))
            used_classes.add(inst.class_id)
            boxes.append({"class": class_name(inst.class_id),
                          "bbox": [round(inst.cx, 4), round(inst.cy, 4),
                                   round(inst.w, 4), round(inst.h, 4)]})
        ax.set_xticks([]); ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_edgecolor("#c3c2b7")
        ax.set_xlabel(f"{img_path.stem} · {split}", fontsize=8, color="#898781")
        manifest.append({"image": img_path.name, "split": split, "instances": boxes})

    for ax in axes[n:]:  # hide unused cells in a partly filled grid
        ax.axis("off")

    fig.suptitle("Sample annotated frames (ground-truth boxes coloured by class)",
                 fontsize=13, fontweight="bold", color="#0b0b0b")
    handles = [Rectangle((0, 0), 1, 1, fc=class_color(c), ec="none")
               for c in sorted(used_classes)]
    labels = [class_name(c) for c in sorted(used_classes)]
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.045, 1, 0.97))
    figures.append(_save(fig, "sample_annotated_frames",
                         {"chart": "image_montage",
                          "note": "qualitative examples; boxes in YOLO-normalised cx cy w h",
                          "samples": manifest}))
    plt.close(fig)


# ===== HTML REPORT =====

# Figure display order + human-readable titles/captions for the HTML report.
FIGURE_META = [
    ("sample_annotated_frames", "Sample annotated frames",
     "Qualitative examples with ground-truth boxes coloured by class."),
    ("class_distribution_overall", "Class distribution (all splits)",
     "Instance count per class across the whole dataset."),
    ("class_distribution_by_split", "Class distribution by split",
     "Per-class instance counts broken down by train / validation / test."),
    ("split_distribution", "Train / validation / test split",
     "Share of images and instances in each split."),
    ("annotation_coverage", "Annotation coverage per split",
     "Annotated vs. background (empty-label) images in each split."),
    ("class_split_composition", "Class composition across splits",
     "For each class, how its instances are stratified across splits."),
    ("objects_per_image", "Annotation density",
     "Distribution of the number of instances per annotated image."),
    ("bbox_dimension_distributions", "Instance geometry",
     "Width, height, area and aspect ratio of bounding boxes, in pixels."),
    ("bbox_width_height_scatter", "Width vs. height by class",
     "Instance width against height in pixels, coloured by class."),
    ("bbox_area_by_class", "Bounding-box area by class",
     "Size profile of each class's bounding boxes (log scale)."),
    ("instance_size_categories", "Instance size categories",
     "Small / medium / large instances per class, using COCO thresholds scaled to the frame."),
    ("bbox_aspect_ratio_by_class", "Bounding-box aspect ratio",
     "Width divided by height per class — the shape profile of each class (log scale)."),
    ("object_center_heatmap", "Box centre spatial distribution",
     "Where object centres fall within the frame."),
    ("class_cooccurrence", "Class co-occurrence",
     "How often pairs of classes appear together in the same image."),
    ("image_size_distribution", "Image size",
     "Resolutions present in the dataset and their image counts."),
    ("annotation_issues", "Annotation validation issues",
     "Invalid, malformed or suspect annotations found, by type and split."),
    ("image_file_size_distribution", "Image file-size distribution",
     "Distribution of image file sizes on disk (KB)."),
]


# ===== MARKDOWN REPORT =====

def _md_table(headers, rows):
    """Render a GitHub-flavoured Markdown table."""
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join("" if c is None else str(c) for c in row) + " |")
    return "\n".join(out)


def _stat_row(label, d, fmt="{:.4g}"):
    return [label] + [fmt.format(d[k]) for k in ("mean", "std", "min", "median", "max")]


def _paper_rel(path):
    """Path relative to the paper repo root — what \\includegraphics needs."""
    try:
        return str(path.relative_to(ROOT_DIR.parent / "paper"))
    except ValueError:
        return str(path)


def generate_markdown_report(report, raw, figures, issue_paths):
    """Write the whole analysis as Markdown, with relative paths to every artefact.

    Two relative bases are given for each file because they serve different
    consumers: the bare filename renders the image inline when the .md is
    viewed (it sits in the same directory), while the paper-root-relative path
    is the one to paste into \\includegraphics from main.tex.
    """
    ov = report["dataset_overview"]
    bb = report["bounding_boxes"]
    ip = report["image_properties"]
    geo = report["class_geometry"]
    cd = report["class_distribution"]
    val = report["validation"]
    fs = ov["file_size_kb"]
    figure_paths = {p.stem: p for p in figures}
    L = []

    L.append(f"# Dataset Analysis — {ov['dataset_type']}")
    L.append("")
    L.append(f"Generated {dt.datetime.now().isoformat(timespec='seconds')} by "
             f"`{Path(__file__).name}` from `{DATA_DIR}`.")
    L.append("")
    L.append(f"**{ov['total_images']:,} images · {ov['total_annotations']:,} annotations · "
             f"{ov['num_classes']} classes · {ov['original_resolution']}**")
    L.append("")

    # --- Artefact index -----------------------------------------------------
    L.append("## Artefacts")
    L.append("")
    L.append(f"All paths below are relative to this report (`{_paper_rel(OUTPUT_DIR)}/` "
             "from the paper root).")
    L.append("")
    rows = [["Machine-readable report", "`dataset_analysis_report.json`",
             f"`{_paper_rel(OUTPUT_DIR / 'dataset_analysis_report.json')}`"],
            ["This report", "`dataset_analysis_report.md`",
             f"`{_paper_rel(OUTPUT_DIR / 'dataset_analysis_report.md')}`"]]
    for p in issue_paths:
        rows.append([f"Annotation issue list ({p.suffix.lstrip('.').upper()})",
                     f"`{p.name}`", f"`{_paper_rel(p)}`"])
    for stem, title, _ in FIGURE_META:
        png = figure_paths.get(stem)
        if png is None:
            continue
        rows.append([title, f"`{png.name}` + `{stem}.json`",
                     f"`{_paper_rel(png)}`"])
    L.append(_md_table(["Artefact", "File", "Path from paper root"], rows))
    L.append("")

    # --- Overview -----------------------------------------------------------
    L.append("## Overview")
    L.append("")
    L.append(_md_table(["Property", "Value"], [
        ["Images", f"{ov['total_images']:,}"],
        ["Annotated images", f"{ov['images_with_annotations']:,}"],
        ["Background (empty-label) images", f"{ov['background_images']:,}"],
        ["Annotations", f"{ov['total_annotations']:,}"],
        ["Classes", f"{ov['num_classes']} — {', '.join(ov['class_names'])}"],
        ["Dataset type", ov["dataset_type"]],
        ["Annotation format", ov["annotation_format"]],
        ["Image format / colour space", f"{ov['image_format']} / {ov['color_space']}"],
        ["Resolution", f"{ov['original_resolution']} (aspect {ov['aspect_ratio']})"],
        ["Training resolution", ov["training_resolution"]],
        ["File size (KB)", f"min {fs['min']:.1f} · median {fs['median']:.1f} · "
                           f"mean {fs['avg']:.1f} · max {fs['max']:.1f}"],
        ["Validation issues", "none" if val["clean"] else f"{val['total_issues']:,}"],
    ]))
    L.append("")

    # --- Splits -------------------------------------------------------------
    L.append("## Splits")
    L.append("")
    L.append(_md_table(
        ["Split", "Images", "% images", "Annotated", "Background",
         "Instances", "% instances"],
        [[s, f"{d['images']:,}", f"{d['image_pct']:.2f}%", f"{d['annotated']:,}",
          f"{d['unannotated']:,}", f"{d['total_instances']:,}", f"{d['instance_pct']:.2f}%"]
         for s, d in report["splits"].items()]))
    L.append("")

    # --- Classes ------------------------------------------------------------
    L.append("## Class distribution")
    L.append("")
    def split_count(split, class_id):
        # Keys are ints in memory and strings once round-tripped through JSON.
        inst = report["splits"][split]["instances"]
        return inst.get(class_id, inst.get(str(class_id), 0))

    L.append(_md_table(
        ["Class", "ID", "Instances", "Share"] + [f"{s} instances" for s in report["splits"]],
        [[name, d["class_id"], f"{d['count']:,}", f"{d['pct']:.2f}%"]
         + [f"{split_count(s, d['class_id']):,}" for s in report["splits"]]
         for name, d in cd.items()]))
    L.append("")

    # --- Geometry -----------------------------------------------------------
    L.append("## Bounding-box geometry")
    L.append("")
    L.append("Normalised units (fraction of frame):")
    L.append("")
    L.append(_md_table(["Metric", "Mean", "Std", "Min", "Median", "Max"],
                       [_stat_row(m.replace("_", " "), bb[m])
                        for m in ("width", "height", "area", "aspect_ratio")]))
    L.append("")
    L.append("Pixel units:")
    L.append("")
    L.append(_md_table(["Metric", "Mean", "Std", "Min", "Median", "Max"],
                       [_stat_row(m.replace("_px", " (px)"), bb[m], "{:,.1f}")
                        for m in ("width_px", "height_px", "area_px")]
                       + [_stat_row("aspect (px)", bb["aspect_px"])]
                       + [_stat_row("objects per image", bb["objects_per_image"], "{:.2f}")]))
    L.append("")

    L.append("### Per-class geometry")
    L.append("")
    L.append(f"Size categories: " + " · ".join(
        f"**{k}** {v}" for k, v in geo["size_category_thresholds"].items()))
    L.append("")
    L.append(_md_table(
        ["Class", "Instances", "Median width", "Median height",
         "Median area", "Median aspect"],
        [[name, f"{d['instances']:,}", f"{d['width']['median']:.4f}",
          f"{d['height']['median']:.4f}", f"{d['area']['median']:.4f}",
          f"{d['aspect']['median']:.3f}"]
         for name, d in geo["per_class"].items()]))
    L.append("")

    # --- Image properties ---------------------------------------------------
    L.append("## Image properties")
    L.append("")
    L.append(_md_table(["Resolution", "Images"],
                       [[k, f"{v:,}"] for k, v in ip["resolutions"].items()]))
    L.append("")
    L.append(f"Modes: {', '.join(f'{k} ({v:,})' for k, v in ip['modes'].items())}  ")
    L.append(f"Formats: {', '.join(f'{k} ({v:,})' for k, v in ip['formats'].items())}  ")
    L.append(f"Files probed: {ip['total_files']:,}")
    L.append("")

    # --- Validation ---------------------------------------------------------
    L.append("## Validation")
    L.append("")
    if val["clean"]:
        L.append("No annotation issues found.")
    else:
        L.append(f"{val['total_issues']:,} issue(s) across "
                 f"{len(val['issues'])} type(s). Also machine-readable as "
                 + ", ".join(f"[`{p.name}`]({p.name})" for p in issue_paths) + ".")
        L.append("")
        L.append(_md_table(
            ["Issue", "Description", "Count", "By split"],
            [[k, ISSUE_DESCRIPTIONS.get(k, k), f"{d['count']:,}",
              ", ".join(f"{s}: {n}" for s, n in d["by_split"].items())]
             for k, d in val["issues"].items()]))
        L.append("")

        # Per-row fix list. `image` is the name Roboflow indexes by, so each row
        # can be found and corrected upstream rather than patched locally.
        log = raw["validation_log"]
        L.append("### Rows to fix")
        L.append("")
        L.append("Search the **image** name in Roboflow to correct the annotation "
                 "at source; `line` is the 1-indexed row in the exported label file.")
        L.append("")
        shown = log[:MAX_MD_ISSUE_ROWS]
        L.append(_md_table(
            ["Image", "Split", "Label file", "Line", "Issue", "Detail"],
            [[f"`{r['image']}`", r["split"], f"`{r['file']}`",
              r["line"] if r["line"] is not None else "",
              r["issue"], r["detail"]] for r in shown]))
        if len(log) > len(shown):
            L.append("")
            L.append(f"… {len(log) - len(shown):,} further row(s) — see "
                     + ", ".join(f"[`{p.name}`]({p.name})" for p in issue_paths) + ".")
    L.append("")

    # --- Figures ------------------------------------------------------------
    L.append("## Figures")
    L.append("")
    for stem, title, caption in FIGURE_META:
        png = figure_paths.get(stem)
        if png is None:
            continue
        js = png.with_suffix(".json")
        L.append(f"### {title}")
        L.append("")
        L.append(caption)
        L.append("")
        L.append(f"![{title}]({png.name})")
        L.append("")
        L.append(f"- Figure: [`{png.name}`]({png.name}) — from paper root `{_paper_rel(png)}`")
        L.append(f"- Data: [`{js.name}`]({js.name}) — from paper root `{_paper_rel(js)}`")
        L.append("")

    output_file = OUTPUT_DIR / "dataset_analysis_report.md"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(L), encoding="utf-8")
    return output_file


def _img_data_uri(png_path):
    """Base64-encode a PNG so it can be inlined into a self-contained HTML file."""
    import base64

    with open(png_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _esc(value):
    from html import escape

    return escape(str(value))


def generate_html_report(report, figures):
    """Render a single self-contained HTML dashboard from the report + figures."""
    ov = report["dataset_overview"]
    fs = ov["file_size_kb"]
    cd = report["class_distribution"]
    bb = report["bounding_boxes"]
    ip = report["image_properties"]
    geo = report["class_geometry"]
    val = report["validation"]
    from datetime import datetime

    figure_paths = {p.stem: p for p in figures}

    def stat_card(label, value, sub=""):
        sub_html = f'<div class="card-sub">{_esc(sub)}</div>' if sub else ""
        return (f'<div class="card"><div class="card-value">{_esc(value)}</div>'
                f'<div class="card-label">{_esc(label)}</div>{sub_html}</div>')

    # --- Overview cards ---
    cards = "".join([
        stat_card("Images", f"{ov['total_images']:,}",
                  f"{ov['images_with_annotations']:,} annotated · {ov['background_images']} background"),
        stat_card("Annotations", f"{ov['total_annotations']:,}",
                  f"{bb['total_instances']:,} boxes across {ov['num_classes']} classes"),
        stat_card("Classes", ov["num_classes"], ", ".join(ov["class_names"][:2]) + " …"),
        stat_card("Instances / image", f"{bb['objects_per_image']['mean']:.1f}",
                  f"median {bb['objects_per_image']['median']:.0f} · max {bb['objects_per_image']['max']:.0f}"),
        stat_card("Median box area", f"{bb['area_px']['median']:,.0f} px²",
                  f"{bb['width_px']['median']:.0f} x {bb['height_px']['median']:.0f} px typical"),
        stat_card("Resolution", ov["original_resolution"], f"{ov['image_format']} · {ov['color_space']}"),
        stat_card("Avg file size", f"{fs['avg']:.0f} KB", f"{fs['min']:.0f}–{fs['max']:.0f} KB"),
        stat_card("Validation issues", f"{val['total_issues']:,}",
                  "clean" if val["clean"] else f"{len(val['issues'])} issue type(s)"),
    ])

    # --- Metadata list ---
    meta_rows = "".join(
        f"<tr><th>{_esc(k)}</th><td>{_esc(v)}</td></tr>" for k, v in [
            ("Dataset type", ov["dataset_type"]),
            ("Annotation format", ov["annotation_format"]),
            ("Image format", ov["image_format"]),
            ("Color space", ov["color_space"]),
            ("Resolution", ov["original_resolution"]),
            ("Aspect ratio", ov["aspect_ratio"]),
            ("Training resolution", ov["training_resolution"]),
        ])

    # --- Image properties ---
    img_rows = "".join(
        f"<tr><td class='name'>{_esc(res)}</td><td>{count:,}</td>"
        f"<td>{count / ip['total_files'] * 100:.1f}%</td></tr>"
        for res, count in ip["resolutions"].items())
    img_rows += (
        f"<tr class='total'><td class='name'>total</td>"
        f"<td>{ip['total_files']:,}</td><td>100%</td></tr>")
    mode_summary = ", ".join(f"{m} ({c:,})" for m, c in ip["modes"].items())

    # --- Split table ---
    split_rows = ""
    for split in SPLITS:
        s = report["splits"][split]
        split_rows += (
            f"<tr><td class='name'>{_esc(split)}</td>"
            f"<td>{s['images']:,}</td><td>{s['image_pct']:.1f}%</td>"
            f"<td>{s['annotated']:,}</td><td>{s['unannotated']:,}</td>"
            f"<td>{s['total_instances']:,}</td><td>{s['instance_pct']:.1f}%</td></tr>")
    split_rows += (
        f"<tr class='total'><td class='name'>total</td>"
        f"<td>{ov['total_images']:,}</td><td>100%</td>"
        f"<td>{ov['images_with_annotations']:,}</td><td>{ov['background_images']:,}</td>"
        f"<td>{ov['total_annotations']:,}</td><td>100%</td></tr>")

    # --- Class distribution table (with inline share bars) ---
    class_rows = ""
    for name, info in cd.items():
        pct = info["pct"]
        class_rows += (
            f"<tr><td class='name'>"
            f"<span class='swatch' style='background:{_esc(info['color'])}'></span>{_esc(name)}</td>"
            f"<td>{info['count']:,}</td>"
            f"<td class='bar-cell'><div class='bar-track'>"
            f"<div class='bar-fill' style='width:{pct:.1f}%;background:{_esc(info['color'])}'></div></div>"
            f"<span class='bar-pct'>{pct:.1f}%</span></td></tr>")

    # --- Geometry summary table ---
    def stat_row(label, d, fmt="{:.2f}"):
        return (f"<tr><td class='name'>{_esc(label)}</td>"
                f"<td>{fmt.format(d['mean'])}</td><td>{fmt.format(d['std'])}</td>"
                f"<td>{fmt.format(d['min'])}</td><td>{fmt.format(d['median'])}</td>"
                f"<td>{fmt.format(d['max'])}</td></tr>")
    bb_rows = "".join([
        stat_row("Width (px)", bb["width_px"], "{:.1f}"),
        stat_row("Height (px)", bb["height_px"], "{:.1f}"),
        stat_row("Bounding-box area (px²)", bb["area_px"], "{:.0f}"),
        stat_row("Aspect ratio (w/h, px)", bb["aspect_px"]),
        stat_row("Instances / image", bb["objects_per_image"], "{:.1f}"),
    ])
    norm_rows = "".join([
        stat_row("Width (normalized)", bb["width"], "{:.4f}"),
        stat_row("Height (normalized)", bb["height"], "{:.4f}"),
        stat_row("Area (normalized)", bb["area"], "{:.5f}"),
    ])

    # --- Per-class segmentation geometry ---
    seg_class_rows = ""
    for name, info in geo["per_class"].items():
        cats = info["size_categories"]
        seg_class_rows += (
            f"<tr><td class='name'>"
            f"<span class='swatch' style='background:{_esc(cd[name]['color'])}'></span>{_esc(name)}</td>"
            f"<td>{info['instances']:,}</td>"
            f"<td>{info['width_px']['median']:.0f}</td>"
            f"<td>{info['height_px']['median']:.0f}</td>"
            f"<td>{info['area_px']['median']:,.0f}</td>"
            f"<td>{info['aspect_px']['median']:.2f}</td>"
            f"<td>{cats['small']:,} / {cats['medium']:,} / {cats['large']:,}</td></tr>")

    # --- Validation table ---
    if val["issues"]:
        val_rows = ""
        for issue, info in val["issues"].items():
            splits_txt = ", ".join(f"{s}: {n}" for s, n in info["by_split"].items())
            examples = "<br>".join(_esc(e) for e in info["examples"][:3])
            if info["truncated"]:
                examples += f"<br><span class='faint'>… {info['count'] - len(info['examples'][:3])} more</span>"
            val_rows += (
                f"<tr><td class='name'>{_esc(ISSUE_DESCRIPTIONS.get(issue, issue))}"
                f"<div class='faint'>{_esc(issue)}</div></td>"
                f"<td class='bad'>{info['count']:,}</td>"
                f"<td class='name'>{_esc(splits_txt)}</td>"
                f"<td class='name examples'>{examples}</td></tr>")
        val_block = (
            "<table><thead><tr><th class='name'>Issue</th><th>Count</th>"
            "<th class='name'>By split</th><th class='name'>Examples</th></tr></thead>"
            f"<tbody>{val_rows}</tbody></table>")
    else:
        val_block = "<div class='ok-box'>No annotation issues found.</div>"

    # --- Figures ---
    fig_html = ""
    for stem, title, caption in FIGURE_META:
        path = figure_paths.get(stem)
        if not path or not path.exists():
            continue
        fig_html += (
            f"<figure class='fig'><figcaption><h3>{_esc(title)}</h3>"
            f"<p>{_esc(caption)}</p></figcaption>"
            f"<img src='{_img_data_uri(path)}' alt='{_esc(title)}' loading='lazy'></figure>")

    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dataset Analysis Report</title>
<style>
  :root {{
    --bg:#fcfcfb; --panel:#ffffff; --ink:#0b0b0b; --muted:#52514e; --faint:#898781;
    --line:#e1e0d9; --edge:#c3c2b7; --accent:#2a78d6; --bad:#e34948; --good:#1baf7a;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"DejaVu Sans",sans-serif;
    line-height:1.5; }}
  .wrap {{ max-width:1100px; margin:0 auto; padding:40px 24px 80px; }}
  header h1 {{ font-size:28px; margin:0 0 4px; letter-spacing:-.01em; }}
  header .sub {{ color:var(--faint); font-size:14px; margin-bottom:32px; }}
  h2 {{ font-size:18px; margin:44px 0 14px; padding-bottom:8px;
    border-bottom:1px solid var(--line); }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr));
    gap:14px; margin-bottom:8px; }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:10px;
    padding:16px 18px; }}
  .card-value {{ font-size:24px; font-weight:700; letter-spacing:-.01em; }}
  .card-label {{ color:var(--muted); font-size:13px; margin-top:2px; }}
  .card-sub {{ color:var(--faint); font-size:11.5px; margin-top:6px; }}
  table {{ width:100%; border-collapse:collapse; background:var(--panel);
    border:1px solid var(--line); border-radius:10px; overflow:hidden; font-size:13.5px; }}
  th,td {{ padding:9px 14px; text-align:right; border-bottom:1px solid var(--line); }}
  thead th {{ background:#f4f3ee; color:var(--muted); font-weight:600; font-size:12px;
    text-transform:uppercase; letter-spacing:.03em; }}
  td.name, th.name {{ text-align:left; }}
  td.examples {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11.5px;
    color:var(--muted); }}
  td.bad {{ color:var(--bad); font-weight:700; }}
  .faint {{ color:var(--faint); font-size:11.5px; }}
  tr:last-child td {{ border-bottom:none; }}
  tr.total td {{ font-weight:700; background:#f7f6f1; }}
  .meta-table th {{ text-align:left; color:var(--muted); font-weight:600; width:40%; }}
  .ok-box {{ background:var(--panel); border:1px solid var(--line); border-left:4px solid var(--good);
    border-radius:10px; padding:14px 18px; color:var(--muted); }}
  .note {{ color:var(--faint); font-size:12.5px; margin:-6px 0 14px; }}
  .swatch {{ display:inline-block; width:11px; height:11px; border-radius:3px;
    margin-right:8px; vertical-align:middle; }}
  .bar-cell {{ display:flex; align-items:center; gap:10px; text-align:left; }}
  .bar-track {{ flex:1; height:8px; background:var(--line); border-radius:5px; overflow:hidden;
    min-width:80px; }}
  .bar-fill {{ height:100%; border-radius:5px; }}
  .bar-pct {{ color:var(--muted); font-size:12px; min-width:44px; }}
  .figs {{ display:flex; flex-direction:column; gap:34px; }}
  figure.fig {{ margin:0; background:var(--panel); border:1px solid var(--line);
    border-radius:12px; padding:18px 20px 22px; }}
  figure.fig figcaption h3 {{ margin:0 0 2px; font-size:16px; }}
  figure.fig figcaption p {{ margin:0 0 14px; color:var(--faint); font-size:13px; }}
  figure.fig img {{ display:block; max-width:100%; height:auto; margin:0 auto; }}
  footer {{ margin-top:56px; color:var(--faint); font-size:12px; text-align:center; }}
  @media (max-width:640px) {{ th,td {{ padding:7px 9px; }} .wrap {{ padding:24px 14px 60px; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Dataset Analysis Report</h1>
    <div class="sub">{_esc(ov["dataset_type"])} · {ov['num_classes']} classes · generated {generated}</div>
  </header>

  <section class="cards">{cards}</section>

  <h2>Dataset properties</h2>
  <table class="meta-table"><tbody>{meta_rows}</tbody></table>

  <h2>Image properties</h2>
  <p class="note">Pixel modes present: {_esc(mode_summary)}</p>
  <table>
    <thead><tr><th class="name">Resolution</th><th>Images</th><th>Share</th></tr></thead>
    <tbody>{img_rows}</tbody>
  </table>

  <h2>Split distribution</h2>
  <table>
    <thead><tr><th class="name">Split</th><th>Images</th><th>Img %</th>
      <th>Annotated</th><th>Background</th><th>Instances</th><th>Inst %</th></tr></thead>
    <tbody>{split_rows}</tbody>
  </table>

  <h2>Class distribution</h2>
  <table>
    <thead><tr><th class="name">Class</th><th>Instances</th>
      <th class="name">Share</th></tr></thead>
    <tbody>{class_rows}</tbody>
  </table>

  <h2>Instance geometry</h2>
  <p class="note">Bounding boxes as annotated, reported in pixels at each image's own resolution.</p>
  <table>
    <thead><tr><th class="name">Measure</th><th>Mean</th><th>Std</th>
      <th>Min</th><th>Median</th><th>Max</th></tr></thead>
    <tbody>{bb_rows}</tbody>
  </table>

  <h2>Normalized geometry</h2>
  <table>
    <thead><tr><th class="name">Measure</th><th>Mean</th><th>Std</th>
      <th>Min</th><th>Median</th><th>Max</th></tr></thead>
    <tbody>{norm_rows}</tbody>
  </table>
  <p class="note">Per class (medians; size split uses {_esc(geo['size_category_thresholds']['small'])} /
    {_esc(geo['size_category_thresholds']['large'])}):</p>
  <table>
    <thead><tr><th class="name">Class</th><th>Instances</th><th>Width (px)</th>
      <th>Height (px)</th><th>Area (px²)</th><th>Aspect</th><th>S / M / L</th></tr></thead>
    <tbody>{seg_class_rows}</tbody>
  </table>

  <h2>Data validation</h2>
  {val_block}

  <h2>Figures</h2>
  <section class="figs">{fig_html}</section>

  <footer>Generated by dataset_analysis.py · {generated}</footer>
</div>
</body>
</html>"""

    output_file = OUTPUT_DIR / "dataset_analysis_report.html"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file.write_text(html, encoding="utf-8")
    return output_file


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--html", action="store_true",
                        help="also emit the self-contained HTML dashboard "
                             "(~10 MB, base64-inlined figures)")
    args = parser.parse_args()

    report, raw = build_report()
    json_path = write_json_report(report)
    issue_paths = write_issue_report(report, raw)
    figures = generate_figures(report, raw)
    md_path = generate_markdown_report(report, raw, figures, issue_paths)

    val = report["validation"]
    print(f"Markdown report saved to: {md_path}")
    print(f"JSON report saved to: {json_path}")
    print(f"Issue report saved to: {issue_paths[0]}")
    print(f"                   and: {issue_paths[1]}")
    if args.html:
        print(f"HTML report saved to: {generate_html_report(report, figures)}")
    print(f"Generated {len(figures)} figures in: {FIGURE_DIR}")
    for p in figures:
        print(f"  - {p.name}  (+ {p.stem}.json)")
    if val["clean"]:
        print("\nValidation: no annotation issues found.")
    else:
        print(f"\nValidation: {val['total_issues']} issue(s) across "
              f"{len(val['issues'])} type(s):")
        for issue, info in val["issues"].items():
            print(f"  - {issue}: {info['count']}  ({ISSUE_DESCRIPTIONS.get(issue, '')})")


if __name__ == "__main__":
    main()
