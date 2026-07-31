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
``annotation_issue_report.csv``, one row per offending label row.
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
import textwrap
import argparse
import datetime as dt
import yaml
import numpy as np
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
# Capture-season provenance, in preference order.
#
# data/tags.json is written by dataset_prepare.py from the Roboflow project's
# image tags and covers essentially the whole dataset. It is the primary source.
#
# The ingest_log.csv sidecars under archive/ are the older mechanism:
# dataset_ingest.py renames DJI_0157.JPG to 0703.jpg, destroying every trace of
# where a frame came from, so each ingest run logged the season it wrote into.
# They survive as a fallback for a dataset prepared before tags.json existed,
# but they cover only the frames ingested that way — as of 2026-07-30 that is 445
# frames, none of which are in the current splits.
#
# TAGS_PATH and SEASONS are imported from dataset_prepare rather than restated here:
# it writes the file and stratifies the splits on these seasons, and a season it
# recognises but this report does not would fail silently — the images would just be
# counted as untagged, with nothing raised.
from dataset_prepare import SEASONS, TAGS_PATH  # noqa: E402
ARCHIVE_DIR = ROOT_DIR / "archive"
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


def class_abbrev_map(names):
    """Short axis/table labels: roundabout -> R, t_intersection -> T.

    Class names are long enough that spelling them out drives the layout of
    anything that repeats them -- a matrix axis, a table's key column -- and in
    a two-column paper that cost is paid in points of width, not pixels. The
    full names always travel alongside, in the JSON and in the figure/table
    note, so the mapping is never something a reader has to guess.

    The initial is taken from the first alphanumeric character; a collision
    (two classes starting with the same letter) extends the label with the next
    distinguishing character rather than silently reusing one.
    """
    mapping, used = {}, set()
    for name in names:
        letters = [c.upper() for c in str(name) if c.isalnum()]
        label = letters[0] if letters else "?"
        if label in used:
            for extra in letters[1:]:
                if label + extra not in used:
                    label += extra
                    break
            else:
                label = f"{label}{len(used) + 1}"
        used.add(label)
        mapping[name] = label
    return mapping


def class_abbrev_legend(names, mapping=None):
    """`R = roundabout, T = t_intersection, X = x_intersection`."""
    mapping = mapping or class_abbrev_map(names)
    return ", ".join(f"{mapping[n]} = {n}" for n in names)


def _clear_legend(ax, legend, xs, ys, pad_frac=0.04, max_steps=24):
    """Raise the y-limit until no data point sits under the legend box.

    A guessed headroom multiplier is not a fix: it depends on the label text,
    the font size, the figure size and the data range, so it silently stops
    working the moment any of those change. This measures the legend's actual
    rendered extent, converts it to data coordinates, and lifts the top of the
    axes until the box is clear -- the legend is anchored to the axes top, so
    raising the limit moves it away from the points, which stay put.

    Returns the number of steps taken (0 = it was already clear).
    """
    if not len(xs):
        return 0
    fig = ax.get_figure()
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    for step in range(max_steps):
        fig.canvas.draw()
        box = legend.get_window_extent().transformed(ax.transData.inverted())
        x0, x1 = sorted((box.x0, box.x1))
        y0, y1 = sorted((box.y0, box.y1))
        # Pad by a fraction of the span so glyphs do not merely touch a marker.
        span_x = (x1 - x0) * pad_frac
        span_y = (y1 - y0) * pad_frac
        hit = ((xs >= x0 - span_x) & (xs <= x1 + span_x)
               & (ys >= y0 - span_y) & (ys <= y1 + span_y))
        if not hit.any():
            return step
        bottom, top = ax.get_ylim()
        ax.set_ylim(bottom, top + (top - bottom) * 0.06)
    return max_steps


def _band_share(values, lo=0.4, hi=0.6):
    """Share (%) of normalised positions falling in the middle band of an axis.

    Compared against the width of the band itself (20 percentage points for the
    default 0.4-0.6), this is a one-number test for a centre prior: at the
    uniform expectation the two are equal, and a detector cannot exploit the
    axis. Well above it means the axis carries a prior worth reporting.
    """
    vals = [v for v in values if v is not None]
    if not vals:
        return 0.0
    inside = sum(1 for v in vals if lo < v < hi)
    return round(inside / len(vals) * 100, 1)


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

def _season_median(per_class_boxes, idx, scale=None):
    """Median of one box dimension over every instance of a season.

    `per_class_boxes` is {class_name: [(w, h, area), ...]}; `idx` picks w or h.
    The median is taken over the flattened list, not over per-class medians --
    a median of medians is not a median, and the classes are far from equally
    numerous (t_intersection outnumbers x_intersection two to one in summer).
    """
    vals = [v[idx] for boxes in per_class_boxes.values() for v in boxes]
    if not vals:
        return None
    med = float(np.median(vals))
    return round(med * scale, 1) if scale else round(med, 4)


def build_tag_stats(instances_by_split, split_stats, common_w=0, common_h=0):
    """Cross-tabulate the Roboflow image tags against the splits and classes.

    Only stems actually present in the splits are counted, so these numbers
    describe the prepared dataset rather than the whole Roboflow project (which
    also holds unassigned uploads). Coverage is reported explicitly because a
    tag source that misses part of the dataset makes every share below a
    share of the covered subset, not of the data.

    `common_w`/`common_h` are the modal frame size, used to report per-season box
    medians in pixels alongside the normalised ones. The paper's composition table
    states split and season scale in the same pixel column, and per-split medians
    are already produced this way (`bounding_boxes.per_split.width_px`); computing
    the season half by hand from the same labels would be a second implementation
    of one number, which is how the two halves drift apart.
    """
    tags = image_tags()
    seasons = season_map()
    source = tag_source()

    on_disk = {split: {p.stem for p in list_images(split)} for split in SPLITS}
    all_stems = set().union(*on_disk.values()) if on_disk else set()
    total_images = sum(s["images"] for s in split_stats.values())

    # Instance counts need the season of the image each instance came from. Box
    # geometry is collected alongside because the seasons turn out to differ in
    # instance SCALE as well as appearance -- winter frames were flown higher, so
    # winter boxes are materially smaller at the same class. That is a confound for
    # any season-conditioned detection result, so it is generated here rather than
    # quoted by hand in the paper.
    per_season_classes = defaultdict(Counter)
    per_season_boxes = Counter()
    per_season_areas = defaultdict(lambda: defaultdict(list))
    per_season_sizes = defaultdict(Counter)
    for split in SPLITS:
        for inst in instances_by_split[split]:
            season = seasons.get(inst.stem, "untagged")
            name = class_name(inst.class_id)
            per_season_classes[season][name] += 1
            per_season_boxes[season] += 1
            per_season_areas[season][name].append((inst.w, inst.h, inst.bbox_area))
            per_season_sizes[season][size_category(inst.bbox_area)] += 1

    per_season = {}
    for season in list(SEASONS) + ["untagged"]:
        stems = {s for s in all_stems if seasons.get(s, "untagged") == season}
        if not stems and not per_season_boxes[season]:
            continue
        per_split = {sp: len(stems & on_disk[sp]) for sp in SPLITS}
        annotated = {
            inst.stem for split in SPLITS for inst in instances_by_split[split]
            if inst.stem in stems
        }
        per_season[season] = {
            "images": len(stems),
            "image_pct": round(len(stems) / total_images * 100, 2) if total_images else 0.0,
            "per_split": per_split,
            "instances": dict(per_season_classes[season]),
            "total_instances": int(per_season_boxes[season]),
            "annotated_images": len(annotated),
            "background_images": len(stems) - len(annotated),
            # Medians, not means: the area distributions are heavily skewed.
            "median_area": round(float(np.median(
                [v[2] for vals in per_season_areas[season].values() for v in vals]
            )), 5) if per_season_areas[season] else None,
            "median_width": _season_median(per_season_areas[season], 0),
            "median_height": _season_median(per_season_areas[season], 1),
            "median_width_px": _season_median(per_season_areas[season], 0, common_w),
            "median_height_px": _season_median(per_season_areas[season], 1, common_h),
            "median_geometry": {
                name: {
                    "width": round(float(np.median([v[0] for v in vals])), 4),
                    "height": round(float(np.median([v[1] for v in vals])), 4),
                    "area": round(float(np.median([v[2] for v in vals])), 5),
                    "instances": len(vals),
                }
                for name, vals in sorted(per_season_areas[season].items())
            },
            "size_categories": {
                cat: int(per_season_sizes[season][cat]) for cat in SIZE_CATEGORIES
            },
        }

    # Every other tag in the project, restricted to images in the splits. These
    # are not seasons but are worth carrying: `bg` marks deliberate negatives and
    # `issue` marks frames flagged during annotation review.
    other = Counter()
    for stem in all_stems:
        for tag in tags.get(stem, []):
            if tag not in SEASONS:
                other[tag] += 1

    return {
        "source": source,
        "covered_images": sum(1 for s in all_stems if s in seasons),
        "uncovered_images": sum(1 for s in all_stems if s not in seasons),
        "per_season": per_season,
        "other_tags": dict(other.most_common()),
    }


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
        "size_categories", "seasons", "objects_per_image")}
    # Season per instance, parallel to the arrays above. The per-season table
    # aggregates to medians; the season figure needs the distribution behind
    # them, and re-deriving stem -> season at figure time would be a second
    # lookup of the same map against a different set of instances.
    instance_seasons = season_map()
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
            raw["seasons"].append(instance_seasons.get(inst.stem, "untagged"))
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
        # Box-centre position. The heatmap figure shows this qualitatively, but
        # nothing else quantifies it, so the paper had no way to state the
        # spatial prior as a number. center_band_* is the share of instances
        # inside the middle 20% of the frame on each axis; 20% is the uniform
        # expectation, so anything well above it is a real prior.
        "center_x": calc_stats(raw["x_centers"]),
        "center_y": calc_stats(raw["y_centers"]),
        "center_band_x_pct": _band_share(raw["x_centers"]),
        "center_band_y_pct": _band_share(raw["y_centers"]),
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

    tag_stats = build_tag_stats(instances_by_split, split_stats,
                                common_w=common_w, common_h=common_h)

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
        "tags": tag_stats,
        "validation": validation.to_dict(),
    }
    raw["image_props"] = image_props
    raw["validation_log"] = validation.sorted_log()
    return report, raw


# ===== JSON OUTPUT =====

def write_issue_report(report, raw):
    """Write the full annotation-issue list as CSV.

    The summary in dataset_analysis_report.json caps examples at
    MAX_ISSUE_EXAMPLES per type; this is every offending row, so it can be
    worked through as a fix list or diffed between dataset revisions.

    CSV only, by design: the per-type counts already live in the validation
    block of dataset_analysis_report.json, so a second JSON of the same rows
    was redundant, and a bar chart of a list this short said less than the
    list itself. Returns a 1-tuple — callers iterate it.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log = raw["validation_log"]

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
    return (csv_path,)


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
        # Type 42 (TrueType), not the matplotlib default Type 3. Moot while
        # figures ship as PNG -- a raster embeds no fonts -- but it costs
        # nothing and means flipping VECTOR_FIGURES cannot silently introduce
        # Type 3 fonts, which CVPR/ICCV/WACV reject at camera-ready.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# PNG at FIGURE_DPI is the paper format. Once the figures were re-authored near
# their final column width they stopped being downscaled hard, and 300 DPI at a
# 0.7-0.85 downscale lands at 365-430 effective DPI on the page -- comfortably
# past the 300 print standard, and the same raster the HTML/Markdown reports
# need anyway. Vector PDF is one flag away if a venue ever asks for it; it buys
# sharpness only under deep zoom, and costs ~9x the file size on the photo
# montage, which is a raster either way.
FIGURE_DPI = 300
VECTOR_FIGURES = False


def _save(fig, name, data, pad_inches=None):
    """Save a figure as PNG (+ optional vector PDF) and a companion JSON.

    `pad_inches` overrides the border savefig leaves outside the tight bounding
    box (matplotlib's default is 0.1in). Plots want that default -- their tick
    labels sit right at the edge of the box. The photo montage does not: 0.1in of
    white on a figure whose whole job is image area is 0.1in of image area given
    away, and the float already has the caption's leading below it.
    """
    png_path = FIGURE_DIR / f"{name}.png"
    json_path = FIGURE_DIR / f"{name}.json"
    pdf_path = FIGURE_DIR / f"{name}.pdf"
    pad = {} if pad_inches is None else {"pad_inches": pad_inches}
    fig.savefig(png_path, dpi=FIGURE_DPI, bbox_inches="tight", **pad)
    if VECTOR_FIGURES:
        fig.savefig(pdf_path, bbox_inches="tight", **pad)
    elif pdf_path.exists():
        # Self-correcting: a stale PDF from a previous VECTOR_FIGURES run would
        # otherwise keep winning, because pdflatex prefers .pdf over .png for an
        # extensionless \includegraphics -- the paper would silently ship the
        # older figure.
        pdf_path.unlink()
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)
    return png_path


# Figures that were dropped because a table now carries their numbers in full.
# Their PNG/JSON linger in fig/dataset/ from earlier runs, and a stale artefact
# is worse than a missing one: it still resolves in \includegraphics, so the
# paper would keep compiling against numbers no longer regenerated.
RETIRED_ARTEFACTS = (
    "class_distribution_overall",
    "class_distribution_by_split",
    "annotation_coverage",
    "bbox_dimension_distributions",
    "bbox_aspect_ratio_by_class",
    "objects_per_image",
    "image_file_size_distribution",
    # Per-class area distribution: mean±std, median, range and the small/medium/
    # large split are all columns of table_class_geometry. The box plot added
    # quartiles and outliers on top of that, which was not worth ~100pt of
    # column height on a page-limited submission.
    "bbox_area_by_class",
    # Superseded by the class_cooccurrence_matrix figure, whose annotated cells
    # carry every number this table did.
    "table_class_cooccurrence",
)


def _prune_retired_artefacts():
    """Delete artefacts of figures this script no longer generates."""
    removed = []
    for stem in RETIRED_ARTEFACTS:
        for suffix in (".pdf", ".png", ".json", ".tex"):
            path = FIGURE_DIR / f"{stem}{suffix}"
            if path.exists():
                path.unlink()
                removed.append(path.name)
    if removed:
        print(f"  pruned {len(removed)} retired artefact(s): {', '.join(removed)}")
    return removed


def _tex_escape(value):
    """Escape a cell value for LaTeX, and map the unicode we actually emit."""
    s = str(value)
    s = s.replace("\\", "\x00")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    s = (s.replace("\x00", r"\textbackslash{}")
          .replace("±", r"$\pm$").replace("²", r"$^2$")
          .replace("–", "--").replace("—", "---"))
    return s


def _latex_table(name, columns, rows, align=None):
    """Write a booktabs `tabular` beside the PNG/JSON, for the paper to \\input.

    Only the tabular is emitted -- no float, no caption, no label. The numbers
    are the generator's job; the float placement, the sizing and above all the
    caption are the author's, because a caption has to make an argument and a
    script cannot. This is what stops the paper re-keying values by hand, which
    is where a statistics section silently goes wrong: a mistyped std raises no
    error anywhere.
    """
    if align is None:
        align = "l" + "r" * (len(columns) - 1)
    body = [" & ".join(_tex_escape(c) for c in r) + r" \\" for r in rows]
    lines = [
        f"% {name} -- generated by dataset_analysis.py; do not edit by hand.",
        f"% Source of record: {FIGURE_DIR.name}/{name}.json",
        "% Wrap in your own table/table* float and write the caption there.",
        r"\begin{tabular}{@{}" + align + r"@{}}",
        r"\toprule",
        " & ".join(r"\textbf{" + _tex_escape(c) + "}" for c in columns) + r" \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    tex_path = FIGURE_DIR / f"{name}.tex"
    tex_path.write_text("\n".join(lines) + "\n")
    return tex_path


def _style_boxplot(bp, colors, hatch=None, edgecolors=None):
    """Colour a boxplot's boxes and mute its whiskers.

    `hatch` and `edgecolors` exist for the season figure, which needs two boxes
    per class distinguished without spending a second colour channel: colour
    stays bound to class (as in every other figure and both tables), and season
    is carried by fill texture instead.
    """
    for i, (patch, color) in enumerate(zip(bp["boxes"], colors)):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor(edgecolors[i] if edgecolors else "#fcfcfb")
        if hatch:
            patch.set_hatch(hatch)
    for element in ("whiskers", "caps"):
        for line in bp[element]:
            line.set_color("#898781")
    for line in bp["medians"]:
        line.set_color("#0b0b0b")
        line.set_linewidth(1.5)


def generate_figures(report, raw):
    """Render figures and tables into paper/fig/dataset/.

    Three plots and four tables. Plots get PNG + JSON; tables additionally get a
    booktabs `.tex` for the paper to \\input. Artefacts of retired figures are
    pruned first so a stale PNG cannot keep resolving in \\includegraphics.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    _prune_retired_artefacts()
    _apply_style()

    blue_ramp = LinearSegmentedColormap.from_list(
        "viz_blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#184f95", "#0d366b"])

    figures = []

    cls_arr = np.array(raw["class_ids"])
    present_ids = sorted(set(raw["class_ids"]))

    def values_for(key, cid):
        m = cls_arr == cid
        return np.array([v for v, keep in zip(raw[key], m) if keep and v is not None],
                        dtype=float)

    # Seven figures of the original set are gone. Each plotted
    # numbers that a table now carries in full, and on a page-limited submission
    # a figure costs ~100pt of column height where a table column costs a few pt:
    #
    #   class_distribution_overall  -> table_dataset_composition (counts + share)
    #   class_distribution_by_split -> table_dataset_composition (per-class/split)
    #   annotation_coverage         -> table_dataset_composition (annot./bkgd.)
    #   bbox_dimension_distributions-> table_class_geometry (mean/std/median/range)
    #   bbox_aspect_ratio_by_class  -> table_class_geometry (Ratio rows)
    #   bbox_area_by_class          -> table_class_geometry (Area rows + S/M/L)
    #   objects_per_image           -> one overview row (objects per image)
    #   image_file_size_distribution-> one overview row (file size min/avg/max)
    #
    # What survives is what a table states poorly or not at all: a joint
    # distribution (scatter), a spatial pattern (heatmap), and a conditional
    # asymmetry (co-occurrence matrix). The JSON companions of the removed
    # figures disappear with them; the underlying numbers all remain in
    # dataset_analysis_report.json.

    # 1. Width vs height scatter, coloured by class (identity -> categorical).
    # The joint distribution: no table shows whether the classes separate.
    #
    # Authored at ~2.4in, not 7.5in. A figure shrunk into a paper column shrinks
    # its type by the same factor, so a 7.5in canvas at 11pt reaches the page at
    # ~3pt. Sizing the canvas near its final width and setting type explicitly is
    # the only thing that fixes that -- see the co-occurrence panel.
    # Palette: the fixed 3-slot categorical order, validated for an all-pairs
    # form (scatter) at light-mode surface -- worst CVD dE 9.1 (>= 8 target),
    # worst normal-vision dE 22.9 (>= 15 floor). Two slots sit below 3:1 against
    # the surface, which obligates visible labels: the legend below and the
    # per-class table are that mitigation, so it is discharged, not ignored.
    fig, ax = plt.subplots(figsize=(2.4, 2.1))
    w_arr = np.array(raw["widths_px"])
    h_arr = np.array(raw["heights_px"])
    for cid in present_ids:
        m = cls_arr == cid
        # Small, alpha-blended, no edge: 1,091 points in a 145pt-wide panel is a
        # dense field, and an outline on every dot would fill it in solid.
        ax.scatter(w_arr[m], h_arr[m], s=5, alpha=0.55, color=class_color(cid),
                   edgecolors="none", label=class_name(cid))
    ax.set_xlabel("Width (px)", fontsize=10)
    ax.set_ylabel("Height (px)", fontsize=10)
    ax.tick_params(labelsize=9.5, length=0)
    # Full class names here, not the R/T/X used on the matrix and in the tables:
    # this is the one panel with room for them, and spelling them out once means
    # the strip carries its own key without the reader going to the caption.
    # Single column, top right -- the sparse corner of this distribution.
    ax.grid(True)
    if h_arr.size:
        ax.set_ylim(bottom=0, top=float(h_arr.max()) * 1.05)
    legend = ax.legend(frameon=False, markerscale=2.2, fontsize=8,
                       loc="upper right", ncol=1, handletextpad=0.2,
                       borderpad=0.0, labelspacing=0.3, borderaxespad=0.2)
    # Then lift the ceiling until the legend box is measurably clear of every
    # point, rather than guessing a multiplier that breaks when the labels,
    # the font size or the data range change.
    if _clear_legend(ax, legend, w_arr, h_arr) >= 24:
        print("  warning: scatter legend still overlaps points after 24 lifts; "
              "shorten the labels or move the legend outside the axes.")
    figures.append(_save(fig, "bbox_width_height_scatter",
                         {"chart": "scatter", "x": "width_px", "y": "height_px",
                          "points_by_class": {
                              class_name(cid): {
                                  "width_px": [round(float(v), 2) for v in w_arr[cls_arr == cid]],
                                  "height_px": [round(float(v), 2) for v in h_arr[cls_arr == cid]],
                              } for cid in present_ids}}))
    plt.close(fig)

    # 2. Class co-occurrence matrix. Six unique numbers, so a table would
    # normally win -- but the cells are annotated with their counts, which makes
    # this figure a superset of the table it replaces, and the asymmetry it
    # exposes is the point: x_intersection shares a frame with a roundabout in
    # 86% of the images it appears in, so the classes are nowhere near
    # independently sampled. That reads instantly off a matrix and not at all
    # off a list of pairs.
    names = [class_name(cid) for cid in present_ids]
    abbrev = class_abbrev_map(names)
    short = [abbrev[n] for n in names]
    legend = class_abbrev_legend(names, abbrev)
    k = len(present_ids)
    matrix = np.zeros((k, k), dtype=int)
    index = {cid: i for i, cid in enumerate(present_ids)}
    for key, count in raw["cooccurrence"].items():
        a, b = (int(v) for v in key.split(","))
        if a in index and b in index:
            matrix[index[a], index[b]] = count
            matrix[index[b], index[a]] = count
    # Colour encodes the ROW-CONDITIONAL SHARE, not the raw count. Three reasons:
    # the counts are symmetric so colouring them wastes half the matrix; the
    # share is the asymmetric quantity and therefore the finding (86% one way,
    # 57% the other); and a 0-100% scale is self-describing where a count scale
    # is not. The diagonal is a *different quantity* -- images containing the
    # class at all, 100% by definition -- so it is masked out of the ramp
    # entirely rather than saturating it. One scale, one meaning.
    share = np.full((k, k), np.nan)
    for i in range(k):
        for j in range(k):
            if i != j and matrix[i, i]:
                share[i, j] = matrix[i, j] / matrix[i, i] * 100
    masked = np.ma.masked_invalid(share)
    ramp = blue_ramp.copy()
    ramp.set_bad("#f0efec")  # neutral: reads as "not on this scale"
    # Chrome is stripped to the grid, the R/T/X ticks, the counts, and one thin
    # scale. No suptitle, no axis titles, no in-figure key -- the caption carries
    # all three for free, and every one of them was taking width from the cells.
    #
    # The scale is the one piece that has to stay. Cells print the COUNT, but
    # colour encodes the SHARE, so the coloured quantity appears nowhere as a
    # number: without a scale the two "181" cells differ in colour with nothing
    # to say by how much. (When cells carried "n / pct" the bar was redundant and
    # was correctly dropped; removing the percentages puts it back.) It is kept
    # as narrow as a readable tick allows.
    fig, ax = plt.subplots(figsize=(2.5, 2.15))
    # 2px surface gap between cells, per the mark spec -- no borders around marks.
    mesh = ax.pcolormesh(np.arange(k + 1), np.arange(k + 1), masked, cmap=ramp,
                         vmin=0, vmax=100, edgecolors="#fcfcfb", linewidth=2)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ticks = np.arange(k) + 0.5
    ax.set_xticks(ticks); ax.set_xticklabels(short, fontsize=11)
    ax.set_yticks(ticks); ax.set_yticklabels(short, fontsize=11)
    ax.tick_params(length=0, pad=2)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(k):
        for j in range(k):
            if i == j:
                # The class's own image count. Grey, off the colour scale, and
                # in muted ink -- three signals that it is a different quantity
                # from its neighbours, so it needs no word to say so.
                text, color = f"{matrix[i, i]:,}", "#898781"
            else:
                # A label inside a coloured fill is the one case where text
                # takes its colour from the mark's luminance rather than an ink
                # token. The switch is at 70, not the midpoint: the ramp only
                # clears 4.5:1 against white above roughly step 500, so a 57%
                # cell still wants dark ink.
                text = f"{matrix[i, j]:,}"
                color = "#ffffff" if share[i, j] >= 70 else "#0b0b0b"
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center",
                    fontsize=9, color=color)
    cbar = fig.colorbar(mesh, ax=ax, fraction=0.040, pad=0.04, ticks=[0, 50, 100])
    cbar.ax.set_yticklabels(["0", "50", "100%"], fontsize=9)
    cbar.ax.tick_params(length=0, pad=2)
    cbar.outline.set_visible(False)
    figures.append(_save(fig, "class_cooccurrence_matrix",
                         {"chart": "matrix", "measure": "images",
                          "classes": short, "classes_full": names,
                          "legend": legend, "matrix": matrix.tolist(),
                          "row_conditional_share_pct": [
                              [None if i == j else round(float(share[i, j]), 1)
                               for j in range(k)] for i in range(k)],
                          "note": "Axis labels are abbreviated; `legend` and "
                                  "`classes_full` give the full names, in the "
                                  "same order as `classes` and the matrix rows/"
                                  "columns. `matrix` diagonal = images "
                                  "containing the class; off-diagonal = images "
                                  "containing both, and is symmetric. Colour "
                                  "encodes `row_conditional_share_pct` = "
                                  "matrix[i][j] / matrix[i][i], which is NOT "
                                  "symmetric; the diagonal is excluded from the "
                                  "colour scale because it is a different "
                                  "quantity (100% by definition)."}))
    plt.close(fig)

    # 3. Box-centre spatial heatmap (where objects sit in the frame). The
    # numeric summary lives in bounding_boxes.center_{x,y} / center_band_*_pct,
    # but the figure stays: the numbers say the prior is horizontal, the picture
    # says it is a single band at x ~ 0.5 rather than, say, two lobes.
    ip = report["image_properties"]
    frame_w = ip["width"]["median"] or 1
    frame_h = ip["height"]["median"] or 1
    frame_aspect = frame_h / frame_w
    ny = 12
    nx = max(int(round(ny / frame_aspect)), 12)
    xc = np.array(raw["x_centers"])
    yc = np.array(raw["y_centers"])
    heat, xedges, yedges = np.histogram2d(xc, yc, bins=[nx, ny], range=[[0, 1], [0, 1]])
    # Authored near final width (~2.9in) with explicit type, same reasoning as
    # the scatter. The colourbar stays where the co-occurrence matrix dropped
    # its own: here colour is the ONLY encoding -- the cells carry no numbers --
    # so removing the scale legend would leave the panel unreadable.
    fig, ax = plt.subplots(figsize=(2.9, 1.85))
    im = ax.imshow(heat.T, origin="upper", extent=[0, 1, 1, 0],
                   cmap=blue_ramp, interpolation="nearest", aspect=frame_aspect)
    ax.set_xlabel("x centre", fontsize=9)
    ax.set_ylabel("y centre", fontsize=9)
    ax.tick_params(labelsize=8.5, length=0)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03,
                        ticks=[0, int(heat.max())])
    cbar.set_label("instances", fontsize=9, color="#52514e")
    cbar.ax.tick_params(labelsize=8.5, length=0)
    cbar.outline.set_visible(False)
    figures.append(_save(fig, "object_center_heatmap",
                         {"chart": "heatmap_2d", "x": "center_x", "y": "center_y",
                          "note": "grid matches the frame aspect ratio",
                          "x_edges": [round(e, 4) for e in xedges.tolist()],
                          "y_edges": [round(e, 4) for e in yedges.tolist()],
                          "counts": heat.astype(int).tolist()}))
    plt.close(fig)

    # Tables: composition, size categories, per-class geometry.
    # 4. Instance scale by class and capture season: the distributions behind
    # the season medians in the composition table.
    add_season_scale_figure(figures, plt, raw)

    add_table_figures(figures, report, raw, plt)

    add_sample_montage(figures, plt)

    return figures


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


def image_tags():
    """stem -> [tag, ...] from data/tags.json, or {} when it has not been written.

    These are the Roboflow project's image tags (summer/winter, bg, crosswalk,
    issue, ...). A version export does not carry them, so dataset_prepare.py
    writes them out separately; see its TAGS_PATH.
    """
    if not TAGS_PATH.exists():
        return {}
    try:
        payload = json.loads(TAGS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload.get("tags", {})


def tag_source():
    """Where season/tag information came from, for report provenance."""
    if season_map_from_tags():
        return str(TAGS_PATH.relative_to(ROOT_DIR))
    if season_map_from_sidecars():
        return "archive/**/ingest_log.csv"
    return "none"


def season_map_from_tags():
    """stem -> season, from the Roboflow tags.

    A stem tagged both summer and winter is dropped rather than resolved: the
    tags disagree and there is no basis here for picking one.
    """
    mapping = {}
    for stem, tags in image_tags().items():
        found = sorted(set(SEASONS) & set(tags))
        if len(found) == 1:
            mapping[stem] = found[0]
    return mapping


def season_map_from_sidecars():
    """stem -> capture season, from the ingest_log.csv sidecars under archive/."""
    mapping = {}
    if not ARCHIVE_DIR.exists():
        return mapping
    for log in ARCHIVE_DIR.rglob("ingest_log.csv"):
        # The season is the archive sub-tree the run wrote into, e.g.
        # archive/winter/winter/ingest_log.csv -> winter.
        parts = {p.lower() for p in log.relative_to(ARCHIVE_DIR).parts}
        season = next((s for s in SEASONS if s in parts), None)
        if season is None:
            continue
        try:
            with open(log, newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("stem"):
                        mapping[row["stem"]] = season
        except (OSError, csv.Error):
            continue
    return mapping


def season_map():
    """stem -> capture season, preferring the Roboflow tags over the sidecars.

    Returns {} when neither source covers the data, which is the honest answer:
    guessing a season from a filename would be fabrication.
    """
    return season_map_from_tags() or season_map_from_sidecars()


def _select_montage_samples(per_class=2):
    """Pick `per_class` frames per class for the montage.

    Two properties matter more than object count, and the previous greedy
    "most uncovered classes, then most objects" rule delivered neither:

    1. *Site diversity.* Once every class was covered the key collapsed to
       "most objects", and because the candidate list is in filename order and
       Python's sort is stable, that returned consecutive frames from whichever
       site was busiest -- five of six panels came from one roundabout at
       0253-0258. Consecutive stems are the same site seconds apart, so the
       figure showed one intersection six times. Here each pick is scored on its
       stem distance from frames already chosen, so panels spread across sites.

    2. *Season coverage*, when the data can supply it. Frames are grouped by
       season and drawn round-robin over the tagged seasons, so a class with both
       seasons available contributes one of each before it contributes a second
       of either. Untagged frames are only drawn once the tagged buckets run dry.

    Returns [(img, split, class_id, season|None), ...] ordered class-major.
    """
    seasons = season_map()
    by_class = defaultdict(list)
    for split in SPLITS:
        labels_dir = resolve_split_dir(split) / "labels"
        for img in list_images(split):
            label = labels_dir / f"{img.stem}.txt"
            if not label.exists():
                continue
            instances, _ = parse_label_file(label, split)
            if not instances:  # skip background-only frames for the montage
                continue
            counts = Counter(i.class_id for i in instances)
            for cid in counts:
                by_class[cid].append((img, split, cid, seasons.get(img.stem),
                                      counts[cid]))

    def stem_number(entry):
        return int(entry[0].stem) if entry[0].stem.isdigit() else 0

    chosen, used_images = [], set()
    for cid in sorted(by_class):
        # A frame holding two classes qualifies for both columns; showing it
        # twice would read as a duplicate panel, so first column to claim it wins.
        pool = [e for e in by_class[cid] if e[0] not in used_images]
        # Round-robin across seasons so both are represented where they exist.
        buckets = defaultdict(list)
        for entry in pool:
            buckets[entry[3]].append(entry)
        order = [s for s in SEASONS if s in buckets]
        # Untagged frames are a last resort, drawn only once every tagged season
        # is exhausted. Putting them in the same round-robin as the seasons spent
        # a whole row on them at per_class=3 -- there are four such frames in the
        # dataset, so that row said nothing about season, which is what the rows
        # are for. With two seasons tagged and three rows the draw is
        # summer, winter, summer: a repeat of the larger season, not a filler row.
        fallback = [k for k in buckets if k not in SEASONS]
        picked = []
        for keys in (order, fallback):
            while len(picked) < per_class and any(buckets[k] for k in keys):
                for key in keys:
                    if len(picked) >= per_class or not buckets[key]:
                        continue
                    taken = {stem_number(e) for e in picked + chosen}
                    # Farthest stem from anything already shown = most likely a
                    # different site; instance count only breaks ties.
                    best = max(buckets[key], key=lambda e: (
                        min((abs(stem_number(e) - t) for t in taken), default=10**6),
                        e[4]))
                    buckets[key].remove(best)
                    picked.append(best)
                    used_images.add(best[0])
        chosen.extend(picked)
    return [(img, split, cid, season) for img, split, cid, season, _ in chosen]


def _render_table(figures, plt, name, title, columns, rows, data, note=None,
                  col_widths=None, tex_align=None):
    """Render a table as PNG + companion JSON + a booktabs `.tex`.

    Three artefacts, three jobs. The JSON is the source of record. The `.tex`
    is what the paper `\\input`s -- never the PNG: a screenshot of a table
    scaled to a 237pt column is unreadable in print, unsearchable, unselectable
    and set in the wrong font. The PNG exists only for the HTML/Markdown
    preview reports, where it is the right artefact.

    Column widths are proportional to the widest cell in each column rather
    than uniform: matplotlib's default splits the axes evenly, which clips long
    categorical labels (a class named "t_intersection" lost its tail) while
    leaving numeric columns half empty. The figure width follows the same
    character budget so cells stay tight at any number of columns.
    """
    body = [[str(c) for c in r] for r in rows]
    if col_widths is None:
        chars = [max(len(str(columns[i])), max((len(r[i]) for r in body), default=0))
                 for i in range(len(columns))]
        total_chars = sum(chars) or 1
        col_widths = [c / total_chars for c in chars]
    else:
        total_chars = sum(len(str(c)) for c in columns)

    n_rows = len(rows) + 1
    fig_w = max(3.4, 0.098 * total_chars + 0.7)
    fig_h = 0.34 * n_rows + (0.5 if title else 0.2) + (0.32 if note else 0.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    table = ax.table(cellText=body, colLabels=columns, cellLoc="center",
                     loc="center", colWidths=col_widths)
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 1.35)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#c3c2b7")
        cell.set_linewidth(0.5)
        if r == 0:                                  # header
            cell.set_facecolor("#0b0b0b")
            cell.set_text_props(color="#ffffff", fontweight="bold")
        else:
            # Zebra striping survives greyscale printing, unlike a colour key.
            cell.set_facecolor("#ffffff" if r % 2 else "#f4f3ef")
            cell.set_text_props(color="#0b0b0b")
        if c == 0:
            cell.set_text_props(ha="left", fontweight="bold")
            cell.PAD = 0.04

    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", color="#0b0b0b", pad=10)
    if note:
        # Wrap to the figure width so a long threshold note cannot stretch the
        # PNG far wider than the table it annotates.
        wrapped = "\n".join(textwrap.wrap(note, width=int(fig_w * 15)))
        ax.annotate(wrapped, xy=(0.5, -0.04), xycoords="axes fraction", ha="center",
                    va="top", fontsize=7.5, color="#52514e")
    fig.tight_layout()
    figures.append(_save(fig, name, data))
    _latex_table(name, columns, rows, align=tex_align)
    plt.close(fig)


def add_season_scale_figure(figures, plt, raw):
    """Instance-area distribution per class, split by capture season.

    This is the one claim the composition table asserts but cannot show. The
    table has room for one median per season, so "summer boxes are larger, and
    the gap holds within every class" arrives as a summary statistic the reader
    has to trust. Here the distributions are drawn per class, which both
    supports the claim and qualifies it: the gap is 1.8x on roundabout and 1.5x
    on t_intersection, but x_intersection is 1.1x -- inside the spread, so the
    class that is already hardest to detect is the one where season buys least.
    A reader cannot get that from two medians.

    Season is a confound for any season-conditioned detection result: winter
    frames were flown higher, so a winter AP drop is partly a small-object
    problem rather than an appearance problem. That is an argument about
    distributions, so it needs the distributions.

    Colour stays bound to class -- the same three-slot palette the montage,
    scatter and both tables use -- and season is carried by fill texture, so the
    figure adds a factor without adding a colour vocabulary to learn.
    """
    areas = np.array(raw["areas"], dtype=float) * 100.0  # % of frame
    cls = np.array(raw["class_ids"])
    seas = np.array(raw["seasons"], dtype=object)
    present = [c for c in sorted(set(cls.tolist())) if 0 <= c < len(CLASS_NAMES)]
    # Only the tagged seasons get a box. `untagged` is 4 frames / 8 instances --
    # too few for a quartile, and drawing one anyway would imply a third
    # population the data cannot support.
    shown = [s for s in SEASONS if (seas == s).sum() > 0]
    if not present or len(shown) < 2:
        return

    fig, ax = plt.subplots(figsize=(3.6, 2.34))
    ax.set_yscale("log")
    width = 0.34
    offsets = np.linspace(-width / 2, width / 2, len(shown)) if len(shown) > 1 else [0]
    manifest, group_top = {}, {}
    for si, season in enumerate(shown):
        data, colors = [], []
        for cid in present:
            m = (cls == cid) & (seas == season)
            vals = areas[m]
            data.append(vals)
            colors.append(class_color(cid))
            manifest.setdefault(class_name(cid), {})[season] = {
                "instances": int(m.sum()),
                "median_area_pct": round(float(np.median(vals)), 3) if m.sum() else None,
                "q1_pct": round(float(np.percentile(vals, 25)), 3) if m.sum() else None,
                "q3_pct": round(float(np.percentile(vals, 75)), 3) if m.sum() else None,
            }
        bp = ax.boxplot(data, positions=np.arange(len(present)) + offsets[si],
                        widths=width * 0.85, patch_artist=True, showfliers=False,
                        medianprops={"linewidth": 1.2})
        # Summer solid, winter hatched: texture is the season channel.
        _style_boxplot(bp, colors, hatch=None if si == 0 else "////",
                       edgecolors=None if si == 0 else colors)
        # Tallest drawn element per class, for placing the ratio label and for
        # telling _clear_legend what it must not cover.
        for i, cap in enumerate(bp["caps"][1::2]):
            group_top[i] = max(group_top.get(i, 0), float(cap.get_ydata()[0]))

    # State the finding on the figure: the summer:winter ratio of medians is what
    # the panel exists to show, and it should not have to be measured off a log
    # axis. Each label sits above its own group rather than on one shared line --
    # the groups differ by an order of magnitude, so a shared line would float
    # far above the two smaller classes and leave the panel half empty.
    label_xy = []
    for i, cid in enumerate(present):
        med = [manifest[class_name(cid)][s]["median_area_pct"] for s in shown]
        if all(med):
            y = group_top[i] * 1.35
            ax.text(i, y, f"{med[0] / med[1]:.1f}$\\times$", ha="center",
                    va="bottom", fontsize=9, color="#52514e")
            label_xy.append((i, y))
    ax.set_ylabel("Box area (% of frame)", fontsize=10)
    abbrev = class_abbrev_map([class_name(c) for c in present])
    ax.set_xticks(np.arange(len(present)))
    ax.set_xticklabels([abbrev[class_name(c)] for c in present], fontsize=10)
    ax.tick_params(labelsize=9.5, length=0)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    # Grey swatches, not class colours: the legend explains the texture channel
    # only. Colour is already keyed to class by the x axis and by every other
    # figure, and a coloured swatch here would suggest season had a colour too.
    handles = [
        plt.Rectangle((0, 0), 1, 1, fc="#b8b6ae", ec="#fcfcfb"),
        plt.Rectangle((0, 0), 1, 1, fc="#b8b6ae", ec="#b8b6ae", hatch="////"),
    ]
    legend = ax.legend(handles, [s.capitalize() for s in shown], fontsize=9,
                       frameon=False, loc="upper right", handlelength=1.5,
                       handleheight=0.9, borderpad=0.2, labelspacing=0.3)
    fig.tight_layout(pad=0.3)
    # Lift the top until the legend clears both the whisker caps and the ratio
    # labels, measured rather than guessed (see _clear_legend).
    _clear_legend(ax, legend,
                  [x for x, _ in label_xy] + list(group_top.keys()),
                  [y for _, y in label_xy] + list(group_top.values()))
    figures.append(_save(fig, "season_instance_scale",
                         {"chart": "grouped_boxplot",
                          "x": "class", "y": "bbox_area_pct_of_frame",
                          "group": "capture_season", "y_scale": "log",
                          "note": "whiskers 1.5 IQR, outliers hidden; untagged "
                                  "frames excluded (8 instances). "
                                  + class_abbrev_legend([class_name(c) for c in present]),
                          "seasons_shown": shown,
                          "per_class": manifest}))
    plt.close(fig)


def add_table_figures(figures, report, raw, plt):
    """Emit the tables that replaced four low-density figures.

    split_distribution, class_split_composition, instance_size_categories and
    class_cooccurrence between them plotted about two dozen numbers across four
    half-column figures. As tables the same content costs roughly a quarter of
    the page, which is the whole point on a page-limited submission.
    """
    cd = report["class_distribution"]
    names = list(cd)
    geo = report["class_geometry"]["per_class"]

    # --- 1. Dataset composition: splits x (images, coverage, instances/class) -
    # Absorbs both split_distribution (image/instance totals per split) and
    # class_split_composition (per-class instances per split).
    total_images = sum(report["splits"][s]["images"] for s in SPLITS)
    total_inst = sum(report["splits"][s]["total_instances"] for s in SPLITS)
    comp_rows, comp_json = [], {}
    for split in SPLITS:
        s = report["splits"][split]
        per_class = {n: s["instances"][cd[n]["class_id"]] for n in names}
        share = f"{s['images'] / total_images * 100:.1f}%" if total_images else "-"
        comp_rows.append([split.capitalize(), f"{s['images']:,}", share,
                          f"{s['annotated']:,}", f"{s['unannotated']:,}",
                          *[f"{per_class[n]:,}" for n in names],
                          f"{s['total_instances']:,}"])
        comp_json[split] = {"images": s["images"], "annotated": s["annotated"],
                            "background": s["unannotated"],
                            "instances_per_class": per_class,
                            "total_instances": s["total_instances"]}
    comp_rows.append(["Total", f"{total_images:,}", "100.0%",
                      f"{sum(report['splits'][s]['annotated'] for s in SPLITS):,}",
                      f"{sum(report['splits'][s]['unannotated'] for s in SPLITS):,}",
                      *[f"{cd[n]['count']:,}" for n in names], f"{total_inst:,}"])
    _render_table(
        figures, plt, "table_dataset_composition", "Dataset composition by split",
        ["Split", "Images", "Share", "Annot.", "Bkgd."] + names + ["Instances"],
        comp_rows,
        {"table": "dataset_composition", "classes": names, "per_split": comp_json,
         "totals": {"images": total_images, "instances": total_inst,
                    "instances_per_class": {n: cd[n]["count"] for n in names}}})

    # --- 1b. Capture season --------------------------------------------------
    # The paper's headline claim is multi-season coverage, and until this table
    # existed nothing in it quantified the seasons. Two columns earn their space
    # beyond the plain counts: Bkgd., because the negatives are not spread evenly
    # across seasons, and Med. area, because the seasons differ in instance scale
    # and any season-conditioned result has to be read against that.
    tags = report.get("tags", {})
    if tags.get("per_season"):
        season_rows, season_json = [], {}
        for season, d in tags["per_season"].items():
            median_area = d.get("median_area")
            season_rows.append([
                season.capitalize(), f"{d['images']:,}", f"{d['image_pct']:.1f}%",
                f"{d['annotated_images']:,}", f"{d['background_images']:,}",
                *[f"{d['per_split'].get(s, 0):,}" for s in SPLITS],
                *[f"{d['instances'].get(n, 0):,}" for n in names],
                f"{d['total_instances']:,}",
                f"{median_area * 100:.2f}%" if median_area else "-",
            ])
            season_json[season] = d
        _render_table(
            figures, plt, "table_capture_season", "Dataset composition by capture season",
            ["Season", "Images", "Share", "Annot.", "Bkgd."]
            + [s.capitalize() for s in SPLITS] + names + ["Instances", "Med. area"],
            season_rows,
            {"table": "capture_season", "classes": names,
             "source": tags.get("source"),
             "covered_images": tags.get("covered_images"),
             "uncovered_images": tags.get("uncovered_images"),
             "per_season": season_json, "other_tags": tags.get("other_tags", {})},
            note=f"Season source: {tags.get('source')}; covers "
                 f"{tags.get('covered_images', 0):,} of "
                 f"{tags.get('covered_images', 0) + tags.get('uncovered_images', 0):,} images. "
                 "Med. area is the median box area over the season's instances, as a "
                 "share of the frame; per-class medians are in the JSON.")

    # --- 2. Instance size categories per class -------------------------------
    thresholds = report["class_geometry"]["size_category_thresholds"]
    size_rows, size_json = [], {}
    for n in names:
        cats = geo[n]["size_categories"]
        total = sum(cats.values()) or 1
        size_rows.append([n, *[f"{cats[c]:,} ({cats[c] / total * 100:.0f}%)"
                               for c in SIZE_CATEGORIES], f"{sum(cats.values()):,}"])
        size_json[n] = {"counts": dict(cats), "total": sum(cats.values())}
    _render_table(
        figures, plt, "table_instance_size_categories", "Instance size categories by class",
        ["Class"] + [c.capitalize() for c in SIZE_CATEGORIES] + ["Total"],
        size_rows,
        {"table": "instance_size_categories", "classes": names,
         "thresholds": thresholds, "per_class": size_json},
        note="Size = share of frame area; thresholds " + ", ".join(
            f"{k}: {v}" for k, v in thresholds.items()) if isinstance(thresholds, dict) else None)

    # --- 2b. Per-class bounding-box geometry ---------------------------------
    # Mean±std, median and range for every metric, per class. This is the table
    # the paper's geometry section is written from: medians alone cannot support
    # a dispersion claim ("x_intersection varies more in aspect than roundabout"),
    # and that claim is most of what the taxonomy argument rests on.
    #
    # Normalised (0-1) units throughout, matching the frame-relative S/M/L
    # thresholds and the area column. Aspect is normalised w/h, NOT pixel w/h --
    # the two differ by the frame aspect (1.5 here), so a reader comparing this
    # against aspect_px elsewhere would otherwise read an error. Pixel medians
    # are in the JSON for anyone who wants ground-sample intuition.
    metrics = [("width", "Width"), ("height", "Height"),
               ("area", "Area"), ("aspect", "Ratio")]

    def geo_block(label_first, stats_for):
        """Four metric rows for one class; the class label leads the block."""
        block = []
        for j, (key, name) in enumerate(metrics):
            s = stats_for(key)
            block.append([
                label_first if j == 0 else "", name,
                f"{s['mean']:.3f} ± {s['std']:.3f}", f"{s['median']:.3f}",
                f"{s['min']:.3f}–{s['max']:.3f}",
            ])
        return block

    # Full class names in the key column. They were abbreviated when the table
    # also carried an S/M/L column and overran the paper's 237pt measure; with
    # that column gone the width is there, and a spelled-out name needs no key.
    #
    # S/M/L was dropped because it is a 3-bin discretisation of the Area rows
    # directly above it -- and a degenerate one: 6 of 1,091 instances (0.6%) are
    # "small", so the first bin is empty by construction and the other two just
    # restate that roundabouts are big and x_intersections are not, which the
    # order-of-magnitude gap in median Area already says. The counts stay in the
    # JSON and in table_instance_size_categories for anyone who wants them.
    geo_rows, geo_json = [], {}
    for n in names:
        geo_rows += geo_block(n, lambda key, n=n: geo[n][key])
        geo_json[n] = {"instances": geo[n]["instances"],
                       "size_categories": dict(geo[n]["size_categories"]),
                       **{key: geo[n][key] for key, _ in metrics}}
    bb = report["bounding_boxes"]
    all_cats = {c: sum(geo[n]["size_categories"][c] for n in names)
                for c in SIZE_CATEGORIES}
    # The global block reads aspect from "aspect_ratio"; per-class uses "aspect".
    geo_rows += geo_block("All",
                          lambda key: bb["aspect_ratio"] if key == "aspect" else bb[key])
    _render_table(
        figures, plt, "table_class_geometry", "Bounding-box geometry by class",
        ["Class", "Metric", "Mean ± Std", "Median", "Range"],
        geo_rows,
        {"table": "class_geometry", "unit": "normalised (fraction of frame)",
         "aspect_convention": "normalised width / normalised height",
         "size_category_thresholds": report["class_geometry"]["size_category_thresholds"],
         "per_class": geo_json,
         "all": {("aspect_ratio" if key == "aspect" else key):
                 (bb["aspect_ratio"] if key == "aspect" else bb[key])
                 for key, _ in metrics},
         "size_categories_all": all_cats},
        note="Normalised units (fraction of frame); Ratio is normalised w/h, "
             "which differs from pixel w/h by the frame aspect.",
        tex_align="llccc")

    # Class co-occurrence is a figure now (class_cooccurrence_matrix), not a
    # table: its cells carry the same counts plus the row-conditional
    # percentage, so the matrix is a superset of the table it replaced.


def add_sample_montage(figures, plt, per_class=3):
    """Qualitative figure: real annotated frames with ground-truth boxes drawn.

    Laid out class-major -- one column per class, `per_class` rows -- so the
    grid reads as a taxonomy: each column is what that class looks like, each
    row a different site drawn from a different season where the tags allow.
    With three classes and per_class=3 that is the 3x3 grid.

    Nothing is written on the canvas but the legend under it: the figure prints at
    a 237pt single column, where a per-panel caption or an axis heading lands at
    3-6pt and costs image height to say what the paper's caption says in body
    type. So the class is carried by the box colour, the legend decodes it, and
    the row/column structure is stated in the caption -- with the per-panel
    season, frame ID and split in the companion JSON, which `row_seasons` records
    for the caption to be checked against.

    Boxes carry no text either. The per-box name badges this replaced covered a
    good part of every small x_intersection they sat on.
    """
    from matplotlib.patches import Rectangle

    samples = _select_montage_samples(per_class=per_class)
    if not samples:
        return

    class_ids = sorted({cid for _, _, cid, _ in samples})
    cols = len(class_ids)
    rows = per_class
    # Size each cell from the first frame's aspect so the grid stays proportional.
    first = _load_display(samples[0][0])
    cell_aspect = first.shape[0] / first.shape[1]
    # Canvas 4.0in wide, not the 10in this used to be authored at. The paper prints
    # it at a 237pt single column, so a 10in canvas was downscaled 0.33x and the
    # legend with it -- 9pt reached the page at 3pt. 4.0in lands at the 0.7-0.85
    # downscale the rest of the figures in this file are authored for (see
    # FIGURE_DPI), which keeps the legend near 7pt on the page.
    #
    # Every margin is only what something actually occupies: the legend strip at
    # the bottom, and a hairline elsewhere so the panel spines are not clipped.
    # The height is then solved from the panel geometry rather than guessed, and
    # the margins are set directly instead of by tight_layout, because imshow holds
    # each panel to the frame's aspect: any row whose axes box is taller than
    # width * aspect letterboxes the photo and opens a white band under every panel
    # in it. tight_layout divides the leftovers evenly and knows nothing about the
    # image aspect, which is exactly how those bands appeared. Solving instead means
    # the axes box already has the photo's aspect, so nothing letterboxes and the
    # 9 frames use the whole float -- the point of a qualitative figure in a
    # single column is image area, and text on the canvas is image area spent.
    #
    # The bottom margin is the legend strip: its own height (~0.15in at 8pt) plus
    # the gap that separates it from the last row of panels. Legend text hard
    # against the frames read as a fourth row of the grid, so the gap is the
    # larger half of this number, not a rounding of it.
    MARGINS = {"left": 0.01, "right": 0.01, "top": 0.01, "bottom": 0.36}
    GAP = 0.012  # inter-panel gap, as a fraction of a cell
    fig_w = 4.0
    cell_w = ((fig_w - MARGINS["left"] - MARGINS["right"])
              / (cols + (cols - 1) * GAP))
    cell_h = cell_w * cell_aspect
    fig_h = (rows + (rows - 1) * GAP) * cell_h + MARGINS["top"] + MARGINS["bottom"]
    fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=(fig_w, fig_h))
    fig.subplots_adjust(left=MARGINS["left"] / fig_w,
                        right=1 - MARGINS["right"] / fig_w,
                        top=1 - MARGINS["top"] / fig_h,
                        bottom=MARGINS["bottom"] / fig_h,
                        wspace=GAP, hspace=GAP)

    # Place each sample in its class's column, in pick order down the rows.
    slots, row_of = {}, defaultdict(int)
    for entry in samples:
        cid = entry[2]
        r = row_of[cid]
        row_of[cid] += 1
        if r < rows:
            slots[(r, class_ids.index(cid))] = entry

    # What each row is, from the seasons the row actually holds: unanimous -> that
    # season; disagreeing -> "mixed"; none tagged -> "untagged". Nothing is drawn
    # from this -- it goes into the companion JSON, so the caption's claim about
    # the rows can be checked against the artefact rather than trusted.
    row_seasons = []
    for r in range(rows):
        found = {slots[(r, c)][3] for c in range(cols) if (r, c) in slots}
        tagged = {s for s in found if s}
        if len(tagged) == 1:
            row_seasons.append(tagged.pop())
        elif tagged:
            row_seasons.append("mixed")
        else:
            row_seasons.append("untagged")

    ordered = [slots.get((r, c)) for r in range(rows) for c in range(cols)]
    axes = axes.ravel()
    for ax, entry in zip(axes, ordered):
        if entry is None:
            ax.axis("off")

    used_classes, manifest = set(), []
    for ax, entry in zip(axes, ordered):
        if entry is None:
            continue
        img_path, split, focus_cid, season = entry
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
            x0, y0 = (inst.cx - inst.w / 2) * w, (inst.cy - inst.h / 2) * h
            ax.add_patch(Rectangle((x0, y0), inst.w * w, inst.h * h, fill=False,
                                   edgecolor=class_color(inst.class_id),
                                   linewidth=0.8))
            used_classes.add(inst.class_id)
            boxes.append({"class": class_name(inst.class_id),
                          "bbox": [round(inst.cx, 4), round(inst.cy, 4),
                                   round(inst.w, 4), round(inst.h, 4)]})
        ax.set_xticks([]); ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_edgecolor("#c3c2b7")
        manifest.append({"image": img_path.name, "split": split,
                         "example_of": class_name(focus_cid), "season": season,
                         "instances": boxes})

    # No suptitle: the paper's caption says this, and a title inside the canvas
    # forced the float to crop it back off with a trim= value in bp -- which
    # silently became wrong the moment the output moved from a 200-DPI raster to
    # a vector PDF. Nothing to crop is the only version of that which cannot rot.
    handles = [Rectangle((0, 0), 1, 1, fc=class_color(c), ec="none")
               for c in sorted(used_classes)]
    labels = [class_name(c) for c in sorted(used_classes)]
    # Legend pinned to the floor of the bottom margin reserved for it above, so
    # the gap it leaves under the panels is that margin less the legend's own
    # height. No tight_layout, which would undo the solved margins.
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               frameon=False, fontsize=8, handlelength=1.4, handleheight=0.8,
               columnspacing=1.2, handletextpad=0.5,
               bbox_to_anchor=(0.5, 0.0))
    seasons_shown = sorted({m["season"] for m in manifest if m["season"]})
    figures.append(_save(fig, "sample_annotated_frames",
                         {"chart": "image_montage",
                          "layout": f"{rows} rows x {cols} columns, one row per "
                                    f"capture season, one column per class",
                          "note": "qualitative examples; boxes in YOLO-normalised cx cy w h",
                          "columns": [class_name(c) for c in class_ids],
                          # What the row labels in the figure actually claim, so
                          # the caption can be checked against the artefact.
                          "row_seasons": row_seasons,
                          "seasons_shown": seasons_shown,
                          "season_source": tag_source(),
                          "samples": manifest},
                         pad_inches=0.015))
    if not seasons_shown:
        print("  note: no season tag covers the labelled data — montage rows are "
              "distinct sites, not seasons (see season_map()).")
    plt.close(fig)


# ===== HTML REPORT =====

# Figure display order + human-readable titles/captions for the HTML report.
#
# Tables first, then the three plots that carry something no table can: a joint
# distribution, per-class dispersion with outliers, and a spatial prior. Seven
# earlier figures were dropped because a table already stated their numbers in
# full -- see the note in generate_figures() for the mapping.
FIGURE_META = [
    ("table_dataset_composition", "Dataset composition by split (table)",
     "Images, annotation coverage and per-class instance counts for each split."),
    ("table_capture_season", "Dataset composition by capture season (table)",
     "Images, splits, per-class instances and median box area for each season."),
    ("table_class_geometry", "Bounding-box geometry by class (table)",
     "Mean±std, median and range per metric per class, in normalised units."),
    ("table_instance_size_categories", "Instance size categories (table)",
     "Small / medium / large instances per class, using COCO thresholds scaled to the frame."),
    ("sample_annotated_frames", "Sample annotated frames",
     "Qualitative examples with ground-truth boxes coloured by class."),
    ("bbox_width_height_scatter", "Width vs. height by class",
     "Instance width against height in pixels, coloured by class."),
    ("object_center_heatmap", "Box centre spatial distribution",
     "Where object centres fall within the frame."),
    ("season_instance_scale", "Instance scale by class and season",
     "Box-area distribution per class, summer against winter, with the ratio of "
     "medians; the scale gap is large on roundabout and marginal on "
     "x_intersection."),
    ("class_cooccurrence_matrix", "Class co-occurrence",
     "How often pairs of classes share an image, with the row-conditional share."),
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
        # Tables ship a booktabs .tex as well -- that is what the paper inputs.
        files = f"`{png.name}` + `{stem}.json`"
        if (OUTPUT_DIR / f"{stem}.tex").exists():
            files += f" + `{stem}.tex`"
        rows.append([title, files, f"`{_paper_rel(png)}`"])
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

    # --- Tags / season ------------------------------------------------------
    tags = report.get("tags", {})
    if tags.get("per_season"):
        L.append("## Capture season")
        L.append("")
        L.append(f"Source: `{tags['source']}` — covers {tags['covered_images']:,} of "
                 f"{tags['covered_images'] + tags['uncovered_images']:,} images "
                 f"({tags['uncovered_images']:,} carry no season tag).")
        L.append("")
        classes = [c for c in cd]
        L.append(_md_table(
            ["Season", "Images", "% images", "Annotated", "Background"]
            + [f"{s} images" for s in report["splits"]]
            + [f"{c} inst." for c in classes] + ["Instances"],
            [[season,
              f"{d['images']:,}", f"{d['image_pct']:.2f}%",
              f"{d['annotated_images']:,}", f"{d['background_images']:,}"]
             + [f"{d['per_split'].get(s, 0):,}" for s in report["splits"]]
             + [f"{d['instances'].get(c, 0):,}" for c in classes]
             + [f"{d['total_instances']:,}"]
             for season, d in tags["per_season"].items()]))
        L.append("")
        # Median box area per class per season. The seasons differ in instance
        # scale, not only in appearance, so this is the caveat any
        # season-conditioned detection result has to be read against.
        classes_with_geo = [c for c in classes
                            if any(c in d.get("median_geometry", {})
                                   for d in tags["per_season"].values())]
        if classes_with_geo:
            L.append("Median box area per class, as a share of the frame "
                     "(seasons differ in instance scale, not only appearance):")
            L.append("")
            L.append(_md_table(
                ["Season"] + classes_with_geo + ["Small", "Medium", "Large"],
                [[season]
                 + [f"{d['median_geometry'][c]['area'] * 100:.2f}%"
                    if c in d.get("median_geometry", {}) else "-"
                    for c in classes_with_geo]
                 + [f"{d.get('size_categories', {}).get(cat, 0):,}"
                    for cat in SIZE_CATEGORIES]
                 for season, d in tags["per_season"].items()]))
            L.append("")
        if tags.get("other_tags"):
            L.append("Other tags on these images: "
                     + ", ".join(f"`{t}` ({n:,})" for t, n in tags["other_tags"].items())
                     + ".")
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
    L.append("Box-centre position — the spatial prior the heatmap shows, as numbers:")
    L.append("")
    L.append(_md_table(["Axis", "Mean", "Std", "Median", "Share in middle 20%"],
                       [["centre x", f"{bb['center_x']['mean']:.3f}",
                         f"{bb['center_x']['std']:.3f}", f"{bb['center_x']['median']:.3f}",
                         f"{bb['center_band_x_pct']:.1f}%"],
                        ["centre y", f"{bb['center_y']['mean']:.3f}",
                         f"{bb['center_y']['std']:.3f}", f"{bb['center_y']['median']:.3f}",
                         f"{bb['center_band_y_pct']:.1f}%"]]))
    L.append("")
    L.append("The uniform expectation for a 0.2-wide band is 20%; an axis well "
             "above it carries a prior a detector can exploit.")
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
    # A table, deliberately, not a figure. On a uniform capture set every field
    # here is single-valued, so the chart this replaced was four panels plotting
    # constants — it cost a half-page and carried one row of information. Rows
    # whose spread is zero collapse to the constant; the width/height spread
    # rows appear only on a heterogeneous set, where they earn their space.
    def _tally(counter):
        return ", ".join(f"{k} ({v:,})" for k, v in counter.items())

    res_label = "Resolution" if len(ip["resolutions"]) == 1 else "Resolutions"
    rows = [
        [res_label, _tally(ip["resolutions"])],
        ["Colour mode", _tally(ip["modes"])],
        ["File format", _tally(ip["formats"])],
    ]
    for axis in ("width", "height"):
        stats = ip[axis]
        if stats and stats.get("std", 0):
            rows.append([f"{axis.capitalize()} (px)",
                         f"min {stats['min']:.0f} · median {stats['median']:.0f} · "
                         f"mean {stats['mean']:.1f} ± {stats['std']:.1f} · max {stats['max']:.0f}"])
    rows.append(["File size (KB)",
                 f"min {fs['min']:.1f} · median {fs['median']:.1f} · "
                 f"mean {fs['avg']:.1f} · max {fs['max']:.1f}"])
    rows.append(["Files probed", f"{ip['total_files']:,}"])
    L.append(_md_table(["Property", "Value"], rows))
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
