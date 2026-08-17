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
import math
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
# The ingest_log.csv sidecars under images/ are the older mechanism:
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
# The manifest (per-image season, tags, GPS, altitude) and its reader, from the
# module that writes it — same reasoning as above.
from image_metadata import METADATA_PATH, load_metadata  # noqa: E402
# The raw capture tree is a sibling of codebase/ at the repo root, not a child
# of it: it was codebase/archive/ until it was renamed and moved up one level.
IMAGES_DIR = ROOT_DIR.parent / "images"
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
# Column order for season-crossed figures. Fixed rather than sorted by count so
# the columns do not reshuffle between runs; matches per_season in the tables.
SEASON_ORDER = ("summer", "winter", "autumn")

# Reported in the dataset summary; keep in sync with imgsz in train.py.
TRAINING_RESOLUTION = "640 x 640 pixels (resized)"

# Roboflow stores each box as pixel centre + size rounded to 2 dp. When the size
# has an odd hundredth, half of it needs 3 dp, so a box drawn flush against the
# frame edge round-trips to exactly 0.005 px outside it. Verified against the
# project API: 0191.jpg box 4 is stored y=74.16 h=148.33 on a 640 px frame, i.e.
# a top edge of -0.005 px -- already out of bounds before the export. Fixable
# only by rewriting the annotation in the project and regenerating the version,
# which is not worth it: the error is 1/200 of a pixel and Ultralytics clips it
# at load time. Overflow within half a pixel is therefore treated as that
# artefact and not reported; anything larger is a genuinely mis-drawn box.
EDGE_ROUNDING_TOLERANCE_PX = 0.5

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
# Diverging ramp for signed quantities (residuals, correlations): warm = above
# zero, cool = below, neutral grey at zero so "no effect" reads as nothing. Both
# arms are stepped to the SAME OKLCH lightnesses (0.905/0.764/0.622/0.433), the
# midpoint is a true grey (chroma 0.004), the poles are 257deg vs 25deg apart,
# and every fill takes an ink clearing 4.5:1 for its label (worst 5.07:1).
DIVERGING_STEPS = ["#184f95", "#3987e5", "#86b6ef", "#cde2fb",
                   "#f0efec",
                   "#fad6d2", "#ea9a93", "#d75853", "#892b2a"]
SPLIT_PALETTE = {"train": "#2a78d6", "valid": "#1baf7a", "test": "#eda100"}


def class_name(class_id):
    if 0 <= class_id < len(CLASS_NAMES):
        return CLASS_NAMES[class_id]
    return f"class_{class_id}"


def class_color(class_id):
    return CLASS_PALETTE[class_id % len(CLASS_PALETTE)]


def class_short_label(class_id):
    """Compact row key for a single-column montage (R, T, X, ...)."""
    name = class_name(class_id).split("_", 1)[0]
    return name[:1].upper() or str(class_id)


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


def parse_label_file(path, split, frame_size=None):
    """Parse one YOLO label file into instances plus any per-row issues found.

    Exactly 4 coordinates is a bounding box — the expected form. An even
    coordinate count >= 6 is a polygon: it does not belong in a detection
    dataset, so it is reduced to its extent box and flagged; anything else is
    malformed.

    Issues come back as ``(issue_type, lineno, detail)`` so the caller can emit
    a per-row fix list, not just aggregate counts.

    ``frame_size`` is the (width, height) of the matching image; it turns
    EDGE_ROUNDING_TOLERANCE_PX into normalized units so flush-to-edge rounding
    is separable from a real out-of-frame box. Omitting it means no tolerance.
    """
    instances, issues = [], []
    seen_rows = set()
    stem = path.stem

    tol_x = tol_y = 0.0
    if frame_size:
        frame_w, frame_h = frame_size
        tol_x = EDGE_ROUNDING_TOLERANCE_PX / frame_w if frame_w else 0.0
        tol_y = EDGE_ROUNDING_TOLERANCE_PX / frame_h if frame_h else 0.0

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
            # Record how far outside the frame it lands, per axis. Sub-pixel
            # overflow is Roboflow's flush-to-edge rounding (see
            # EDGE_ROUNDING_TOLERANCE_PX) and is passed over silently; only a
            # box that misses the frame by more than that is a real issue.
            over_x = max(-min(x0, 0.0), max(x1, 1.0) - 1.0)
            over_y = max(-min(y0, 0.0), max(y1, 1.0) - 1.0)
            if over_x > tol_x or over_y > tol_y:
                over = max(over_x, over_y)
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
    # The season x split x class cube is the one cross no table here states: the
    # composition table is season-blind and the season rows below give splits in
    # IMAGES only. Whether the stratified split preserved each season's class mix
    # is a property of that cube alone, so it is accumulated with the rest rather
    # than re-derived from the labels by whatever wants to plot it.
    per_season_classes = defaultdict(Counter)
    per_season_split_classes = defaultdict(lambda: defaultdict(Counter))
    per_season_boxes = Counter()
    per_season_areas = defaultdict(lambda: defaultdict(list))
    per_season_sizes = defaultdict(Counter)
    for split in SPLITS:
        for inst in instances_by_split[split]:
            season = seasons.get(inst.stem, "untagged")
            name = class_name(inst.class_id)
            per_season_classes[season][name] += 1
            per_season_split_classes[season][split][name] += 1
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
            # Dense on purpose -- every split and every class key is always
            # present, so a zero cell reads as a measured zero rather than as a
            # missing key a consumer has to branch on.
            "instances_by_split_class": {
                sp: {name: int(per_season_split_classes[season][sp][name])
                     for name in CLASS_NAMES}
                for sp in SPLITS
            },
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


def build_geography_stats(instances_by_split):
    """Cross-tabulate capture site and flight altitude against splits and classes.

    Both come from the DJI XMP still embedded in the frames, via data/metadata.json.
    Coverage is partial -- 394 of 702 images carry a packet, the rest none at all --
    so `covered_images` is reported alongside and every share below is a share of
    the covered subset. Returns {} when the manifest is absent, which is the honest
    answer rather than a table of zeros.

    Two things here are confounds a season-conditioned result has to be read
    against, which is why they are computed rather than described. Locations span
    splits: the split is stratified on season x foreground/background only, so
    frames of one intersection can sit in both train and test. And the altitude
    bands are not spread evenly across seasons.
    """
    metadata = load_metadata()
    if not metadata:
        return {}

    on_disk = {split: {p.stem for p in list_images(split)} for split in SPLITS}
    all_stems = set().union(*on_disk.values()) if on_disk else set()
    rows = {stem: row for stem, row in metadata.items() if stem in all_stems}
    if not rows:
        return {}

    per_location_classes = defaultdict(Counter)
    per_band_classes = defaultdict(Counter)
    for split in SPLITS:
        for inst in instances_by_split[split]:
            row = rows.get(inst.stem)
            if row is None:
                continue
            name = class_name(inst.class_id)
            per_location_classes[row["location_id"]][name] += 1
            per_band_classes[row["alt_band"]][name] += 1

    def bucket(key, class_counts):
        out = {}
        for value in sorted({row[key] for row in rows.values()}):
            stems = [stem for stem, row in rows.items() if row[key] == value]
            altitudes = [
                rows[stem]["rel_alt_m"] for stem in stems if rows[stem]["rel_alt_m"] is not None
            ]
            out[value] = {
                "images": len(stems),
                "image_pct": len(stems) / len(rows) * 100,
                "background_images": sum(1 for s in stems if rows[s]["background"]),
                "per_split": {
                    split: sum(1 for s in stems if rows[s]["split"] == split) for split in SPLITS
                },
                "splits_spanned": sorted({rows[s]["split"] for s in stems}),
                "instances": dict(class_counts.get(value, Counter())),
                "total_instances": sum(class_counts.get(value, Counter()).values()),
                "median_rel_alt_m": round(float(np.median(altitudes)), 1) if altitudes else None,
            }
        return out

    per_location = bucket("location_id", per_location_classes)
    covered = sum(1 for row in rows.values() if row["geo_source"] == "xmp")
    spanning = [
        location for location, data in per_location.items()
        if location != "unknown" and len(data["splits_spanned"]) > 1
    ]

    return {
        "source": str(METADATA_PATH.relative_to(ROOT_DIR)),
        "covered_images": covered,
        "uncovered_images": len(rows) - covered,
        "locations": len([k for k in per_location if k != "unknown"]),
        "locations_spanning_splits": spanning,
        "per_location": per_location,
        "per_alt_band": bucket("alt_band", per_band_classes),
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
            props = image_props["by_image"].get(f"{split}/{path.stem}")
            frame = (props["width"], props["height"]) if props else None
            parsed, issues = parse_label_file(path, split, frame)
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

    # --- Per-image structure: object density ---
    for split in SPLITS:
        per_image = defaultdict(list)
        for inst in instances_by_split[split]:
            per_image[inst.stem].append(inst.class_id)
        for classes in per_image.values():
            raw["objects_per_image"].append(len(classes))

    # Exclusive class-set membership per image, backgrounds included. This is the
    # only co-occurrence structure kept, because it is the complete one: a
    # pairwise count is a sum of these buckets, while these also carry the triple
    # overlap and the empty set, neither of which a pairwise matrix can express.
    # Driven off label_stems, not the instances, so images with an empty label
    # land in the "" bucket instead of vanishing.
    class_sets = Counter()
    class_set_by_stem = {}
    for split in SPLITS:
        classes_for = defaultdict(set)
        for inst in instances_by_split[split]:
            classes_for[inst.stem].add(inst.class_id)
        for stem in label_stems[split]:
            key = ",".join(str(c) for c in sorted(classes_for.get(stem, ())))
            class_sets[key] += 1
            class_set_by_stem[stem] = key
    raw["class_sets"] = dict(class_sets)
    # Kept per-stem as well so the combination can be crossed with any other
    # per-image attribute (season, split, site) without re-reading the labels.
    raw["class_set_by_stem"] = class_set_by_stem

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
    geography_stats = build_geography_stats(instances_by_split)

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
        "geography": geography_stats,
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
    # Every view of the class-presence partition there has ever been here, now
    # superseded by the single faceted Venn (class_season_venn). Each of these
    # showed a strict subset of what that figure and its JSON carry:
    #   table_class_cooccurrence  -> pairwise counts, a sum of the Venn regions
    #   class_cooccurrence_matrix -> the same, as a symmetric matrix
    #   class_association_phi     -> phi per pair, kept in the Venn's JSON
    #   class_venn                -> the same Venn, unfaceted (no season)
    #   class_combination_upset   -> the overall partition, now the "All" panel
    #   class_combination_mosaic  -> the 2^k table, now the seven Venn regions
    #                                plus the background count
    #   class_combination_by_season -> combination x season, now one panel per
    #                                season; its residuals stay in the JSON
    # Three of them were retired for repeating a number: a symmetric association
    # matrix shows k(k-1)/2 values in k(k-1) cells. The Venn shows each of the
    # 2^k combinations exactly once, in a fixed position that is the same in
    # every panel -- which is what makes the seasons comparable by eye.
    "table_class_cooccurrence",
    "class_cooccurrence_matrix",
    "class_venn",
    "class_association_phi",
    "class_combination_upset",
    "class_combination_mosaic",
    "class_combination_by_season",
    # Per-class area conditioned on capture season. The one thing it added over
    # the season rows of the composition table -- that the summer/winter gap is
    # 1.8x on roundabout but 1.1x on x_intersection, inside the spread -- is a
    # clause in the Capture season paragraph, which is not worth a float.
    "season_instance_scale",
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
    """Escape a cell value for LaTeX, and map the unicode we actually emit.

    A cell holding a class name is additionally wrapped in \\texttt{}: the names
    are the literal label strings from data.yaml, not ordinary nouns, and the
    paper sets them in typewriter everywhere for that reason. Doing it here
    rather than in the .tex keeps the generated table consistent with the
    surrounding prose without a hand edit that the next run would undo.
    """
    if str(value) in CLASS_NAMES:
        return r"\texttt{" + _tex_escape_plain(value) + "}"
    return _tex_escape_plain(value)


def _tex_escape_plain(value):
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
    """Render figures and tables into paper/fig/dataset/.

    Three plots, five tables and the sample montage. Plots get PNG + JSON;
    tables additionally get a booktabs `.tex` for the paper to \\input.
    Artefacts of retired figures are pruned first so a stale PNG cannot keep
    resolving in \\includegraphics.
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
    # distribution (scatter), a spatial pattern (heatmap), and a set partition
    # crossed with the capture season (Venn small multiples). The JSON companions
    # of the removed figures disappear with them; the underlying numbers all
    # remain in dataset_analysis_report.json.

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

    # 2. Class combinations x capture season, as a Venn per season. See
    # add_class_season_venn() for why this form and not the three it replaced.
    add_class_season_venn(figures, raw, plt, present_ids)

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
    add_table_figures(figures, report, raw, plt)

    add_sample_montage(figures, plt)

    return figures


# Venn geometry: equal circles in the canonical symmetric arrangement, so all
# 2^k regions exist and each one sits at the SAME place in every panel. Equal
# circles rather than area-proportional ones is a deliberate choice and the
# thing that makes the small multiples work -- see add_class_season_venn.
VENN_CIRCLES = {
    2: (((-0.26, 0.0), 0.52), ((0.26, 0.0), 0.52)),
    3: (((-0.22, 0.13), 0.46), ((0.22, 0.13), 0.46), ((0.0, -0.25), 0.46)),
}
# Half-extent of the universe box each Venn is drawn inside. The box is not
# decoration: the images carrying no class at all are a real region of this
# partition and they live outside every circle, so the diagram needs an outside.
VENN_LIMIT = 0.94
# Sampling grid per panel. The regions are rasterised rather than constructed as
# boolean geometry: circle-circle intersections are curved polygons that
# matplotlib cannot build without a geometry library, while a membership test on
# a grid is three comparisons and exact to the pixel at this resolution.
VENN_GRID = 420


def _venn_region_anchor(gx, gy, selected, circles):
    """Deepest point of a Venn region, to hang its label on.

    Not the centroid: several regions are crescents, and a crescent's centroid
    can fall outside it -- which is how a label ends up on top of a boundary or,
    worse, inside the neighbouring region where it reads as that region's
    number. Depth here is the distance to the nearest circle boundary, so the
    winning pixel is the one furthest from any edge of the region.
    """
    depth = np.full(gx.shape, np.inf)
    for (cx, cy), r in circles:
        depth = np.minimum(depth, np.abs(np.hypot(gx - cx, gy - cy) - r))
    depth = np.where(selected, depth, -1.0)
    row, col = np.unravel_index(int(np.argmax(depth)), depth.shape)
    return float(gx[row, col]), float(gy[row, col])


def _venn_statistics(overall, per_season, seasons, k, short, n_images):
    """Every number the three retired combination figures carried, unplotted.

    The Venn draws the counts; these are the tests those counts support, and the
    paper's captions quote them. Kept in the companion JSON rather than on the
    canvas because each is a single scalar per pair or per table -- a sentence,
    not a figure.

    Three things come back:

    * ``mutual_independence`` -- the mosaic's test. Expected count of a
      combination under [R][T][X], i.e. N times the product of the per-class
      presence rates, and the Pearson residual against it. This is the model the
      dataset is claimed not to follow.
    * ``pairwise_phi`` -- phi (Pearson's r for two binary variables, bounded
      -1..+1) per class pair, with a Fisher-z CI and the odds ratio, which is
      marginal-independent where phi is attenuated by unequal prevalence.
    * ``combination_by_season`` -- the chi-square of independence between the
      combination and the capture season, with the adjusted standardised
      residual per cell. Because the split is stratified by season, a
      season-correlated combination structure is a confound a reviewer will
      look for, so it is reported rather than left to be found.
    """
    masks = list(range(2 ** k))
    class_totals = {i: sum(c for m, c in overall.items() if m >> i & 1)
                    for i in range(k)}
    both = {(i, j): sum(c for m, c in overall.items()
                        if m >> i & 1 and m >> j & 1)
            for i in range(k) for j in range(i + 1, k)}

    presence = {i: class_totals[i] / n_images for i in range(k)}
    cells, chi_square = [], 0.0
    for mask in masks:
        expected = n_images * float(np.prod(
            [presence[i] if mask >> i & 1 else 1 - presence[i] for i in range(k)]))
        observed = overall.get(mask, 0)
        if expected > 0:
            # Accumulated from the full-precision expectation, not from the
            # 1-dp value published below: rounding first moves the statistic.
            chi_square += (observed - expected) ** 2 / expected
        cells.append({
            "set": [short[i] for i in range(k) if mask >> i & 1],
            "observed": int(observed),
            "expected": round(expected, 1),
            "residual": round((observed - expected) / math.sqrt(expected), 2)
                        if expected > 0 else 0.0,
        })

    pairwise = []
    for (i, j), n11 in sorted(both.items()):
        n10 = class_totals[i] - n11
        n01 = class_totals[j] - n11
        n00 = n_images - n11 - n10 - n01
        denominator = math.sqrt((n11 + n10) * (n01 + n00)
                                * (n11 + n01) * (n10 + n00))
        if denominator <= 0:
            continue
        value = (n11 * n00 - n10 * n01) / denominator
        se = 1 / math.sqrt(n_images - 3)
        z = 0.5 * math.log((1 + value) / (1 - value)) if abs(value) < 1 else 0.0
        pairwise.append({
            "pair": [short[i], short[j]],
            "table": {"both": n11, "only_a": n10, "only_b": n01, "neither": n00},
            "phi": round(value, 3),
            "ci95": [round(float(np.tanh(z - 1.96 * se)), 3),
                     round(float(np.tanh(z + 1.96 * se)), 3)],
            "chi_square": round(n_images * value ** 2, 1),
            "p_value": math.erfc(abs(value) * math.sqrt(n_images / 2)),
            "odds_ratio": (round((n11 * n00) / (n10 * n01), 3)
                           if n10 and n01 else None),
        })

    stats = {
        "class_totals": {short[i]: int(class_totals[i]) for i in range(k)},
        "mutual_independence": {
            "model": "mutual independence [" + "][".join(short[:k]) + "]",
            "test": "Pearson chi-square",
            "chi_square": round(chi_square, 1),
            "dof": 2 ** k - 1 - k,
            "cells": sorted(cells, key=lambda c: -abs(c["residual"])),
            "cells_abs_resid_ge_2": sum(1 for c in cells if abs(c["residual"]) >= 2),
            "cells_abs_resid_ge_4": sum(1 for c in cells if abs(c["residual"]) >= 4),
        },
        "pairwise_phi": pairwise,
    }

    # A combination no image carries is a row of zeros: it contributes nothing to
    # the statistic but would still cost a degree of freedom, which deflates the
    # p-value. Only combinations that actually occur are crossed with the season.
    occurring = [m for m in masks
                 if any(per_season[s].get(m, 0) for s in seasons)]
    if len(seasons) > 1 and occurring:
        observed = np.array([[per_season[s].get(m, 0) for s in seasons]
                             for m in occurring], dtype=float)
        rows_n = observed.sum(axis=1, keepdims=True)
        cols_n = observed.sum(axis=0, keepdims=True)
        grand = observed.sum()
        expected = rows_n * cols_n / grand if grand else np.zeros_like(observed)
        with np.errstate(divide="ignore", invalid="ignore"):
            resid = np.where(
                expected > 0,
                (observed - expected) / np.sqrt(
                    expected * (1 - rows_n / grand) * (1 - cols_n / grand)),
                0.0)
        chi2 = float(np.where(expected > 0,
                              (observed - expected) ** 2 / expected, 0).sum())
        stats["combination_by_season"] = {
            "test": "Pearson chi-square of independence",
            "chi_square": round(chi2, 1),
            "dof": (len(occurring) - 1) * (len(seasons) - 1),
            "cramers_v": round(float(np.sqrt(chi2 / (grand * min(observed.shape) - grand))), 3)
                         if grand and min(observed.shape) > 1 else 0.0,
            "cells_abs_resid_ge_2": int((np.abs(resid) >= 2).sum()),
            "cells_abs_resid_ge_3": int((np.abs(resid) >= 3).sum()),
            "rows": [{"set": [short[i] for i in range(k) if mask >> i & 1],
                      "total": int(rows_n[r, 0]),
                      "counts": {s: int(observed[r, c]) for c, s in enumerate(seasons)},
                      "expected": {s: round(float(expected[r, c]), 1)
                                   for c, s in enumerate(seasons)},
                      "residual": {s: round(float(resid[r, c]), 2)
                                   for c, s in enumerate(seasons)}}
                     for r, mask in enumerate(occurring)],
        }
    return stats


def add_class_season_venn(figures, raw, plt, present_ids):
    """Class combinations as a Venn, drawn once for the dataset and once per season.

    Every image carries some subset of the k classes -- all of them, one, or
    none -- so the dataset partitions into 2^k disjoint buckets, and a Venn is
    the diagram of exactly that partition: one region per bucket, each shown
    once, with the empty set as the area outside every circle. Crossing it with
    the capture season is small multiples, not a fourth circle: seasons are
    mutually exclusive, so a season "set" would never overlap anything and the
    diagram would degenerate into three disjoint blobs. One panel per season is
    the honest form of that cross, and it needs no third dimension -- a 3-D Venn
    would encode the same 2^k numbers while adding foreshortening and occlusion
    to the reading of them.

    The classic objection to a Venn is that it sizes regions by area, and
    unaligned irregular areas are the worst way to answer "is this one bigger".
    That objection is answered here by not doing it: the circles are equal and
    fixed, so region area carries no meaning and no reader is invited to read
    one. Magnitude is carried twice, both times honestly -- as the count printed
    in the region, and as a sequential fill on the region's share of its own
    panel. The two are the same number in different units (count = share x the
    panel's n, which is in its title), so they cannot disagree.

    Fixed geometry is also what makes the panels comparable: a region sits at
    the same coordinates in all of them, so "did T-only grow in autumn" is read
    by looking at one spot down the row -- a position comparison, which is the
    encoding people read most accurately, rather than a shape comparison, which
    is the one they read worst.

    Circle outline = class identity (the categorical palette, in fixed class-id
    order); fill = share (one hue, light to dark); a 2px surface-coloured ring
    under each outline is the mark spec's gap between adjacent fills. Regions
    are direct-labelled with the abbreviated class letters, so identity is never
    carried by colour alone. Every circle touches every other, so the palette
    has to hold for ALL pairs, not just adjacent ones -- that is the same
    requirement the width/height scatter was validated against, on the same
    three slots and the same light surface (worst CVD dE 9.1, worst
    normal-vision dE 22.9), so the result carries over unchanged.
    """
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Circle, Rectangle

    k = len(present_ids)
    circles = VENN_CIRCLES.get(k)
    if circles is None:
        # 1 class has no combinations; >3 needs ellipses and stops being legible
        # at the size this prints. The JSON stats are the k > 3 fallback.
        print(f"  skipped class_season_venn: no Venn geometry for {k} classes")
        return

    names = [class_name(cid) for cid in present_ids]
    abbrev = class_abbrev_map(names)
    short = [abbrev[n] for n in names]
    legend = class_abbrev_legend(names, abbrev)
    index = {cid: i for i, cid in enumerate(present_ids)}

    def mask_of(key):
        """Class-set key from raw['class_sets'] -> bitmask over present_ids."""
        ids = [int(v) for v in key.split(",")] if key else []
        if any(cid not in index for cid in ids):
            return None
        mask = 0
        for cid in ids:
            mask |= 1 << index[cid]
        return mask

    overall = Counter()
    for key, count in raw["class_sets"].items():
        mask = mask_of(key)
        if mask is not None:
            overall[mask] += count
    n_images = sum(overall.values())
    if not n_images:
        return

    # Season panels cover only the images whose season is known; the "All" panel
    # covers every image. That is why each panel states its own n and every
    # share below is a share of that panel, not of the dataset.
    season_of = season_map()
    per_season = defaultdict(Counter)
    for stem, key in raw["class_set_by_stem"].items():
        season = season_of.get(stem)
        mask = mask_of(key)
        if season and mask is not None:
            per_season[season][mask] += 1
    seasons = [s for s in SEASON_ORDER if per_season.get(s)]
    seasons += sorted(set(per_season) - set(seasons))

    panels = [("All images", overall)] + [(s.title(), per_season[s]) for s in seasons]
    stats = _venn_statistics(overall, per_season, seasons, k, short, n_images)

    # One colour scale across every panel -- a per-panel scale would repaint the
    # same share differently in each and destroy the comparison the row exists
    # to make. Rounded up to a 5-point step so the bar ends on a round number.
    peak = max((c / max(sum(counts.values()), 1)
                for _, counts in panels for m, c in counts.items() if m), default=0.0)
    vmax = max(math.ceil(peak * 20) / 20, 0.05)

    ramp = LinearSegmentedColormap.from_list(
        "viz_blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#184f95", "#0d366b"])

    axis = np.linspace(-VENN_LIMIT, VENN_LIMIT, VENN_GRID)
    gx, gy = np.meshgrid(axis, axis)
    region = np.zeros(gx.shape, dtype=int)
    for i, ((cx, cy), r) in enumerate(circles):
        region |= (np.hypot(gx - cx, gy - cy) <= r).astype(int) << i
    anchors = {mask: _venn_region_anchor(gx, gy, region == mask, circles)
               for mask in range(1, 2 ** k)}
    # Class letters go outside their own circle, on the side facing away from
    # the others, which is the only direction guaranteed to be clear of them.
    hub = np.mean([c for c, _ in circles], axis=0)
    letters = {}
    for i, ((cx, cy), r) in enumerate(circles):
        away = np.array([cx, cy]) - hub
        away = away / (np.linalg.norm(away) or 1.0)
        letters[i] = tuple(np.array([cx, cy]) + away * (r + 0.11))

    # Sized so bbox_inches="tight" trims to ~6.9in -- the full-width float --
    # and the panels therefore place at scale 1.0, landing the explicit 7-8.5pt
    # type at 7-8.5pt on the page rather than shrinking it.
    fig, axes = plt.subplots(1, len(panels), figsize=(8.35, 2.7),
                             gridspec_kw={"wspace": 0.12})
    axes = np.atleast_1d(axes)

    for ax, (title, counts) in zip(axes, panels):
        total = sum(counts.values())
        shares = np.full(region.shape, np.nan)
        for mask in range(1, 2 ** k):
            shares[region == mask] = counts.get(mask, 0) / total if total else 0.0
        ax.imshow(np.ma.masked_invalid(shares), origin="lower",
                  extent=[-VENN_LIMIT, VENN_LIMIT, -VENN_LIMIT, VENN_LIMIT],
                  cmap=ramp, vmin=0, vmax=vmax, interpolation="nearest", zorder=1)

        # The universe: background images are outside every circle, so the box
        # is where their count belongs. Its edge doubles as the panel's frame.
        ax.add_patch(Rectangle((-VENN_LIMIT, -VENN_LIMIT), 2 * VENN_LIMIT,
                               2 * VENN_LIMIT, fill=False, edgecolor="#dcdbd6",
                               linewidth=0.8, zorder=0))
        # Top right, where the box is empty: the bottom of it is not, because
        # the lowest circle's letter hangs below the diagram at dead centre and
        # a count sharing that baseline reads as part of the same line.
        ax.text(VENN_LIMIT - 0.05, VENN_LIMIT - 0.05,
                f"no class  {counts.get(0, 0):,}", ha="right", va="top",
                fontsize=6.5, color="#52514e", zorder=4)

        # Surface-coloured ring first, class colour on top. The ring is the 2px
        # gap the mark spec asks for between touching fills, and it is also what
        # lets the identity hues stay legible over a sequential fill of the same
        # family: the outline is read against its own surface halo, not against
        # whatever share happens to sit under it, so the blue circle does not
        # dissolve into the blue ramp.
        for (cx, cy), r in circles:
            ax.add_patch(Circle((cx, cy), r, fill=False, edgecolor="#fcfcfb",
                                linewidth=3.4, zorder=2))
        for i, ((cx, cy), r) in enumerate(circles):
            ax.add_patch(Circle((cx, cy), r, fill=False,
                                edgecolor=class_color(present_ids[i]),
                                linewidth=1.8, zorder=3))
            ax.text(*letters[i], short[i], ha="center", va="center",
                    fontsize=8, color="#0b0b0b", zorder=4)

        for mask, (lx, ly) in anchors.items():
            count = counts.get(mask, 0)
            fill = ramp((count / total if total else 0.0) / vmax)
            lum = 0.2126 * fill[0] + 0.7152 * fill[1] + 0.0722 * fill[2]
            ax.text(lx, ly, f"{count:,}", ha="center", va="center", fontsize=7.5,
                    color="#ffffff" if lum < 0.45 else "#0b0b0b", zorder=4)

        ax.set_title(f"{title}\nn = {total:,}", fontsize=8, fontweight="normal",
                     color="#0b0b0b", pad=4)
        ax.set_xlim(-VENN_LIMIT - 0.02, VENN_LIMIT + 0.02)
        ax.set_ylim(-VENN_LIMIT - 0.02, VENN_LIMIT + 0.02)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.axis("off")

    scale = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, vmax), cmap=ramp),
                         ax=list(axes), orientation="horizontal", fraction=0.055,
                         pad=0.03, aspect=60, ticks=[0, vmax / 2, vmax])
    scale.ax.set_xticklabels([f"{t:.0%}" for t in (0, vmax / 2, vmax)], fontsize=7)
    scale.ax.tick_params(length=0, pad=2)
    scale.outline.set_visible(False)
    scale.set_label("share of the panel's images", fontsize=7.5, color="#52514e")

    figures.append(_save(fig, "class_season_venn", {
        "chart": "venn_small_multiples", "measure": "images",
        "classes": short, "classes_full": names, "legend": legend,
        "seasons": seasons, "n_images": n_images,
        "panels": [
            {"panel": title,
             "n_images": sum(counts.values()),
             "regions": [
                 {"set": [short[i] for i in range(k) if mask >> i & 1],
                  "count": int(counts.get(mask, 0)),
                  "pct": round(counts.get(mask, 0) / sum(counts.values()) * 100, 1)
                         if sum(counts.values()) else 0.0}
                 for mask in sorted(range(2 ** k),
                                    key=lambda m: -overall.get(m, 0))]}
            for title, counts in panels],
        **stats,
        "note": "Each panel is a Venn of the class-presence partition: a region "
                "is the set of images carrying EXACTLY that combination of "
                "classes, so the regions are disjoint and, with the empty set "
                "(drawn outside the circles, labelled 'no class'), sum to the "
                "panel's n. Circles are EQUAL and fixed -- region area encodes "
                "nothing, and is identical in every panel so the same region is "
                "always in the same place. The printed number is the image "
                "count and the fill is that count as a share of the panel's n, "
                "which is the same quantity in another unit. The 'All images' "
                "panel covers the dataset; each season panel covers only the "
                "images whose season is known, hence its own n. Class labels "
                "are abbreviated; `legend` and `classes_full` give the full "
                "names. `mutual_independence`, `pairwise_phi` and "
                "`combination_by_season` are the tests these counts support; "
                "they are not plotted because each is a single scalar per pair "
                "or per table."}))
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
    if season_map_from_metadata():
        return str(METADATA_PATH.relative_to(ROOT_DIR))
    if season_map_from_tags():
        return str(TAGS_PATH.relative_to(ROOT_DIR))
    if season_map_from_sidecars():
        return "images/**/ingest_log.csv"
    return "none"


def season_map_from_metadata():
    """stem -> season, from the data/metadata.json manifest.

    Preferred over the raw tags because the manifest covers exactly the images in
    the split and has already applied stem_season() to them, whereas tags.json is a
    snapshot of all 1147 project images including ones no split contains. "untagged"
    is dropped here so the result means the same thing as the other two sources: a
    stem is absent when its season is unknown.
    """
    return {
        stem: row["season"]
        for stem, row in load_metadata().items()
        if row.get("season") in SEASONS
    }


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
    """stem -> capture season, from the ingest_log.csv sidecars under images/."""
    mapping = {}
    if not IMAGES_DIR.exists():
        return mapping
    for log in IMAGES_DIR.rglob("ingest_log.csv"):
        # The season is the images/ sub-tree the run wrote into, e.g.
        # images/winter/winter/ingest_log.csv -> winter.
        parts = {p.lower() for p in log.relative_to(IMAGES_DIR).parts}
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
    """stem -> capture season: the manifest first, then the tags, then the sidecars.

    Returns {} when no source covers the data, which is the honest answer: guessing
    a season from a filename would be fabrication.
    """
    return season_map_from_metadata() or season_map_from_tags() or season_map_from_sidecars()


def _labelled_frames():
    """Every frame that carries at least one box, with its season and class mix.

    Returns [(img, split, season|None, Counter{class_id: n}, [instance, ...]),
    ...]. Background-only frames are dropped: a montage panel with no box in it
    shows nothing about the annotation.
    """
    seasons = season_map()
    frames = []
    for split in SPLITS:
        labels_dir = resolve_split_dir(split) / "labels"
        for img in list_images(split):
            label = labels_dir / f"{img.stem}.txt"
            if not label.exists():
                continue
            instances, _ = parse_label_file(label, split)
            if not instances:
                continue
            frames.append((img, split, seasons.get(img.stem),
                           Counter(i.class_id for i in instances), instances))
    return frames


def _exemplar_score(instances, class_id):
    """How well one frame shows `class_id`: the area of its clearest box.

    Area alone picked frames whose one big box was sliced by the image edge. A
    box touching one edge is discounted by half and one touching two edges by a
    quarter, so a mostly visible exemplar can beat a larger corner fragment.
    Edge-touching boxes are discounted rather than dropped because some
    class-season cells have no fully enclosed example.
    """
    best = 0.0
    for inst in instances:
        if inst.class_id != class_id:
            continue
        clipped_edges = _clipped_edge_count(inst)
        best = max(best, inst.bbox_area * 0.5 ** clipped_edges)
    return best


def _clipped_edge_count(inst):
    """Number of frame edges an annotation touches within a 2% guard band."""
    return sum((inst.cx - inst.w / 2 < 0.02,
                inst.cx + inst.w / 2 > 0.98,
                inst.cy - inst.h / 2 < 0.02,
                inst.cy + inst.h / 2 > 0.98))


# ----- Hand-picking montage panels -------------------------------------------
# Leave empty for the automatic selection below. To pin panels yourself, give
# frame stems (or filenames -- "0625", "0625.jpg", both work) in grid order.
# Either shape is accepted:
#
#   MONTAGE_FRAMES = [                 # rows x columns, None = pick this one
#       ["0865", "0138", "0705"],      # roundabout  | summer, winter, autumn
#       ["0890", "1105", "0174"],      # t_intersection
#       ["0188", "1036", "0777"],      # x_intersection
#   ]
#   MONTAGE_FRAMES = {("x_intersection", "winter"): "1036"}   # sparse, by name
#
# Row names are the class names and column names are the seasons. Rows and
# columns you leave out are still solved automatically, and the automatic picks
# route around whatever you pinned. A frame with no labels, the wrong season,
# the wrong focus class, or one that does not exist is reported and falls back
# to an automatic pick rather than silently violating the grid. Whatever ends
# up on the canvas is listed per panel in sample_annotated_frames.json.
MONTAGE_FRAMES = []


def _normalise_overrides(overrides, n_rows, n_cols, row_names=None,
                         column_names=None):
    """MONTAGE_FRAMES in either shape -> [((row, col), frame_ref), ...].

    Accepts the nested-list form (grid order, None to skip a cell) and the dict
    form keyed by (row, column) as names or as indices. Out-of-range cells are
    reported rather than dropped: a typo in a hand-set grid should not look like
    the selector quietly disagreeing with you.
    """
    if not overrides:
        return []
    row_names = list(row_names or [])
    column_names = list(column_names or [])

    def index(value, names, limit, axis):
        if isinstance(value, str):
            if value in names:
                return names.index(value)
            print(f"  note: montage override names {axis} {value!r}, which is "
                  f"not one of {names} — ignored.")
            return None
        if isinstance(value, int) and -limit <= value < limit:
            return value % limit
        print(f"  note: montage override {axis} {value!r} is outside the "
              f"{limit}-{axis} grid — ignored.")
        return None

    pairs = []
    if isinstance(overrides, dict):
        items = overrides.items()
    else:
        items = (((r, c), ref)
                 for r, row in enumerate(overrides)
                 for c, ref in enumerate(row))
    for key, ref in items:
        if ref is None:
            continue
        r, c = index(key[0], row_names, n_rows, "row"), \
            index(key[1], column_names, n_cols, "column")
        if r is not None and c is not None:
            pairs.append(((r, c), ref))
    return pairs


def _select_montage_grid(class_ids, columns, overrides=None, row_names=None):
    """Fill the season x class grid: one frame per (row, column) cell.

    A cell is a constraint pair: the column fixes the season and the row fixes
    the only class allowed in the frame. The first pass solves all unpinned cells
    together, using pure-class frames with known GPS ``location_id`` values and
    making that location unique across the complete grid. Solving globally is
    important: a greedy early pick can consume the only site available to a
    scarcer class-season cell.

    Within each cell, candidates are ordered by the largest clear, unclipped box
    (`_exemplar_score`), then instance count. The generator fails loudly if the
    current dataset cannot satisfy the strict pure-class/known-location
    assignment, so a degraded future grid cannot silently retain a stronger
    paper caption.

    `overrides` is {(row, col): "0625"} -- see MONTAGE_FRAMES. A pinned frame is
    placed before anything is auto-picked, so the automatic picks route around
    it rather than duplicating it, and only the cells left empty are solved.

    Returns {(row, col): (img, split, focus_class_id, season, counts)}.
    """
    frames = _labelled_frames()
    by_season = defaultdict(list)
    for entry in frames:
        by_season[entry[2]].append(entry)

    metadata = load_metadata()
    rows = list(class_ids)
    grid, used = {}, set()
    used_locations = set()

    def location(entry):
        value = metadata.get(entry[0].stem, {}).get("location_id")
        return value if value and value != "unknown" else None

    def candidate_quality(entry, cid):
        has_enclosed_box = any(i.class_id == cid and _clipped_edge_count(i) == 0
                               for i in entry[4])
        return (has_enclosed_box, _exemplar_score(entry[4], cid), entry[3][cid],
                sum(entry[3].values()), entry[0].stem)

    # Pinned frames first, so automatic picks cannot repeat their images or GPS
    # sites. Pins obey the same invariants as automatic selections.
    by_stem = {entry[0].stem: entry for entry in frames}
    pinned = _normalise_overrides(overrides, len(rows), len(columns),
                                  row_names=row_names,
                                  column_names=[s or "untagged" for s in columns])
    for (r, c), ref in pinned:
        entry = by_stem.get(Path(str(ref)).stem)
        if entry is None:
            print(f"  note: montage override {ref!r} for row {r}, column {c} is "
                  f"not a labelled frame — falling back to an automatic pick.")
            continue
        focus = rows[r]
        if entry[2] != columns[c]:
            print(f"  note: montage override {ref!r} is {entry[2] or 'untagged'}, "
                  f"not {columns[c] or 'untagged'} — falling back to an automatic pick.")
            continue
        if focus not in entry[3]:
            print(f"  note: montage override {ref!r} does not contain "
                  f"{class_name(focus)} — falling back to an automatic pick.")
            continue
        loc = location(entry)
        if set(entry[3]) != {focus}:
            print(f"  note: montage override {ref!r} contains another class — "
                  "falling back to an automatic pure-class pick.")
            continue
        if loc is None:
            print(f"  note: montage override {ref!r} has no verified GPS site — "
                  "falling back to an automatic pick.")
            continue
        if loc is not None and loc in used_locations:
            print(f"  note: montage override {ref!r} repeats GPS site {loc} — "
                  "falling back to an automatic pick.")
            continue
        grid[(r, c)] = (entry[0], entry[1], focus, entry[2], entry[3])
        used.add(entry[0])
        if loc is not None:
            used_locations.add(loc)

    remaining = [(r, c, cid) for r, cid in enumerate(rows)
                 for c in range(len(columns)) if (r, c) not in grid]

    # Keep only the best frame from a site for each cell. The assignment is over
    # sites, not frame IDs: frame-number distance is not geographic evidence.
    strict_candidates = {}
    for r, c, cid in remaining:
        per_location = {}
        for entry in by_season.get(columns[c], []):
            loc = location(entry)
            if (entry[0] in used or loc is None or loc in used_locations
                    or set(entry[3]) != {cid}):
                continue
            previous = per_location.get(loc)
            if previous is None or candidate_quality(entry, cid) > candidate_quality(previous, cid):
                per_location[loc] = entry
        strict_candidates[(r, c, cid)] = sorted(
            per_location.values(), key=lambda e, cid=cid: candidate_quality(e, cid),
            reverse=True)

    assignment = None
    order = sorted(remaining, key=lambda cell: len(strict_candidates[cell]))

    def solve(index, taken_locations, chosen):
        nonlocal assignment
        if index == len(order):
            assignment = dict(chosen)
            return True
        cell = order[index]
        for entry in strict_candidates[cell]:
            loc = location(entry)
            if loc not in taken_locations:
                chosen[cell[:2]] = entry
                if solve(index + 1, taken_locations | {loc}, chosen):
                    return True
                chosen.pop(cell[:2], None)
        return False

    if all(strict_candidates[cell] for cell in remaining):
        solve(0, set(used_locations), {})

    if assignment is not None:
        for (r, c), entry in assignment.items():
            cid = rows[r]
            grid[(r, c)] = (entry[0], entry[1], cid, entry[2], entry[3])
            used.add(entry[0])
            used_locations.add(location(entry))
    elif remaining:
        missing = [f"{row_names[r]}/{columns[c] or 'untagged'}"
                   for r, c, _ in remaining]
        raise RuntimeError(
            "Cannot build a pure-class montage from distinct verified GPS sites "
            f"for all cells: {', '.join(missing)}")
    return grid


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

    # --- 1c. Capture geography -----------------------------------------------
    # Where the frames were shot and how high, from the DJI XMP the ingest resize
    # left intact. It carries two things the season table cannot: whether the
    # dataset covers several intersections or re-photographs one, and whether a
    # site's frames are spread across the splits -- the split is stratified on
    # season and foreground/background only, so nothing prevents train and test
    # sharing an intersection. Both bear on how a per-season result should be read.
    geo_stats = report.get("geography", {})
    if geo_stats.get("per_location"):
        geo_rows = []
        for location, d in geo_stats["per_location"].items():
            altitude = d.get("median_rel_alt_m")
            geo_rows.append([
                "Unknown" if location == "unknown" else location,
                f"{d['images']:,}", f"{d['image_pct']:.1f}%", f"{d['background_images']:,}",
                *[f"{d['per_split'].get(s, 0):,}" for s in SPLITS],
                *[f"{d['instances'].get(n, 0):,}" for n in names],
                f"{d['total_instances']:,}",
                f"{altitude:.0f} m" if altitude else "-",
            ])
        spanning = geo_stats.get("locations_spanning_splits", [])
        _render_table(
            figures, plt, "table_capture_geography", "Dataset composition by capture site",
            ["Site", "Images", "Share", "Bkgd."]
            + [s.capitalize() for s in SPLITS] + names + ["Instances", "Med. alt."],
            geo_rows,
            {"table": "capture_geography", "classes": names, **geo_stats},
            note=f"Sites are GPS clusters from {geo_stats.get('source')}; "
                 f"telemetry covers {geo_stats.get('covered_images', 0):,} of "
                 f"{geo_stats.get('covered_images', 0) + geo_stats.get('uncovered_images', 0):,} "
                 "images and the rest are grouped as Unknown. "
                 f"{len(spanning)} of {geo_stats.get('locations', 0)} sites appear in more "
                 "than one split. Med. alt. is the median relative flight altitude.")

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
    def geo_stats(class_name, key):
        if class_name == "All":
            return bb["aspect_ratio"] if key == "aspect" else bb[key]
        return geo[class_name][key]

    all_json = {("aspect_ratio" if key == "aspect" else key): geo_stats("All", key)
                for key, _ in metrics}
    geo_rows += geo_block("All", lambda key: geo_stats("All", key))
    geo_note = ("Normalised units (fraction of frame); Ratio is normalised w/h, "
                "which differs from pixel w/h by the frame aspect.")
    _render_table(
        figures, plt, "table_class_geometry", "Bounding-box geometry by class",
        ["Class", "Metric", "Mean ± Std", "Median", "Range"],
        geo_rows,
        {"table": "class_geometry", "unit": "normalised (fraction of frame)",
         "aspect_convention": "normalised width / normalised height",
         "size_category_thresholds": report["class_geometry"]["size_category_thresholds"],
         "per_class": geo_json,
         "all": all_json,
         "size_categories_all": all_cats},
        note=geo_note,
        tex_align="llccc")

    # --- 2c. The same numbers, transposed: one column per class --------------
    # Identical content to 2b, built from the same geo/bb dicts so the two
    # cannot drift apart. The orientation is the whole difference, and it
    # changes which comparison is cheap: 2b is read DOWN a class ("how big is a
    # roundabout"), while this one is read ACROSS a metric ("how do the three
    # classes compare on median area") -- which is the order-of-magnitude claim
    # the taxonomy argument rests on, and a comparison of adjacent cells in one
    # row rather than of numbers 4 and 8 rows apart.
    #
    # The cost is width: six columns, four of them holding a "0.390 ± 0.156"
    # cell, do not fit the paper's 237pt measure, so this variant needs a
    # table*. That is why 2b stays the default -- take this one only when the
    # section has a full-width slot to spend on it.
    stat_rows = [("Mean ± Std", lambda s: f"{s['mean']:.3f} ± {s['std']:.3f}"),
                 ("Median", lambda s: f"{s['median']:.3f}"),
                 ("Range", lambda s: f"{s['min']:.3f}–{s['max']:.3f}")]
    class_cols = names + ["All"]
    wide_rows = []
    for key, metric_name in metrics:
        for j, (stat_name, fmt) in enumerate(stat_rows):
            wide_rows.append([metric_name if j == 0 else "", stat_name,
                              *[fmt(geo_stats(c, key)) for c in class_cols]])
    _render_table(
        figures, plt, "table_class_geometry_wide",
        "Bounding-box geometry, classes in columns",
        ["Metric", "Statistic"] + class_cols, wide_rows,
        {"table": "class_geometry_wide",
         "orientation": "metric-major rows, one column per class",
         "transpose_of": "class_geometry",
         "unit": "normalised (fraction of frame)",
         "aspect_convention": "normalised width / normalised height",
         "per_class": geo_json, "all": all_json},
        note=geo_note,
        tex_align="ll" + "c" * len(class_cols))

    # Class co-occurrence is a figure now (class_season_venn), not a table:
    # every pairwise count this table carried is a sum of that figure's disjoint
    # regions, which also hold the triple overlap and the backgrounds — and the
    # phi statistics it quoted are in that figure's companion JSON.


def add_sample_montage(figures, plt, panels=None):
    """Qualitative figure: real annotated frames with ground-truth boxes drawn.

    A season x class grid: one column per capture season and one row per class.
    Read down a column and it is what one season looks like across the taxonomy;
    read across a row and it is how one class is represented across seasons.
    Samples are pure-class frames from distinct known GPS sites where the data
    permits, so an off-row colour cannot make the matrix look mislabelled.

    `panels` overrides which frame goes in which cell; it defaults to
    MONTAGE_FRAMES, where the accepted shapes are documented. Anything left
    unset is picked by `_select_montage_grid`.

    Compact row/column keys remain legible at the 237pt single-column print
    width and make the raster interpretable without repeatedly consulting its
    caption. Boxes carry no text because even a short badge can cover much of a
    small x_intersection; the fixed class palette supplies the visual key.
    """
    from matplotlib.patches import Rectangle

    class_ids = sorted(range(len(CLASS_NAMES))) or [0]
    frames = _labelled_frames()
    if not frames:
        return
    # Columns are the seasons the labelled data actually has, in calendar order.
    # Untagged frames get a column only when nothing is tagged at all, so the
    # grid never spends a column of a three-column float on "unknown".
    present = {entry[2] for entry in frames}
    columns = [s for s in SEASONS if s in present] or [None]
    row_names = [class_name(c) for c in class_ids]

    grid = _select_montage_grid(
        class_ids, columns,
        overrides=MONTAGE_FRAMES if panels is None else panels,
        row_names=row_names)
    if not grid:
        return

    cols = len(columns)
    rows = len(class_ids)
    # Size each cell from the first frame's aspect so the grid stays proportional.
    first = _load_display(next(iter(grid.values()))[0])
    cell_aspect = first.shape[0] / first.shape[1]
    # Canvas 4.0in wide, not the 10in this used to be authored at. The paper prints
    # it at a 237pt single column, so a 10in canvas was downscaled 0.33x and the
    # legend with it -- 9pt reached the page at 3pt. 4.0in lands at the 0.7-0.85
    # downscale the rest of the figures in this file are authored for (see
    # FIGURE_DPI), which keeps the legend near 7pt on the page.
    #
    # Every margin is only what something actually occupies: compact axis keys,
    # the legend strip at the bottom, and a hairline at the right.
    # The height is then solved from the panel geometry rather than guessed, and
    # the margins are set directly instead of by tight_layout, because imshow holds
    # each panel to the frame's aspect: any row whose axes box is taller than
    # width * aspect letterboxes the photo and opens a white band under every panel
    # in it. tight_layout divides the leftovers evenly and knows nothing about the
    # image aspect, which is exactly how those bands appeared. Solving instead means
    # the axes box already has the photo's aspect, so nothing letterboxes and the
    # nine frames use the whole float -- the point of a qualitative figure in a
    # single column is image area, and text on the canvas is image area spent.
    #
    # The bottom margin is the legend strip: its own height (~0.15in at 8pt) plus
    # the gap that separates it from the last row of panels. Legend text hard
    # against the frames read as another row of the grid, so the gap is the
    # larger half of this number, not a rounding of it.
    MARGINS = {"left": 0.18, "right": 0.01, "top": 0.20, "bottom": 0.34}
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

    metadata_rows = load_metadata()
    used_classes, manifest = set(), []
    for r in range(rows):
        for c in range(cols):
            ax = axes[r][c]
            ax.set_xticks([]); ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_edgecolor("#c3c2b7")
                s.set_linewidth(0.45)
                s.set_visible(True)
            if r == 0:
                ax.set_title((columns[c] or "untagged").title(), fontsize=8,
                             fontweight="semibold", pad=2.5)
            if c == 0:
                ax.set_ylabel(class_short_label(class_ids[r]), fontsize=8,
                              fontweight="bold", rotation=0, labelpad=7,
                              va="center")
            entry = grid.get((r, c))
            if entry is None:
                # An empty cell keeps its spines rather than vanishing: a gap
                # still in the grid says "this season has no such frame", which
                # is a finding. A missing panel would just look like a bug.
                ax.set_facecolor("#f0efec")
                continue
            img_path, split, focus_cid, season, counts = entry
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
                                       linewidth=1.2))
                used_classes.add(inst.class_id)
                boxes.append({"class": class_name(inst.class_id),
                              "bbox": [round(inst.cx, 4), round(inst.cy, 4),
                                       round(inst.w, 4), round(inst.h, 4)]})
            metadata = metadata_rows.get(img_path.stem, {})
            location_id = metadata.get("location_id")
            location_id = location_id if location_id and location_id != "unknown" else None
            manifest.append({"image": img_path.name, "split": split,
                             "row": row_names[r],
                             "column": columns[c] or "untagged",
                             "example_of": class_name(focus_cid),
                             "season": season,
                             "location_id": location_id,
                             "location_verified": location_id is not None,
                             "pure_class_frame": set(counts) == {focus_cid},
                             "classes_present": sorted(class_name(k) for k in counts),
                             "instances": boxes})

    # No suptitle: the paper's caption says this, and a title inside the canvas
    # forced the float to crop it back off with a trim= value in bp -- which
    # silently became wrong the moment the output moved from a 200-DPI raster to
    # a vector PDF. Nothing to crop is the only version of that which cannot rot.
    handles = [Rectangle((0, 0), 1, 1, fill=False, ec=class_color(c),
                         linewidth=1.5)
               for c in sorted(used_classes)]
    labels = [class_name(c) for c in sorted(used_classes)]
    # Legend pinned to the floor of the bottom margin reserved for it above, so
    # the gap it leaves under the panels is that margin less the legend's own
    # height. No tight_layout, which would undo the solved margins.
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               frameon=False, fontsize=8, handlelength=1.4, handleheight=0.8,
               columnspacing=1.2, handletextpad=0.5,
               bbox_to_anchor=(0.5, 0.0))
    seasons_shown = [s for s in columns if s]
    verified_locations = [m["location_id"] for m in manifest
                          if m["location_id"] is not None]
    figures.append(_save(fig, "sample_annotated_frames",
                         {"chart": "image_montage",
                          "layout": f"{rows} rows x {cols} columns, one column "
                                    f"per capture season and one row per class",
                          "note": "qualitative examples; boxes in YOLO-normalised cx cy w h",
                          "selection_policy": "pure-class frames from distinct verified GPS sites",
                          "columns": [s or "untagged" for s in columns],
                          "rows": row_names,
                          "seasons_shown": seasons_shown,
                          "season_source": tag_source(),
                          "verified_unique_locations": sorted(set(verified_locations)),
                          "verified_unique_location_count": len(set(verified_locations)),
                          "all_locations_verified": len(verified_locations) == len(manifest),
                          "all_locations_unique": (len(set(verified_locations)) == len(manifest)
                                                   and len(verified_locations) == len(manifest)),
                          "samples": manifest},
                         pad_inches=0.015))
    if not seasons_shown:
        print("  note: no season tag covers the labelled data — the montage has "
              "a single untagged column (see season_map()).")
    plt.close(fig)


# ===== HTML REPORT =====

# Figure display order + human-readable titles/captions for the HTML report.
#
# Tables first, then the three plots that carry something no table can: a joint
# distribution, a spatial prior, and the class-combination partition crossed
# with the capture season. Seven earlier figures were dropped because a table
# already stated their numbers in full -- see the note in generate_figures() for
# the mapping -- and three more because this one Venn subsumes them, which
# RETIRED_ARTEFACTS records.
FIGURE_META = [
    ("table_dataset_composition", "Dataset composition by split (table)",
     "Images, annotation coverage and per-class instance counts for each split."),
    ("table_capture_season", "Dataset composition by capture season (table)",
     "Images, splits, per-class instances and median box area for each season."),
    ("table_capture_geography", "Dataset composition by capture site (table)",
     "Images, splits, per-class instances and median flight altitude for each GPS cluster."),
    ("table_class_geometry", "Bounding-box geometry by class (table)",
     "Mean±std, median and range per metric per class, in normalised units."),
    ("table_class_geometry_wide", "Bounding-box geometry, classes in columns (table)",
     "The same numbers transposed — metric-major rows, one column per class — "
     "so the classes are compared across a row rather than down the table."),
    ("table_instance_size_categories", "Instance size categories (table)",
     "Small / medium / large instances per class, using COCO thresholds scaled to the frame."),
    ("sample_annotated_frames", "Sample annotated frames",
     "Qualitative examples with ground-truth boxes coloured by class: one "
     "column per capture season and one row per class."),
    ("bbox_width_height_scatter", "Width vs. height by class",
     "Instance width against height in pixels, coloured by class."),
    ("object_center_heatmap", "Box centre spatial distribution",
     "Where object centres fall within the frame."),
    ("class_season_venn", "Class combinations by capture season",
     "How many images carry each exact combination of classes — for the dataset "
     "and for each capture season, backgrounds included."),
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
