#!/usr/bin/env python3
"""
Publication assets for the ROADSIGHT paper.

``dataset_analysis.py`` is the exhaustive internal audit: 17 figures, every
statistic, every validation issue. Most of that does not belong in a paper —
several of its figures plot a single value, and five of them encode the same
class-by-split table three different ways. This script distills that report
into what a dataset paper actually needs:

  * three LaTeX tables matching the existing structure in paper/main.tex
    (dataset overview, per-class box statistics, split distribution), and
  * one compact multi-panel figure carrying everything the tables cannot show.

It consumes ``.figure/dataset/dataset_analysis_report.json``, so run
``dataset_analysis.py`` first. Output goes to ``codebase/.figure/paper/``, with
each figure written as both PDF (vector, for LaTeX) and PNG (for preview).
"""

import json
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
REPORT_PATH = ROOT_DIR / ".figure" / "dataset" / "dataset_analysis_report.json"
OUTPUT_DIR = ROOT_DIR / ".figure" / "paper"

SPLITS = ["train", "valid", "test"]
SPLIT_LABELS = {"train": "Training", "valid": "Validation", "test": "Testing"}
CLASS_PALETTE = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7"]
SPLIT_PALETTE = {"train": "#2a78d6", "valid": "#1baf7a", "test": "#eda100"}

# LaTeX-safe class labels for the .tex tables only — matplotlib renders text
# literally, so figure labels must use the raw class names.
def tex_escape(text):
    return str(text).replace("_", r"\_")


def split_instances(split_block, class_id):
    """Instance count for a class in a split.

    JSON turns the report's integer class-id keys into strings, so accept both.
    """
    instances = split_block["instances"]
    return instances.get(str(class_id), instances.get(class_id, 0))


def load_report():
    if not REPORT_PATH.exists():
        raise SystemExit(
            f"report not found: {REPORT_PATH}\nRun dataset_analysis.py first."
        )
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def table_overview(report):
    """Table 1: key dataset attributes (replaces 3 single-value figures)."""
    ov = report["dataset_overview"]
    ip = report["image_properties"]
    fs = ov["file_size_kb"]
    bb = report["bounding_boxes"]
    with_classes = ov["images_with_annotations"]
    modes = ", ".join(ip["modes"])

    rows = [
        ("Total images",
         f"{ov['total_images']:,} ({with_classes:,} with classes, "
         f"{ov['background_images']} background)"),
        ("Total annotations", f"{ov['total_annotations']:,}"),
        ("Classes",
         f"{ov['num_classes']} ({', '.join(tex_escape(c) for c in ov['class_names'])})"),
        ("Instances per image",
         f"{bb['objects_per_image']['mean']:.2f} avg "
         f"(max {bb['objects_per_image']['max']:.0f})"),
        ("Image format", ov["image_format"]),
        ("Annotation format", "YOLO (normalized coordinates)"),
        ("Image resolution", ov["original_resolution"].replace(" x ", r" $\times$ ")),
        ("Aspect ratio", ov["aspect_ratio"]),
        ("Color space", f"{modes} (Red, Green, Blue)"),
        ("Color channels", "3"),
        ("Bit depth", "8-bit per channel"),
        ("Image size (KB)", f"{fs['min']:.0f}--{fs['max']:.0f} (Avg: {fs['avg']:.0f})"),
    ]
    body = "\n".join(f"    {k} & {v} \\\\" for k, v in rows)
    return f"""\\begin{{table}}
  \\caption{{Key attributes of the ROADSIGHT dataset, including image statistics,
  annotation details, and technical specifications. Here ``KB'' stands for kilobytes.}}
  \\label{{tab:dataset-overview}}
  \\centering
  \\begin{{tabular}}{{l p{{0.60\\columnwidth}}}}
    \\toprule
    Attribute & Value \\\\
    \\midrule
{body}
    \\bottomrule
  \\end{{tabular}}
\\end{{table}}
"""


def table_bbox_stats(report):
    """Table 2: per-class box geometry (replaces 5 geometry figures)."""
    per_class = report["class_geometry"]["per_class"]
    blocks = []
    for name, info in per_class.items():
        rows = []
        for label, key, fmt in (("Width", "width", "{:.3f}"),
                                ("Height", "height", "{:.3f}"),
                                ("Area", "area", "{:.3f}"),
                                ("Ratio", "aspect", "{:.3f}")):
            s = info[key]
            rows.append(
                f"      & {label:<7s} & {fmt.format(s['mean'])} $\\pm$ {fmt.format(s['std'])} "
                f"& {fmt.format(s['median'])} & {fmt.format(s['min'])}--{fmt.format(s['max'])} \\\\")
        blocks.append(
            f"      \\multirow{{4}}{{*}}{{{tex_escape(name)}}}\n" + "\n".join(rows))
    body = "\n    \\midrule\n".join(blocks)
    return f"""\\begin{{table}}
  \\caption{{Bounding box statistics per class, showing width, height, area, and
  aspect ratio distributions with normalized coordinates (0--1 range).}}
  \\label{{tab:bbox-stats-classes}}
  \\centering
  \\small
  \\begin{{tabular}}{{l l c c c}}
    \\toprule
      \\textbf{{Class}} & \\textbf{{Metric}} & \\textbf{{Mean $\\pm$ Std}} & \\textbf{{Median}} & \\textbf{{Range}} \\\\
    \\midrule
{body}
    \\bottomrule
  \\end{{tabular}}
\\end{{table}}
"""


def table_split(report):
    """Table 3: split distribution (replaces 5 class-by-split figures)."""
    cd = report["class_distribution"]
    names = list(cd)
    header_cells = " & ".join(f"\\textbf{{{tex_escape(n)}}}" for n in names)

    rows = []
    totals = {n: 0 for n in names}
    total_images = total_instances = 0
    for split in SPLITS:
        s = report["splits"][split]
        counts = [split_instances(s, cd[n]["class_id"]) for n in names]
        for n, c in zip(names, counts):
            totals[n] += c
        total_images += s["images"]
        total_instances += sum(counts)
        cells = " & ".join(f"{c}" for c in counts)
        rows.append(f"      {SPLIT_LABELS[split]:<12s} & {s['images']} & {cells} & {sum(counts)} \\\\")

    total_cells = " & ".join(f"\\textbf{{{totals[n]}}}" for n in names)
    body = "\n".join(rows)
    return f"""\\begin{{table}}
  \\caption{{ROADSIGHT dataset split distribution, detailing image counts and
  class-specific instance allocations across training, validation, and testing sets.}}
  \\label{{tab:data-split-detailed}}
  \\centering
  \\begin{{tabular}}{{l c {'c' * len(names)} c}}
  \\toprule
      & & \\multicolumn{{{len(names) + 1}}}{{c}}{{\\textbf{{Instances}}}} \\\\
    \\cmidrule(lr){{3-{len(names) + 3}}}
      \\textbf{{Split}} & \\textbf{{Images}} & {header_cells} & \\textbf{{Total}} \\\\
    \\midrule
{body}
    \\midrule
      \\textbf{{Total}} & \\textbf{{{total_images}}} & {total_cells} & \\textbf{{{total_instances}}} \\\\
  \\bottomrule
  \\end{{tabular}}
\\end{{table}}
"""


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def _apply_style(plt):
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.6,
        "axes.edgecolor": "#666666",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,  # embed TrueType so the PDF is print-safe
        "ps.fonttype": 42,
    })


def _save(fig, name):
    """Write both a vector PDF (for LaTeX) and a PNG (for preview)."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, dpi in (("pdf", None), ("png", 300)):
        path = OUTPUT_DIR / f"{name}.{ext}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        paths.append(path)
    return paths


def figure_dataset_statistics(report, figure_json):
    """One 4-panel figure replacing 12 of the audit figures.

    (a) class counts per split — the composition tables' visual summary;
    (b) box area per class, log scale — the class scale imbalance;
    (c) width vs height by class — shape/scale clusters;
    (d) box-centre heatmap — spatial bias, which no table captures.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    _apply_style(plt)
    cd = report["class_distribution"]
    names = list(cd)
    colors = [cd[n]["color"] for n in names]

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.1))

    # (a) stacked class counts per split
    ax = axes[0]
    bottom = np.zeros(len(SPLITS))
    for name in names:
        vals = np.array([split_instances(report["splits"][s], cd[name]["class_id"])
                         for s in SPLITS], dtype=float)
        ax.bar([SPLIT_LABELS[s] for s in SPLITS], vals, bottom=bottom, width=0.6,
               color=cd[name]["color"], label=name)
        bottom += vals
    for i, total in enumerate(bottom):
        ax.text(i, total + bottom.max() * 0.02, f"{int(total)}", ha="center",
                va="bottom", fontsize=8, color="#333333")
    ax.set_ylim(0, bottom.max() * 1.15)
    ax.set_ylabel("Instances")
    ax.set_title("(a) Instances per split")
    ax.xaxis.grid(False)

    # (b) box area by class (log)
    ax = axes[1]
    area_stats = figure_json["bbox_area_by_class"]["stats_by_class"]
    data = [np.array(figure_json["_areas_by_class"][n], dtype=float) for n in names]
    bp = ax.boxplot([d[d > 0] for d in data], patch_artist=True, widths=0.6,
                    showfliers=True,
                    flierprops=dict(marker="o", markersize=2, markerfacecolor="#888888",
                                    markeredgecolor="none", alpha=0.4))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor("white")
    for element in ("whiskers", "caps"):
        for line in bp[element]:
            line.set_color("#888888")
    for line in bp["medians"]:
        line.set_color("black")
        line.set_linewidth(1.4)
    ax.set_yscale("log")
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("Box area (px$^2$)")
    ax.set_title("(b) Box area by class")
    ax.xaxis.grid(False)

    # (c) width vs height by class
    ax = axes[2]
    scatter = figure_json["bbox_width_height_scatter"]["points_by_class"]
    for name in names:
        pts = scatter[name]
        ax.scatter(pts["width_px"], pts["height_px"], s=8, alpha=0.55,
                   color=cd[name]["color"], edgecolors="none", label=name)
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.set_title("(c) Box width vs. height")

    # (d) box-centre heatmap
    ax = axes[3]
    heat = np.array(figure_json["object_center_heatmap"]["counts"], dtype=float)
    ramp = LinearSegmentedColormap.from_list(
        "blues", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#184f95", "#0d366b"])
    im = ax.imshow(heat.T, origin="upper", extent=[0, 1, 1, 0], cmap=ramp,
                   interpolation="nearest", aspect=640 / 960)
    ax.set_xlabel("$x$ centre (normalized)")
    ax.set_ylabel("$y$ centre (normalized)")
    ax.set_title("(d) Box centre distribution")
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("Instances", fontsize=8)

    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(names), frameon=False,
               markerscale=2.2, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    return _save(fig, "fig_dataset_statistics")


def collect_figure_json():
    """Load the audit's companion JSONs, plus raw per-class areas for the boxplot."""
    figure_dir = REPORT_PATH.parent
    data = {}
    for name in ("bbox_area_by_class", "bbox_width_height_scatter", "object_center_heatmap"):
        data[name] = json.loads((figure_dir / f"{name}.json").read_text(encoding="utf-8"))
    # The area boxplot needs the underlying values; derive them from the scatter,
    # which stores every instance's width and height in pixels.
    scatter = data["bbox_width_height_scatter"]["points_by_class"]
    data["_areas_by_class"] = {
        name: [w * h for w, h in zip(pts["width_px"], pts["height_px"])]
        for name, pts in scatter.items()
    }
    return data


def main():
    report = load_report()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tables = {
        "table1_dataset_overview.tex": table_overview(report),
        "table2_bbox_stats.tex": table_bbox_stats(report),
        "table3_split_distribution.tex": table_split(report),
    }
    for filename, content in tables.items():
        (OUTPUT_DIR / filename).write_text(content, encoding="utf-8")
        print(f"wrote {OUTPUT_DIR / filename}")

    figure_json = collect_figure_json()
    for path in figure_dataset_statistics(report, figure_json):
        print(f"wrote {path}")

    print(f"\nAssets in {OUTPUT_DIR}")
    print("Include in LaTeX with, e.g.:")
    print(r"  \input{tables/table1_dataset_overview}")
    print(r"  \includegraphics[width=\linewidth]{figures/fig_dataset_statistics}")


if __name__ == "__main__":
    main()
