#!/usr/bin/env python3
"""
Publication figure catalogue for the ROADSIGHT dataset.

``dataset_analysis.py`` is the internal audit — every statistic, every validation
issue, 17 figures. That set is diagnostic rather than publishable: some of its
figures plot a single value, and several encode the same class-by-split matrix
more than once. This script instead renders the full catalogue of figures the
dataset actually supports, so they can be picked from when laying out a paper.

Every figure is emitted three ways:

  * ``<name>.pdf`` — vector, for ``\\includegraphics``
  * ``<name>.png`` — 300 dpi, for preview
  * ``<name>.json`` — the exact data plotted, so any number in a figure can be
    quoted or re-plotted without re-deriving it

Figures are sized at 3.33 in, one ACM sigconf column, so LaTeX places them 1:1 and
does not shrink the labels. The qualitative montage is additionally emitted at full
width, because six aerial frames are unreadable in a single column.

Table numbers ship as JSON (``table_*.json``) rather than as ``.tex`` — nothing
here writes to the paper.
"""

import json
from pathlib import Path

import numpy as np

import dataset_analysis as da
from dataset_analysis import (
    SIZE_CATEGORIES,
    SIZE_CATEGORY_THRESHOLDS,
    SPLITS,
    build_report,
    calc_stats,
    class_color,
    class_name,
)

OUTPUT_DIR = Path(__file__).resolve().parent / ".figure" / "paper"

SPLIT_LABELS = {"train": "Train", "valid": "Val", "test": "Test"}
SPLIT_PALETTE = {"train": "#2a78d6", "valid": "#1baf7a", "test": "#eda100"}
SIZE_COLORS = {"small": "#cde2fb", "medium": "#3987e5", "large": "#0d366b"}
ACCENT = "#e34948"
MUTED = "#52514e"

# One ACM sigconf column; the two-column span is 7.05 in.
COL_W = 3.33
FULL_W = 7.05


def _apply_style(plt):
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.5,
        "axes.edgecolor": "#666666",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,  # embed TrueType so the PDF is print-safe
        "ps.fonttype": 42,
    })


def _save(fig, name, data):
    """Write a figure as PDF + PNG *and* its companion JSON.

    ``data`` is a required argument on purpose: a figure whose underlying numbers
    cannot be recovered is not much use when writing a paper around it.
    """
    import matplotlib.pyplot as plt

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext, dpi in (("pdf", None), ("png", 300)):
        fig.savefig(OUTPUT_DIR / f"{name}.{ext}", dpi=dpi, bbox_inches="tight")
    (OUTPUT_DIR / f"{name}.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8")
    plt.close(fig)
    print(f"  {name}")
    return name


def _style_boxplot(bp, colors):
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor("white")
    for element in ("whiskers", "caps"):
        for line in bp[element]:
            line.set_color("#888888")
    for line in bp["medians"]:
        line.set_color("black")
        line.set_linewidth(1.3)


def _class_ticklabels(ax, names, positions=None, rotation=25):
    """Label the x axis with class names.

    Positions are set explicitly: with shared axes matplotlib accumulates tick
    locators, so setting labels alone raises a count mismatch.
    """
    ax.set_xticks(range(1, len(names) + 1) if positions is None else positions)
    ax.set_xticklabels(names, rotation=rotation, ha="right")


def _by_class(raw, key, cid, positive_only=False):
    """Per-instance values of ``key`` belonging to one class."""
    cls = np.array(raw["class_ids"])
    vals = np.array([v for v, c in zip(raw[key], cls) if c == cid and v is not None],
                    dtype=float)
    return vals[vals > 0] if positive_only else vals


# --------------------------------------------------------------------------- #
# Composition
# --------------------------------------------------------------------------- #
def fig_class_distribution(ctx):
    plt, report = ctx["plt"], ctx["report"]
    cd = report["class_distribution"]
    names = list(cd)
    counts = [cd[n]["count"] for n in names]
    order = np.argsort(counts)
    o_names = [names[i] for i in order]
    o_counts = [counts[i] for i in order]
    total = sum(counts)

    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    bars = ax.barh(o_names, o_counts, color=[cd[n]["color"] for n in o_names], height=0.62)
    for bar, c in zip(bars, o_counts):
        ax.text(bar.get_width() + total * 0.012, bar.get_y() + bar.get_height() / 2,
                f"{c} ({c / total * 100:.1f}%)", va="center", ha="left",
                fontsize=6.5, color=MUTED)
    ax.set_xlim(0, max(counts) * 1.35)
    ax.set_xlabel("Instances")
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    fig.tight_layout()
    return _save(fig, "class_distribution", {
        "chart": "horizontal_bar", "measure": "instances",
        "classes": o_names, "counts": o_counts, "total": total,
        "percent": [round(c / total * 100, 2) for c in o_counts]})


def fig_class_distribution_by_split(ctx):
    plt, report = ctx["plt"], ctx["report"]
    cd = report["class_distribution"]
    names = list(cd)
    x = np.arange(len(names))
    width = 0.26

    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    series = {}
    for i, split in enumerate(SPLITS):
        vals = [report["splits"][split]["instances"][cd[n]["class_id"]] for n in names]
        series[split] = vals
        ax.bar(x + (i - 1) * width, vals, width, label=SPLIT_LABELS[split],
               color=SPLIT_PALETTE[split])
    _class_ticklabels(ax, names, positions=x)
    ax.set_ylabel("Instances")
    ax.legend(frameon=False, ncol=3, fontsize=6.5)
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    fig.tight_layout()
    return _save(fig, "class_distribution_by_split", {
        "chart": "grouped_bar", "measure": "instances",
        "classes": names, "series": series})


def fig_class_split_composition(ctx):
    plt, report = ctx["plt"], ctx["report"]
    cd = report["class_distribution"]
    names = list(cd)

    counts = {s: np.array([report["splits"][s]["instances"][cd[n]["class_id"]]
                           for n in names], dtype=float) for s in SPLITS}
    totals = sum(counts[s] for s in SPLITS)
    totals[totals == 0] = 1

    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    left = np.zeros(len(names))
    percent = {}
    for split in SPLITS:
        frac = counts[split] / totals * 100
        percent[split] = frac.round(2).tolist()
        ax.barh(names, frac, left=left, color=SPLIT_PALETTE[split],
                label=SPLIT_LABELS[split], height=0.62)
        for i, (f_val, l_val) in enumerate(zip(frac, left)):
            if f_val >= 8:
                ax.text(l_val + f_val / 2, i, f"{f_val:.0f}", ha="center", va="center",
                        color="white", fontsize=6, fontweight="bold")
        left += frac
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of instances (%)")
    ax.legend(frameon=False, ncol=3, fontsize=6.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.28))
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    fig.tight_layout()
    return _save(fig, "class_split_composition", {
        "chart": "stacked_bar_100", "classes": names,
        "split_percent": percent,
        "split_counts": {s: counts[s].astype(int).tolist() for s in SPLITS}})


def fig_split_overview(ctx):
    plt, report = ctx["plt"], ctx["report"]
    images = [report["splits"][s]["images"] for s in SPLITS]
    instances = [report["splits"][s]["total_instances"] for s in SPLITS]

    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.9))
    for ax, vals, title in ((axes[0], images, "Images"), (axes[1], instances, "Instances")):
        bars = ax.bar([SPLIT_LABELS[s] for s in SPLITS], vals,
                      color=[SPLIT_PALETTE[s] for s in SPLITS], width=0.6)
        total = sum(vals)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + total * 0.015,
                    f"{v}\n{v / total * 100:.0f}%", ha="center", va="bottom",
                    fontsize=6, color=MUTED)
        ax.set_ylim(0, max(vals) * 1.32)
        ax.set_title(title, fontsize=8)
        ax.yaxis.grid(True)
        ax.xaxis.grid(False)
    fig.tight_layout()
    return _save(fig, "split_overview", {
        "chart": "bar", "splits": SPLITS, "images": images, "instances": instances})


def fig_annotation_coverage(ctx):
    plt, report = ctx["plt"], ctx["report"]
    labels = [SPLIT_LABELS[s] for s in SPLITS]
    annotated = [report["splits"][s]["annotated"] for s in SPLITS]
    background = [report["splits"][s]["unannotated"] for s in SPLITS]

    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    ax.bar(labels, annotated, color="#2a78d6", label="Annotated", width=0.55)
    ax.bar(labels, background, bottom=annotated, color=ACCENT,
           label="Background", width=0.55)
    for i, (a, b) in enumerate(zip(annotated, background)):
        ax.text(i, a / 2, str(a), ha="center", va="center", color="white",
                fontsize=6.5, fontweight="bold")
        if b:
            ax.text(i, a + b + max(annotated) * 0.02, str(b), ha="center",
                    va="bottom", fontsize=6, color=MUTED)
    ax.set_ylabel("Images")
    ax.legend(frameon=False, ncol=2, fontsize=6.5)
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    fig.tight_layout()
    return _save(fig, "annotation_coverage", {
        "chart": "stacked_bar", "splits": SPLITS,
        "annotated": annotated, "background": background})


def fig_objects_per_image(ctx):
    plt, raw = ctx["plt"], ctx["raw"]
    opi = np.array(raw["objects_per_image"])
    max_opi = int(opi.max()) if opi.size else 1
    counts, _ = np.histogram(opi, bins=np.arange(0.5, max_opi + 1.5, 1))

    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    ax.bar(range(1, max_opi + 1), counts, color="#2a78d6", width=0.8)
    for x, c in zip(range(1, max_opi + 1), counts):
        ax.text(x, c + counts.max() * 0.02, str(int(c)), ha="center", va="bottom",
                fontsize=6.5, color=MUTED)
    ax.set_ylim(0, counts.max() * 1.16)
    ax.set_xticks(range(1, max_opi + 1))
    ax.set_xlabel("Instances per image")
    ax.set_ylabel("Images")
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    fig.tight_layout()
    return _save(fig, "objects_per_image", {
        "chart": "histogram",
        "objects_per_image": list(range(1, max_opi + 1)),
        "image_counts": counts.tolist(),
        "mean": round(float(opi.mean()), 3) if opi.size else 0.0,
        "median": round(float(np.median(opi)), 3) if opi.size else 0.0})


# --------------------------------------------------------------------------- #
# Box geometry
# --------------------------------------------------------------------------- #
def fig_bbox_dimension_distributions(ctx):
    plt, raw = ctx["plt"], ctx["raw"]
    dims = [("widths_px", "Width (px)"), ("heights_px", "Height (px)"),
            ("bbox_areas_px", "Area (px$^2$)"), ("aspect_px", "Aspect (w/h)")]

    fig, axes = plt.subplots(2, 2, figsize=(COL_W, 2.9))
    histograms = {}
    for ax, (key, label) in zip(axes.ravel(), dims):
        vals = np.array([v for v in raw[key] if v is not None], dtype=float)
        plot_vals = vals[vals <= np.percentile(vals, 99)] if vals.size else vals
        counts, edges = np.histogram(plot_vals, bins=24)
        ax.hist(plot_vals, bins=24, color="#2a78d6", edgecolor="white", linewidth=0.3)
        med = float(np.median(vals)) if vals.size else 0.0
        ax.axvline(med, color=ACCENT, linewidth=1.1, linestyle="--")
        ax.set_xlabel(label, fontsize=7)
        ax.set_ylabel("Count", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.yaxis.grid(True)
        ax.xaxis.grid(False)
        histograms[key] = {
            "bin_edges": [round(e, 4) for e in edges.tolist()],
            "counts": counts.tolist(), "median": round(med, 4),
            "note": "histogram clipped at the 99th percentile; median uses all values"}
    fig.tight_layout()
    return _save(fig, "bbox_dimension_distributions", {
        "chart": "histogram_small_multiples", "unit": "pixels",
        "histograms": histograms})


def _class_boxplot(ctx, key, name, ylabel, log=True, hline=None, hlabel=None):
    plt, raw = ctx["plt"], ctx["raw"]
    ids = ctx["present_ids"]
    data = [_by_class(raw, key, cid, positive_only=True) for cid in ids]
    keep = [i for i, d in enumerate(data) if d.size]

    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    if keep:
        bp = ax.boxplot([data[i] for i in keep], patch_artist=True, widths=0.6,
                        showfliers=True,
                        flierprops=dict(marker="o", markersize=1.8,
                                        markerfacecolor="#888888",
                                        markeredgecolor="none", alpha=0.4))
        _style_boxplot(bp, [class_color(ids[i]) for i in keep])
        _class_ticklabels(ax, [class_name(ids[i]) for i in keep])
        if log:
            ax.set_yscale("log")
    if hline is not None:
        ax.axhline(hline, color="#888888", linewidth=1.0, linestyle=":")
        if hlabel:
            ax.text(ax.get_xlim()[1], hline, f" {hlabel}", color="#888888",
                    fontsize=6, va="center", ha="left")
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    fig.tight_layout()
    return _save(fig, name, {
        "chart": "boxplot", "measure": key, "scale": "log" if log else "linear",
        "classes": [class_name(ids[i]) for i in keep],
        "stats_by_class": {class_name(ids[i]): calc_stats(list(data[i])) for i in keep}})


def fig_bbox_area_by_class(ctx):
    return _class_boxplot(ctx, "bbox_areas_px", "bbox_area_by_class",
                          "Box area (px$^2$)", log=True)


def fig_bbox_aspect_ratio_by_class(ctx):
    return _class_boxplot(ctx, "aspect_px", "bbox_aspect_ratio_by_class",
                          "Aspect ratio (w/h)", log=True, hline=1.0, hlabel="square")


def fig_bbox_wh_by_class(ctx):
    """Width and height side by side — separates scale from shape per class."""
    plt, raw = ctx["plt"], ctx["raw"]
    ids = ctx["present_ids"]
    names = [class_name(c) for c in ids]

    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 3.3), sharex=True)
    stats = {}
    for ax, key, label in ((axes[0], "widths_px", "Width (px)"),
                           (axes[1], "heights_px", "Height (px)")):
        data = [_by_class(raw, key, cid, positive_only=True) for cid in ids]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=True,
                        flierprops=dict(marker="o", markersize=1.8,
                                        markerfacecolor="#888888",
                                        markeredgecolor="none", alpha=0.4))
        _style_boxplot(bp, [class_color(c) for c in ids])
        ax.set_ylabel(label)
        ax.yaxis.grid(True)
        ax.xaxis.grid(False)
        stats[key] = {n: calc_stats(list(d)) for n, d in zip(names, data)}
    _class_ticklabels(axes[1], names)
    fig.tight_layout()
    return _save(fig, "bbox_wh_by_class", {
        "chart": "boxplot_pair", "measure": ["widths_px", "heights_px"],
        "classes": names, "stats_by_class": stats})


def fig_bbox_width_height_scatter(ctx):
    plt, raw = ctx["plt"], ctx["raw"]
    cls = np.array(raw["class_ids"])
    w = np.array(raw["widths_px"])
    h = np.array(raw["heights_px"])

    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    points = {}
    for cid in ctx["present_ids"]:
        m = cls == cid
        ax.scatter(w[m], h[m], s=4, alpha=0.55, color=class_color(cid),
                   edgecolors="none", label=class_name(cid))
        points[class_name(cid)] = {
            "width_px": [round(float(v), 2) for v in w[m]],
            "height_px": [round(float(v), 2) for v in h[m]]}
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.legend(frameon=False, markerscale=2.5, fontsize=6, loc="upper left")
    fig.tight_layout()
    return _save(fig, "bbox_width_height_scatter", {
        "chart": "scatter", "x": "width_px", "y": "height_px",
        "points_by_class": points})


def fig_bbox_area_cdf_by_class(ctx):
    """Cumulative normalized-area curve — the clearest view of scale imbalance."""
    plt, raw = ctx["plt"], ctx["raw"]

    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    curves = {}
    for cid in ctx["present_ids"]:
        vals = np.sort(_by_class(raw, "areas", cid, positive_only=True))
        if not vals.size:
            continue
        y = np.arange(1, vals.size + 1) / vals.size
        ax.plot(vals, y, color=class_color(cid), linewidth=1.4, label=class_name(cid))
        curves[class_name(cid)] = {
            "area_normalized": [round(float(v), 6) for v in vals],
            "cumulative_fraction": [round(float(v), 6) for v in y],
            "median": round(float(np.median(vals)), 6)}
    ax.set_xscale("log")
    ax.set_xlabel("Box area (fraction of frame)")
    ax.set_ylabel("Cumulative share")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    fig.tight_layout()
    return _save(fig, "bbox_area_cdf_by_class", {
        "chart": "cdf", "measure": "area_normalized", "scale": "log",
        "note": "curves further left are smaller objects",
        "curves_by_class": curves})


def fig_instance_size_categories(ctx):
    plt, report = ctx["plt"], ctx["report"]
    per_class = report["class_geometry"]["per_class"]
    names = list(per_class)

    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    left = np.zeros(len(names))
    counts = {}
    for cat in SIZE_CATEGORIES:
        vals = np.array([per_class[n]["size_categories"][cat] for n in names], dtype=float)
        counts[cat] = vals.astype(int).tolist()
        ax.barh(names, vals, left=left, color=SIZE_COLORS[cat], label=cat, height=0.62)
        for i, (v, l_val) in enumerate(zip(vals, left)):
            if v > 0 and v / max(vals.sum(), 1) > 0.04:
                ax.text(l_val + v / 2, i, str(int(v)), ha="center", va="center",
                        fontsize=6, fontweight="bold",
                        color="#0b0b0b" if cat == "small" else "white")
        left += vals
    ax.set_xlabel("Instances")
    ax.legend(frameon=False, ncol=3, fontsize=6.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.30))
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    fig.tight_layout()
    return _save(fig, "instance_size_categories", {
        "chart": "stacked_bar", "classes": names, "counts": counts,
        "thresholds": report["class_geometry"]["size_category_thresholds"],
        "threshold_fractions": {"small_max": SIZE_CATEGORY_THRESHOLDS[0],
                                "medium_max": SIZE_CATEGORY_THRESHOLDS[1]}})


# --------------------------------------------------------------------------- #
# Spatial
# --------------------------------------------------------------------------- #
def fig_box_center_heatmap(ctx):
    plt, raw, report = ctx["plt"], ctx["raw"], ctx["report"]
    from matplotlib.colors import LinearSegmentedColormap

    ip = report["image_properties"]
    aspect = (ip["height"]["median"] or 1) / (ip["width"]["median"] or 1)
    ny = 12
    nx = max(int(round(ny / aspect)), 12)
    heat, xedges, yedges = np.histogram2d(
        np.array(raw["x_centers"]), np.array(raw["y_centers"]),
        bins=[nx, ny], range=[[0, 1], [0, 1]])

    ramp = LinearSegmentedColormap.from_list(
        "blues", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#184f95", "#0d366b"])
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    im = ax.imshow(heat.T, origin="upper", extent=[0, 1, 1, 0], cmap=ramp,
                   interpolation="nearest", aspect=aspect)
    ax.set_xlabel("$x$ centre (normalized)")
    ax.set_ylabel("$y$ centre (normalized)")
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Instances", fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    fig.tight_layout()
    return _save(fig, "box_center_heatmap", {
        "chart": "heatmap_2d", "x": "center_x", "y": "center_y",
        "note": "grid matches the frame aspect ratio",
        "x_edges": [round(e, 4) for e in xedges.tolist()],
        "y_edges": [round(e, 4) for e in yedges.tolist()],
        "counts": heat.astype(int).tolist()})


def fig_box_center_scatter_by_class(ctx):
    plt, raw, report = ctx["plt"], ctx["raw"], ctx["report"]
    ip = report["image_properties"]
    aspect = (ip["height"]["median"] or 1) / (ip["width"]["median"] or 1)
    cls = np.array(raw["class_ids"])
    xc = np.array(raw["x_centers"])
    yc = np.array(raw["y_centers"])

    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    points = {}
    for cid in ctx["present_ids"]:
        m = cls == cid
        ax.scatter(xc[m], yc[m], s=4, alpha=0.5, color=class_color(cid),
                   edgecolors="none", label=class_name(cid))
        points[class_name(cid)] = {
            "x": [round(float(v), 4) for v in xc[m]],
            "y": [round(float(v), 4) for v in yc[m]]}
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)  # image coordinates: y grows downward
    ax.set_aspect(aspect)
    ax.set_xlabel("$x$ centre (normalized)")
    ax.set_ylabel("$y$ centre (normalized)")
    ax.legend(frameon=False, markerscale=2.5, fontsize=6, loc="upper left",
              bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    return _save(fig, "box_center_scatter_by_class", {
        "chart": "scatter", "x": "center_x", "y": "center_y",
        "note": "y axis inverted to match image coordinates",
        "points_by_class": points})


# --------------------------------------------------------------------------- #
# Structure
# --------------------------------------------------------------------------- #
def fig_class_cooccurrence(ctx):
    plt, raw, report = ctx["plt"], ctx["raw"], ctx["report"]
    from matplotlib.colors import LinearSegmentedColormap

    names = list(report["class_distribution"])
    k = len(names)
    matrix = np.zeros((k, k), dtype=int)
    for key, count in raw["cooccurrence"].items():
        a, b = (int(v) for v in key.split(","))
        if a < k and b < k:
            matrix[a, b] = count
            matrix[b, a] = count

    ramp = LinearSegmentedColormap.from_list(
        "blues", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#184f95", "#0d366b"])
    fig, ax = plt.subplots(figsize=(COL_W, 2.9))
    im = ax.imshow(matrix, cmap=ramp)
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=6.5)
    ax.set_yticklabels(names, fontsize=6.5)
    ax.grid(False)
    thresh = matrix.max() * 0.55 if matrix.max() else 1
    for i in range(k):
        for j in range(k):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=6.5,
                    color="white" if matrix[i, j] > thresh else "#0b0b0b")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Images", fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    fig.tight_layout()
    return _save(fig, "class_cooccurrence", {
        "chart": "matrix", "classes": names,
        "note": "diagonal = images containing the class; off-diagonal = images with both",
        "matrix": matrix.tolist()})


# --------------------------------------------------------------------------- #
# Image properties
# --------------------------------------------------------------------------- #
def fig_image_file_size_distribution(ctx):
    plt, raw, report = ctx["plt"], ctx["raw"], ctx["report"]
    sizes = raw["image_props"]["sizes_kb"]
    fs = report["dataset_overview"]["file_size_kb"]

    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    counts, edges, _ = ax.hist(sizes, bins=26, color="#1baf7a", edgecolor="white",
                               linewidth=0.3)
    ax.axvline(fs["avg"], color=ACCENT, linewidth=1.1, linestyle="--")
    ax.text(fs["avg"], ax.get_ylim()[1] * 0.92, f" avg {fs['avg']:.0f} KB",
            color=ACCENT, fontsize=6.5, ha="left", va="top")
    ax.set_xlabel("File size (KB)")
    ax.set_ylabel("Images")
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    fig.tight_layout()
    return _save(fig, "image_file_size_distribution", {
        "chart": "histogram", "unit": "KB",
        "bin_edges": [round(e, 2) for e in edges.tolist()],
        "counts": counts.astype(int).tolist(),
        "min": fs["min"], "max": fs["max"], "avg": fs["avg"], "median": fs["median"]})


# --------------------------------------------------------------------------- #
# Qualitative
# --------------------------------------------------------------------------- #
def fig_annotated_samples(ctx, width, name):
    """Ground-truth box montage, rendered at a given page width."""
    plt = ctx["plt"]
    from matplotlib.patches import Rectangle

    samples = da._select_sample_images(n=6)
    if not samples:
        return None

    cols, rows = 2, 3
    first = da._load_display(samples[0][0])
    cell_aspect = first.shape[0] / first.shape[1]
    fig, axes = plt.subplots(rows, cols,
                             figsize=(width, rows * (width / cols) * cell_aspect + 0.45))
    axes = np.atleast_1d(axes).ravel()

    used, manifest = set(), []
    label_fs = 4.5 if width < 5 else 6.5
    for ax, (img_path, split) in zip(axes, samples):
        disp = da._load_display(img_path)
        h, w = disp.shape[:2]
        if disp.ndim == 2:
            ax.imshow(disp, cmap="gray", vmin=0, vmax=1)
        else:
            ax.imshow(disp)
        label_path = da.resolve_split_dir(split) / "labels" / f"{img_path.stem}.txt"
        instances, _ = da.parse_label_file(label_path, split)
        boxes = []
        for inst in instances:
            col = class_color(inst.class_id)
            x0, y0 = (inst.cx - inst.w / 2) * w, (inst.cy - inst.h / 2) * h
            ax.add_patch(Rectangle((x0, y0), inst.w * w, inst.h * h, fill=False,
                                   edgecolor=col, linewidth=1.0))
            ax.text(x0 + 1, max(y0 - 2, 8), class_name(inst.class_id),
                    fontsize=label_fs, color="white", va="bottom",
                    bbox=dict(boxstyle="square,pad=0.1", fc=col, ec="none"))
            used.add(inst.class_id)
            boxes.append({"class": class_name(inst.class_id),
                          "bbox_cxcywh": [round(inst.cx, 4), round(inst.cy, 4),
                                          round(inst.w, 4), round(inst.h, 4)]})
        ax.set_xticks([]); ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_edgecolor("#999999")
        ax.set_xlabel(f"{img_path.stem} · {split}", fontsize=6, color=MUTED)
        manifest.append({"image": img_path.name, "split": split, "instances": boxes})

    for ax in axes[len(samples):]:
        ax.axis("off")

    handles = [Rectangle((0, 0), 1, 1, fc=class_color(c), ec="none") for c in sorted(used)]
    # A single legend row does not fit a 3.33in figure; bbox_inches="tight" would
    # then widen the saved page past one column. Wrap to two columns when narrow.
    ncol = len(handles) if width >= 5 else min(2, len(handles))
    legend_rows = -(-len(handles) // max(ncol, 1))
    fig.legend(handles, [class_name(c) for c in sorted(used)], loc="lower center",
               ncol=ncol, frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.035 * legend_rows, 1, 1))
    return _save(fig, name, {
        "chart": "image_montage", "page_width_in": width,
        "note": "qualitative examples; boxes in YOLO-normalised cx cy w h",
        "samples": manifest})


# --------------------------------------------------------------------------- #
# Table data (JSON, not LaTeX)
# --------------------------------------------------------------------------- #
def write_table_json(report):
    """Emit the numbers behind each paper table, for hand typesetting."""
    ov = report["dataset_overview"]
    ip = report["image_properties"]
    bb = report["bounding_boxes"]
    val = report["validation"]

    overview = {
        "total_images": ov["total_images"],
        "images_with_classes": ov["images_with_annotations"],
        "background_images": ov["background_images"],
        "total_annotations": ov["total_annotations"],
        "num_classes": ov["num_classes"],
        "class_names": ov["class_names"],
        "instances_per_image": bb["objects_per_image"],
        "dataset_type": ov["dataset_type"],
        "image_format": ov["image_format"],
        "annotation_format": ov["annotation_format"],
        "image_resolution": ov["original_resolution"],
        "aspect_ratio": ov["aspect_ratio"],
        "color_space": ov["color_space"],
        "color_channels": 3,
        "bit_depth": "8-bit per channel",
        "file_size_kb": ov["file_size_kb"],
        "training_resolution": ov["training_resolution"],
        # No figure is drawn for these three: each holds a single value.
        "resolutions": ip["resolutions"],
        "pixel_modes": ip["modes"],
        "file_formats": ip["formats"],
        "validation": {"total_issues": val["total_issues"], "clean": val["clean"],
                       "issues": val["issues"]},
    }

    bbox_stats = {
        name: {key: info[key] for key in
               ("instances", "width", "height", "area", "aspect",
                "width_px", "height_px", "area_px", "aspect_px", "size_categories")}
        for name, info in report["class_geometry"]["per_class"].items()
    }

    cd = report["class_distribution"]
    names = list(cd)
    per_split = {}
    for split in SPLITS:
        s = report["splits"][split]
        counts = {n: s["instances"][cd[n]["class_id"]] for n in names}
        per_split[split] = {"images": s["images"], "annotated": s["annotated"],
                            "background": s["unannotated"], "instances": counts,
                            "total_instances": sum(counts.values())}
    split_table = {
        "classes": names,
        "class_ids": {n: cd[n]["class_id"] for n in names},
        "per_split": per_split,
        "totals": {"images": ov["total_images"],
                   "instances": {n: cd[n]["count"] for n in names},
                   "total_instances": ov["total_annotations"]},
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, payload in (("table_dataset_overview.json", overview),
                              ("table_bbox_stats.json", bbox_stats),
                              ("table_split_distribution.json", split_table)):
        (OUTPUT_DIR / filename).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  {filename}")


# --------------------------------------------------------------------------- #
FIGURE_BUILDERS = [
    # composition
    fig_class_distribution, fig_class_distribution_by_split,
    fig_class_split_composition, fig_split_overview, fig_annotation_coverage,
    fig_objects_per_image,
    # box geometry
    fig_bbox_dimension_distributions, fig_bbox_area_by_class,
    fig_bbox_aspect_ratio_by_class, fig_bbox_wh_by_class,
    fig_bbox_width_height_scatter, fig_bbox_area_cdf_by_class,
    fig_instance_size_categories,
    # spatial
    fig_box_center_heatmap, fig_box_center_scatter_by_class,
    # structure
    fig_class_cooccurrence,
    # image properties
    fig_image_file_size_distribution,
]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("building dataset report ...")
    report, raw = build_report()
    _apply_style(plt)

    ctx = {"plt": plt, "report": report, "raw": raw,
           "present_ids": sorted(set(raw["class_ids"]))}

    print(f"\nfigures (pdf + png + json) -> {OUTPUT_DIR}")
    made = [builder(ctx) for builder in FIGURE_BUILDERS]
    made.append(fig_annotated_samples(ctx, COL_W, "annotated_samples"))
    made.append(fig_annotated_samples(ctx, FULL_W, "annotated_samples_wide"))
    made = [m for m in made if m]

    print("\ntable data:")
    write_table_json(report)

    ip, val = report["image_properties"], report["validation"]
    print(f"\n{len(made)} figures in {OUTPUT_DIR}")
    print("Not drawn (single-valued; see table_dataset_overview.json):")
    print(f"  image resolution/mode/format: {ip['resolutions']}, {ip['modes']}, "
          f"{ip['formats']}")
    print(f"  annotation issues: {val['total_issues']} across "
          f"{len(val['issues'])} type(s)")


if __name__ == "__main__":
    main()
