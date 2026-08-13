#!/usr/bin/env python3
"""Generate the four ROADSIGHT figure-selection candidates.

One chart uses current repository data (altitude versus apparent box scale).
The other three require experiments that have not been run yet.  Their CSV
inputs therefore contain explicitly illustrative values, and the resulting
figures are permanently watermarked until every row is marked ``measured``.

Run from the repository root or ``codebase/``:

    python codebase/generate_figure_candidates.py

Replace the values in ``paper/fig/candidates/data/*.csv`` after the experiments
and change ``data_status`` to ``measured``.  The watermark disappears only when
all rows in that input are measured.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "codebase" / "data"
PAPER_DIR = ROOT / "paper"
OUT_DIR = PAPER_DIR / "fig" / "candidates"
INPUT_DIR = OUT_DIR / "data"
METADATA_PATH = DATA_DIR / "metadata.json"
DATA_YAML = DATA_DIR / "data.yaml"
# Written by dataset_analysis.py. Candidate E reads its numbers from there
# rather than re-counting the labels, so the figure and the paper's season table
# cannot disagree about the same cell.
SEASON_TABLE_PATH = PAPER_DIR / "fig" / "dataset" / "table_capture_season.json"
SEASON_ORDER = ("summer", "winter", "autumn")
SPLIT_ORDER = ("train", "valid", "test")

CLASS_COLORS = {
    "roundabout": "#2a78d6",
    "t_intersection": "#1baf7a",
    "x_intersection": "#eda100",
}
SEASON_COLORS = {
    "Summer": "#3f7fba",
    "Winter": "#58a9a3",
    "Autumn": "#d98b32",
}
BACKEND_COLORS = {
    "PyTorch": "#4c78a8",
    "ONNX": "#72b7b2",
    "TensorRT": "#f58518",
    "OpenVINO": "#54a24b",
    "NCNN": "#b279a2",
    "TFLite": "#e45756",
}
PRECISION_MARKERS = {"FP32": "o", "FP16": "s", "INT8": "^"}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.edgecolor": "#777777",
            "axes.linewidth": 0.7,
            "axes.grid": True,
            "grid.color": "#dedede",
            "grid.linewidth": 0.45,
            "grid.linestyle": "-",
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save(fig: plt.Figure, stem: str) -> list[str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"{stem}.png"
    pdf = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png, dpi=240, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    return [str(png.relative_to(PAPER_DIR)), str(pdf.relative_to(PAPER_DIR))]


def is_measured(frame: pd.DataFrame) -> bool:
    return (
        "data_status" in frame
        and len(frame) > 0
        and frame["data_status"].astype(str).str.lower().eq("measured").all()
    )


def add_status_banner(fig: plt.Figure, measured: bool) -> None:
    if measured:
        fig.text(
            0.995,
            0.012,
            "MEASURED DATA",
            ha="right",
            va="bottom",
            color="#25734a",
            fontsize=8,
            fontweight="bold",
        )
    else:
        fig.text(
            0.5,
            0.018,
            "LAYOUT PREVIEW — ILLUSTRATIVE VALUES — DO NOT CITE",
            ha="center",
            va="bottom",
            color="#a13a2a",
            fontsize=9,
            fontweight="bold",
            bbox={"facecolor": "#fff2e8", "edgecolor": "#d8a08d", "pad": 3},
        )


def load_classes() -> list[str]:
    data = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8")) or {}
    names = data.get("names", [])
    if isinstance(names, dict):
        return [names[key] for key in sorted(names)]
    return list(names)


def cross_season_transfer() -> dict:
    source = INPUT_DIR / "cross_season_transfer_template.csv"
    frame = pd.read_csv(source)
    rows = ["Summer only", "Winter only", "Autumn only", "All seasons"]
    columns = ["Summer", "Winter", "Autumn"]
    matrix = frame.pivot(index="training_regime", columns="test_season", values="map50_95")
    matrix = matrix.reindex(index=rows, columns=columns)

    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    image = ax.imshow(matrix.values, cmap="YlGnBu", vmin=0.40, vmax=0.75, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(columns)), labels=columns)
    ax.set_yticks(range(len(rows)), labels=rows)
    ax.set_xlabel("Test season")
    ax.set_ylabel("Training regime")
    ax.set_title("Candidate A — cross-season transfer")
    for row_index, regime in enumerate(rows):
        for column_index, season in enumerate(columns):
            record = frame[(frame.training_regime == regime) & (frame.test_season == season)].iloc[0]
            value = float(record.map50_95)
            color = "white" if value >= 0.625 else "#1e1e1e"
            ax.text(
                column_index,
                row_index,
                f"{value:.3f}\n[{record.ci_low:.3f}, {record.ci_high:.3f}]",
                ha="center",
                va="center",
                color=color,
                fontsize=9,
            )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.03)
    colorbar.set_label(r"mAP$_{50:95}$")
    add_status_banner(fig, is_measured(frame))
    fig.subplots_adjust(bottom=0.19, left=0.24, right=0.90, top=0.86)
    outputs = save(fig, "candidate_cross_season_transfer")
    plt.close(fig)
    return {
        "id": "A",
        "title": "Cross-season transfer heatmap",
        "status": "measured" if is_measured(frame) else "illustrative",
        "source": str(source.relative_to(PAPER_DIR)),
        "outputs": outputs,
        "required_replacement": "Three single-season training runs plus one all-season run, evaluated on location-disjoint seasonal test subsets.",
    }


def pareto_front(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = frame.sort_values(["latency_ms", "map50_95"], ascending=[True, False])
    best_accuracy = -np.inf
    keep = []
    for index, record in ordered.iterrows():
        accuracy = float(record.map50_95)
        if accuracy > best_accuracy:
            keep.append(index)
            best_accuracy = accuracy
    return ordered.loc[keep]


def deployment_pareto() -> dict:
    source = INPUT_DIR / "deployment_pareto_template.csv"
    frame = pd.read_csv(source)
    devices = ["Orin Nano", "Orin NX", "Raspberry Pi 5"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.45), sharey=True)
    energy_min = float(frame.energy_mj.min())
    energy_max = float(frame.energy_mj.max())

    def bubble_size(value: float) -> float:
        if energy_max == energy_min:
            return 90.0
        return 55.0 + 170.0 * (value - energy_min) / (energy_max - energy_min)

    for ax, device in zip(axes, devices):
        subset = frame[frame.device == device].copy()
        front = pareto_front(subset)
        dominated = subset.drop(index=front.index)
        if not dominated.empty:
            ax.scatter(
                dominated.latency_ms,
                dominated.map50_95,
                s=[bubble_size(value) for value in dominated.energy_mj],
                c="#c8c8c8",
                edgecolors="white",
                linewidths=0.6,
                alpha=0.78,
                zorder=1,
            )
        for _, record in front.iterrows():
            ax.scatter(
                record.latency_ms,
                record.map50_95,
                s=bubble_size(float(record.energy_mj)),
                marker=PRECISION_MARKERS[str(record.precision)],
                color=BACKEND_COLORS.get(str(record.backend), "#555555"),
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
            short_label = str(record.configuration).replace("TensorRT ", "TRT ")
            ax.annotate(
                short_label,
                (record.latency_ms, record.map50_95),
                xytext=(3, 4),
                textcoords="offset points",
                fontsize=7,
                color="#333333",
            )
        front_line = front.sort_values("latency_ms")
        ax.plot(
            front_line.latency_ms,
            front_line.map50_95,
            color="#343434",
            linewidth=1.2,
            linestyle="-",
            zorder=2,
        )
        ax.axvline(33.3, color="#b84a3c", linewidth=1.0, linestyle="-")
        ax.set_xscale("log")
        ax.set_title(device)
        ax.set_xlabel("Latency (ms/image, log scale)")
        ax.set_ylim(0.665, 0.712)
        ax.text(
            33.3,
            0.666,
            "30 FPS budget",
            rotation=90,
            va="bottom",
            ha="right",
            color="#973e33",
            fontsize=7,
        )
    axes[0].set_ylabel(r"Revalidated mAP$_{50:95}$")
    handles = [
        Line2D([0], [0], marker=marker, color="none", markerfacecolor="#666666", markeredgecolor="white", markersize=7, label=precision)
        for precision, marker in PRECISION_MARKERS.items()
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("Candidate B — device-specific deployment Pareto frontiers", y=1.04, fontsize=12, fontweight="bold")
    add_status_banner(fig, is_measured(frame))
    fig.subplots_adjust(bottom=0.22, left=0.07, right=0.99, top=0.84, wspace=0.12)
    outputs = save(fig, "candidate_deployment_pareto")
    plt.close(fig)
    return {
        "id": "B",
        "title": "Device-faceted accuracy–latency–energy Pareto plot",
        "status": "measured" if is_measured(frame) else "illustrative",
        "source": str(source.relative_to(PAPER_DIR)),
        "outputs": outputs,
        "required_replacement": "Per-export device measurements: revalidated mAP50:95, mean latency, and aligned energy per image.",
    }


def load_altitude_boxes() -> tuple[pd.DataFrame, dict]:
    payload = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    metadata = payload.get("metadata", {})
    classes = load_classes()
    rows = []
    images_with_altitude = set()
    for stem, record in metadata.items():
        altitude = record.get("rel_alt_m")
        if altitude is None:
            continue
        split = record.get("split")
        label_path = DATA_DIR / str(split) / "labels" / f"{stem}.txt"
        if not label_path.exists():
            continue
        images_with_altitude.add(stem)
        for raw_line in label_path.read_text(encoding="utf-8").splitlines():
            parts = raw_line.split()
            if len(parts) < 5:
                continue
            class_id = int(float(parts[0]))
            width = float(parts[3]) * 960.0
            height = float(parts[4]) * 640.0
            if not (0 <= class_id < len(classes)) or width <= 0 or height <= 0:
                continue
            rows.append(
                {
                    "stem": stem,
                    "class": classes[class_id],
                    "altitude_m": float(altitude),
                    "linear_footprint_px": float(np.sqrt(width * height)),
                }
            )
    summary = {
        "dataset_images": int(payload.get("images", len(metadata))),
        "images_with_altitude_and_labels": len(images_with_altitude),
        "boxes_with_altitude": len(rows),
        "native_resolution": [960, 640],
    }
    return pd.DataFrame(rows), summary


def clustered_median_interval(group: pd.DataFrame, rng: np.random.Generator, repetitions: int = 400) -> tuple[float, float, float]:
    stems = group.stem.unique()
    median = float(group.linear_footprint_px.median())
    if len(stems) < 2:
        return median, median, median
    samples = []
    indexed = {stem: group[group.stem == stem].linear_footprint_px.to_numpy() for stem in stems}
    for _ in range(repetitions):
        selected = rng.choice(stems, size=len(stems), replace=True)
        values = np.concatenate([indexed[stem] for stem in selected])
        samples.append(float(np.median(values)))
    low, high = np.quantile(samples, [0.025, 0.975])
    return median, float(low), float(high)


def altitude_scale() -> dict:
    frame, summary = load_altitude_boxes()
    classes = load_classes()
    rng = np.random.default_rng(20260812)
    fig, axes = plt.subplots(1, len(classes), figsize=(10.6, 3.45), sharex=True, sharey=True)
    for ax, class_name in zip(axes, classes):
        subset = frame[frame["class"] == class_name].copy()
        color = CLASS_COLORS[class_name]
        ax.scatter(
            subset.altitude_m,
            subset.linear_footprint_px,
            s=9,
            color=color,
            alpha=0.15,
            edgecolors="none",
            rasterized=True,
        )
        unique_altitudes = subset.altitude_m.nunique()
        bins = min(6, max(2, unique_altitudes))
        subset["altitude_bin"] = pd.qcut(subset.altitude_m, q=bins, duplicates="drop")
        trend = []
        for _, group in subset.groupby("altitude_bin", observed=True):
            median, low, high = clustered_median_interval(group, rng)
            trend.append(
                {
                    "altitude": float(group.altitude_m.median()),
                    "median": median,
                    "low": low,
                    "high": high,
                }
            )
        trend_frame = pd.DataFrame(trend).sort_values("altitude")
        ax.fill_between(
            trend_frame.altitude,
            trend_frame.low,
            trend_frame.high,
            color=color,
            alpha=0.18,
            linewidth=0,
        )
        ax.plot(
            trend_frame.altitude,
            trend_frame["median"],
            color=color,
            linewidth=2.0,
            linestyle="-",
        )
        title = class_name.replace("_", " ")
        ax.set_title(title)
        ax.set_xlabel("Relative flight altitude (m)")
        ax.set_yscale("log")
        ax.text(
            0.04,
            0.05,
            f"{len(subset):,} boxes\n{subset.stem.nunique():,} images",
            transform=ax.transAxes,
            fontsize=8,
            color="#444444",
            bbox={"facecolor": "white", "edgecolor": "#dddddd", "alpha": 0.88, "pad": 3},
        )
    axes[0].set_ylabel(r"Apparent scale $\sqrt{wh}$ (native pixels, log scale)")
    fig.suptitle("Candidate C — flight altitude versus apparent object scale", y=0.99, fontsize=12, fontweight="bold")
    fig.text(
        0.5,
        0.018,
        f"REAL DATA — {summary['images_with_altitude_and_labels']:,}/{summary['dataset_images']:,} images with altitude metadata; image-cluster bootstrap intervals",
        ha="center",
        va="bottom",
        color="#25734a",
        fontsize=8,
        fontweight="bold",
    )
    fig.subplots_adjust(bottom=0.21, left=0.075, right=0.99, top=0.84, wspace=0.10)
    outputs = save(fig, "candidate_altitude_vs_scale")
    plt.close(fig)
    return {
        "id": "C",
        "title": "Flight altitude versus apparent object scale",
        "status": "measured",
        "source": str(METADATA_PATH.relative_to(ROOT)) + " + YOLO labels",
        "outputs": outputs,
        "summary": summary,
        "required_replacement": None,
    }


def tide_decomposition() -> dict:
    source = INPUT_DIR / "tide_by_season_template.csv"
    frame = pd.read_csv(source)
    errors = ["Classification", "Localization", "Both", "Duplicate", "Background", "Missed GT"]
    seasons = ["Summer", "Winter", "Autumn"]
    positions = np.arange(len(errors))
    width = 0.24
    fig, ax = plt.subplots(figsize=(7.8, 3.75))
    for offset, season in zip((-width, 0, width), seasons):
        subset = frame[frame.season == season].set_index("error_type").reindex(errors)
        ax.bar(
            positions + offset,
            subset.delta_ap,
            width,
            label=season,
            color=SEASON_COLORS[season],
            edgecolor="white",
            linewidth=0.5,
        )
    ax.set_xticks(positions, labels=errors, rotation=18, ha="right")
    ax.set_ylabel(r"Isolated $\Delta$AP if error is removed")
    ax.set_title("Candidate D — season-stratified TIDE error decomposition")
    ax.legend(loc="upper left", ncol=3)
    ax.set_axisbelow(True)
    add_status_banner(fig, is_measured(frame))
    fig.subplots_adjust(bottom=0.29, left=0.11, right=0.98, top=0.87)
    outputs = save(fig, "candidate_tide_by_season")
    plt.close(fig)
    return {
        "id": "D",
        "title": "Season-stratified TIDE error decomposition",
        "status": "measured" if is_measured(frame) else "illustrative",
        "source": str(source.relative_to(PAPER_DIR)),
        "outputs": outputs,
        "required_replacement": "TIDE output from COCO-format out-of-fold predictions, bucketed by season.",
    }


def load_season_split_class() -> tuple[pd.DataFrame, dict]:
    """Read the season x split x class instance cube from the dataset analysis.

    The numbers are not recomputed here. ``dataset_analysis.py`` already walks
    every label once and writes this cube into ``table_capture_season.json``;
    counting the same boxes a second time in a second file is how two statements
    of one number drift apart.
    """
    if not SEASON_TABLE_PATH.exists():
        raise SystemExit(
            f"missing {SEASON_TABLE_PATH.relative_to(PAPER_DIR)} — "
            "run `python codebase/dataset_analysis.py` first"
        )
    payload = json.loads(SEASON_TABLE_PATH.read_text(encoding="utf-8"))
    per_season = payload.get("per_season", {})
    classes = load_classes()

    rows = []
    for season in SEASON_ORDER:
        record = per_season.get(season)
        if not record or not record.get("total_instances"):
            continue
        cube = record.get("instances_by_split_class")
        if cube is None:
            raise SystemExit(
                "table_capture_season.json predates the season x split x class "
                "cube — re-run `python codebase/dataset_analysis.py` first"
            )
        for split in SPLIT_ORDER:
            for class_name in classes:
                rows.append(
                    {
                        "season": season,
                        "split": split,
                        "class": class_name,
                        "count": int(cube.get(split, {}).get(class_name, 0)),
                    }
                )

    frame = pd.DataFrame(rows)
    summary = {
        "total_instances": int(frame["count"].sum()) if len(frame) else 0,
        "total_images": int(sum(r.get("images", 0) for r in per_season.values())),
        "seasons": [s for s in SEASON_ORDER if s in set(frame.season)] if len(frame) else [],
        "source": str(SEASON_TABLE_PATH.relative_to(PAPER_DIR)),
        "season_source": payload.get("source"),
    }
    return frame, summary


def season_split_composition() -> dict:
    """100%-stacked class composition, one bar per (season, split) cell.

    Normalising every bar to 100% is what makes the nine cells comparable at a
    glance -- train is five times the size of test, so on absolute counts the
    evaluation bars are too short to read a composition off. The absolute n is
    printed above each bar so the normalisation cannot hide how thin those
    evaluation subsets are, which is the one thing a percentage axis loses.
    """
    frame, summary = load_season_split_class()
    classes = load_classes()
    seasons = summary["seasons"]
    positions = np.arange(len(seasons), dtype=float)
    offsets = (-0.27, 0.0, 0.27)
    width = 0.25

    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    totals = {}
    for offset, split in zip(offsets, SPLIT_ORDER):
        subset = frame[frame.split == split]
        counts = {
            class_name: subset[subset["class"] == class_name]
            .set_index("season")["count"]
            .reindex(seasons)
            .fillna(0)
            .to_numpy()
            for class_name in classes
        }
        column_totals = np.sum(list(counts.values()), axis=0)
        totals[split] = column_totals
        bottom = np.zeros(len(seasons))
        for class_name in classes:
            share = np.divide(
                counts[class_name] * 100.0,
                column_totals,
                out=np.zeros(len(seasons)),
                where=column_totals > 0,
            )
            ax.bar(
                positions + offset,
                share,
                width,
                bottom=bottom,
                label=class_name.replace("_", " ") if split == "train" else None,
                color=CLASS_COLORS[class_name],
                edgecolor="white",
                linewidth=0.5,
            )
            # A segment under ~8% of the bar cannot hold 9pt type without the
            # label crossing its own edges, so those read off the axis instead.
            for index, value in enumerate(share):
                if value < 8.0:
                    continue
                ax.text(
                    positions[index] + offset,
                    bottom[index] + value / 2.0,
                    f"{value:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color="white",
                )
            bottom = bottom + share
        for index, total in enumerate(column_totals):
            ax.text(
                positions[index] + offset,
                101.5,
                f"n={int(total):,}",
                ha="center",
                va="bottom",
                fontsize=7,
                color="#444444",
            )

    tick_positions = [p + o for p in positions for o in offsets]
    tick_labels = [split for _ in positions for split in SPLIT_ORDER]
    ax.set_xticks(tick_positions, labels=tick_labels, fontsize=8)
    ax.tick_params(axis="x", length=0)
    for index, season in enumerate(seasons):
        ax.text(
            positions[index],
            -0.13,
            season.capitalize(),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=10,
        )
    for boundary in positions[:-1] + 0.5:
        ax.plot(
            [boundary, boundary],
            [-0.20, -0.015],
            transform=ax.get_xaxis_transform(),
            color="#cccccc",
            linewidth=0.6,
            clip_on=False,
        )

    ax.set_ylabel("Share of instances (%)")
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlim(-0.5, len(seasons) - 0.5)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.set_title(
        "Candidate E — class composition by capture season and split",
        fontsize=12,
        fontweight="bold",
        pad=24,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=len(classes))
    fig.text(
        0.5,
        0.018,
        f"REAL DATA — {summary['total_instances']:,} instances from "
        f"{summary['total_images']:,} images; season from "
        f"{summary['season_source'] or 'dataset tags'}",
        ha="center",
        va="bottom",
        color="#25734a",
        fontsize=8,
        fontweight="bold",
    )
    fig.subplots_adjust(bottom=0.24, left=0.085, right=0.985, top=0.84)
    outputs = save(fig, "candidate_season_split_composition")
    plt.close(fig)
    summary["instances_per_split"] = {
        split: int(np.sum(values)) for split, values in totals.items()
    }
    return {
        "id": "E",
        "title": "Class composition by capture season and split",
        "status": "measured",
        "source": summary["source"],
        "outputs": outputs,
        "summary": summary,
        "required_replacement": None,
    }


def main() -> None:
    apply_style()
    candidates = [
        cross_season_transfer(),
        deployment_pareto(),
        altitude_scale(),
        tide_decomposition(),
        season_split_composition(),
    ]
    manifest = {
        "generated_by": str(Path(__file__).relative_to(ROOT)),
        "policy": "Illustrative charts remain watermarked until every CSV row has data_status=measured.",
        "candidates": candidates,
    }
    manifest_path = OUT_DIR / "candidate_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for candidate in candidates:
        print(f"{candidate['id']}: {candidate['status']}: {candidate['outputs'][0]}")
    print(f"manifest: {manifest_path.relative_to(PAPER_DIR)}")


if __name__ == "__main__":
    main()
