#!/usr/bin/env python3
"""
Training-run ledger and the paper's baseline results table.

Every Ultralytics run leaves a `results.csv` and an `args.yaml` behind and then
the directory is never read again -- the numbers that end up in a paper get
re-keyed by hand off a terminal scrollback. This script turns that scatter into
one accumulating JSON record (`results_summary.json`) and renders the baseline
comparison table from it, in the same three artefacts the dataset tables use:

  * ``table_baseline_results.json`` -- source of record
  * ``table_baseline_results.tex``  -- booktabs tabular, what the paper \\inputs
  * ``table_baseline_results.png``  -- preview only, never for print

The summary is **appended to, not rebuilt**. Runs are upserted by run id, and a
record whose directory has since been deleted is kept and marked `present:
false` rather than dropped -- a run's weights and curves get cleared out long
before the paper is finished, and losing its metrics with them is how a results
table becomes unreproducible. `--prune` is the explicit opt-out.

    python results_summary.py                 # scan run/, upsert, render table
    python results_summary.py --no-table      # ledger only, no matplotlib
    python results_summary.py --runs run/baseline/yolo11s

WHAT THE METRICS ACTUALLY ARE. `results.csv` holds the per-epoch metrics
Ultralytics computes on the **val** split during training, not a held-out test
evaluation, and it has no per-class breakdown. Both of those need `model.val()`
against saved weights; neither can be recovered from a finished run directory.
The records say so in `metrics_source`, and anything derived from them inherits
it. Two rows are kept per run: the best epoch by Ultralytics' own fitness
(mAP50-95 alone -- `Metric.fitness()` weights [P, R, mAP50, mAP50-95] as
[0, 0, 0, 1], so mAP50 contributes nothing; this is the quantity `best.pt` is
selected on, so it is the row that describes the checkpoint) and the final epoch.

PROVENANCE, AND WHY IT IS CHECKED. Each record compares the `data:` path baked
into `args.yaml` against the current `data/data.yaml`. As of 2026-08-04 every
archived run points at a retired 2-class dataset (roundabout / intersection),
while the dataset now has three classes -- so none of those numbers describe the
dataset this paper documents, and a table built from them would report 2-class
results under 3-class names. Records carry `dataset_match: false` and a null
`classes` when that check fails, the table refuses to attach class names it
cannot vouch for, and the rendered note says which runs are stale. Retrain and
re-run this and the flags clear themselves.

Parameter counts and GFLOPs are not in a run directory either, so they are built
from the architecture YAML at the dataset's class count and cached in the
summary under `model_complexity`.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import io
import json
from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parent
RUN_DIR = ROOT_DIR / "run"
DATA_YAML = ROOT_DIR / "data" / "data.yaml"
# Beside the dataset tables, in the paper repo: the ledger is the source of
# record for a published table, so it belongs where the paper is versioned, not
# in the gitignored run/ tree it summarises.
OUTPUT_DIR = ROOT_DIR.parent / "paper" / "fig" / "results"
SUMMARY_PATH = OUTPUT_DIR / "results_summary.json"

# Bumped when a field changes meaning, so an old summary is not silently merged
# with new records that mean something different.
SCHEMA_VERSION = 1

# Ultralytics' DetMetrics.fitness. `best.pt` is the epoch that maximises it, so
# it is also how a run's best epoch is identified here.
FITNESS_WEIGHTS = {"map50": 0.1, "map50_95": 0.9}

SCALE_ORDER = {"n": 0, "s": 1, "m": 2, "l": 3, "x": 4}
SCALE_LABEL = {"n": "nano", "s": "small", "m": "medium", "l": "large", "x": "xlarge"}
FAMILY_ORDER = {"yolov8": 0, "yolo11": 1, "yolo12": 2}

METRIC_COLUMNS = {
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "map50": "metrics/mAP50(B)",
    "map50_95": "metrics/mAP50-95(B)",
}
LOSS_COLUMNS = {
    "val_box_loss": "val/box_loss",
    "val_cls_loss": "val/cls_loss",
    "val_dfl_loss": "val/dfl_loss",
    "train_box_loss": "train/box_loss",
    "train_cls_loss": "train/cls_loss",
    "train_dfl_loss": "train/dfl_loss",
}


# --------------------------------------------------------------------------- #
# run parsing
# --------------------------------------------------------------------------- #
def _read_results_csv(path):
    """Read a `results.csv` into dicts, tolerating the padded header.

    Older Ultralytics wrote column names padded to a fixed width
    (``"   metrics/mAP50(B)"``), so keys are stripped rather than matched
    literally -- otherwise a run trained on an older release parses to all-None
    metrics with no error raised anywhere.
    """
    with open(path, newline="") as handle:
        rows = []
        for row in csv.DictReader(handle):
            rows.append({(k or "").strip(): (v.strip() if isinstance(v, str) else v)
                         for k, v in row.items()})
    return rows


def _num(row, key):
    try:
        value = float(row.get(key, ""))
    except (TypeError, ValueError):
        return None
    # NaN survives float() and then poisons every comparison it touches.
    return None if value != value else value


def _fitness(row):
    parts = [(_num(row, METRIC_COLUMNS[name]), weight)
             for name, weight in FITNESS_WEIGHTS.items()]
    if any(value is None for value, _ in parts):
        return None
    return sum(value * weight for value, weight in parts)


def _epoch_record(row, index):
    """One epoch's metrics, rounded to more digits than any table will show."""
    record = {
        # `epoch` is 1-based in results.csv; index is the row, which is what to
        # trust if a resumed run restarts its epoch counter.
        "epoch": int(float(row["epoch"])) if row.get("epoch") else index + 1,
        "row_index": index,
        "elapsed_s": _num(row, "time"),
        "fitness": _fitness(row),
    }
    for name, column in METRIC_COLUMNS.items():
        record[name] = _num(row, column)
    record["losses"] = {name: _num(row, column) for name, column in LOSS_COLUMNS.items()}
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in record.items()}


def parse_model_name(raw):
    """`yolo11s.pt` -> (`yolo11s`, `yolo11`, `s`).

    The scale is the trailing character of the stem, which holds for every
    ultralytics detector name in use here (yolov8/11/12 x n/s/m/l/x). Anything
    that does not fit is returned with a null family and scale instead of being
    forced into the pattern -- an rtdetr run should sort oddly, not silently
    report itself as scale "l".
    """
    stem = Path(str(raw or "")).stem
    for family in FAMILY_ORDER:
        if stem.startswith(family) and stem[len(family):] in SCALE_ORDER:
            return stem, family, stem[len(family):]
    return stem or None, None, None


def _current_classes():
    if not DATA_YAML.exists():
        return None, None
    data = yaml.safe_load(DATA_YAML.read_text()) or {}
    names = data.get("names")
    if isinstance(names, dict):  # ultralytics also accepts {0: name, ...}
        names = [names[k] for k in sorted(names)]
    return names, data.get("nc", len(names) if names else None)


def parse_run(run_dir, runs_root, classes, nc):
    """Summarise one Ultralytics run directory, or None if it is not one."""
    run_dir = Path(run_dir)
    results_csv = run_dir / "results.csv"
    args_yaml = run_dir / "args.yaml"
    if not results_csv.exists():
        return None

    rows = _read_results_csv(results_csv)
    if not rows:
        return None
    args = yaml.safe_load(args_yaml.read_text()) if args_yaml.exists() else {}
    args = args or {}

    scored = [(_fitness(row), i, row) for i, row in enumerate(rows)]
    ranked = [s for s in scored if s[0] is not None]
    best_index = max(ranked)[1] if ranked else len(rows) - 1

    model, family, scale = parse_model_name(args.get("model"))
    epochs_requested = args.get("epochs")
    epochs_run = len(rows)

    # The run's own data.yaml path, resolved against the current one. A run
    # trained on a different dataset is the single failure this ledger exists to
    # make loud -- its metrics are not comparable with anything else in here.
    run_data = args.get("data")
    dataset_match = bool(run_data) and Path(str(run_data)).resolve() == DATA_YAML.resolve()

    return {
        "run_id": str(run_dir.relative_to(runs_root)).replace("\\", "/"),
        "group": run_dir.relative_to(runs_root).parts[0],
        "run_dir": str(run_dir),
        "present": True,
        "model": model,
        "family": family,
        "scale": scale,
        "batch": args.get("batch"),
        "imgsz": args.get("imgsz"),
        "epochs_requested": epochs_requested,
        "epochs_run": epochs_run,
        "early_stopped": bool(epochs_requested and epochs_run < epochs_requested),
        "patience": args.get("patience"),
        "optimizer": args.get("optimizer"),
        "lr0": args.get("lr0"),
        "lrf": args.get("lrf"),
        "seed": args.get("seed"),
        "train_time_s": _num(rows[-1], "time"),
        # What these numbers are, carried with them so nothing downstream has to
        # remember. See the module docstring.
        "metrics_source": "results.csv (per-epoch val split during training)",
        "metrics_best": _epoch_record(rows[best_index], best_index),
        "metrics_final": _epoch_record(rows[-1], len(rows) - 1),
        "provenance": {
            "data_yaml_in_run": run_data,
            "data_yaml_current": str(DATA_YAML),
            "dataset_match": dataset_match,
            # Class names are only attached when the run demonstrably used the
            # current dataset; otherwise the count is unknowable from a finished
            # run directory and guessing it is how a 2-class result gets
            # published under 3-class names.
            "classes": list(classes) if (dataset_match and classes) else None,
            "nc": nc if dataset_match else None,
            "results_csv_mtime": dt.datetime.fromtimestamp(
                results_csv.stat().st_mtime).isoformat(timespec="seconds"),
        },
    }


def collect_runs(runs_root, scan_root=None):
    """Every run directory under `scan_root` that has a `results.csv`."""
    runs_root = Path(runs_root)
    scan_root = Path(scan_root or runs_root)
    classes, nc = _current_classes()
    records = []
    for results_csv in sorted(scan_root.rglob("results.csv")):
        record = parse_run(results_csv.parent, runs_root, classes, nc)
        if record:
            records.append(record)
    return records


# --------------------------------------------------------------------------- #
# model complexity
# --------------------------------------------------------------------------- #
def model_complexity(model, nc, cache):
    """Params and GFLOPs for an architecture, built from its YAML and cached.

    Built at `nc` rather than read off a checkpoint because there are no
    checkpoints -- weights are gitignored and cleared. The head is the only part
    that depends on the class count, so this is exact for the architecture, not
    an approximation, provided `nc` matches what was trained.
    """
    key = f"{model}@nc{nc}"
    if key in cache:
        return cache[key]
    try:
        import logging

        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.utils import LOGGER
        from ultralytics.utils.torch_utils import get_flops, get_num_params
        # `verbose=False` does not cover the "Overriding model.yaml nc=80 with
        # nc=3" line -- that goes through LOGGER, not the model's own printing --
        # and this runs once per architecture in the middle of a progress
        # listing. Both channels are muted for the build.
        level = LOGGER.level
        LOGGER.setLevel(logging.WARNING)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                net = DetectionModel(cfg=f"{model}.yaml", nc=nc, verbose=False)
        finally:
            LOGGER.setLevel(level)
        cache[key] = {"params": int(get_num_params(net)),
                      "gflops": round(float(get_flops(net, 640)), 2),
                      "nc": nc, "imgsz": 640}
    except Exception as exc:  # ultralytics missing, or an unknown architecture
        cache[key] = {"params": None, "gflops": None, "nc": nc, "imgsz": 640,
                      "error": f"{type(exc).__name__}: {exc}"}
    return cache[key]


# --------------------------------------------------------------------------- #
# the accumulating summary
# --------------------------------------------------------------------------- #
def load_summary(path):
    path = Path(path)
    if not path.exists():
        return {"schema_version": SCHEMA_VERSION, "runs": {}, "model_complexity": {}}
    summary = json.loads(path.read_text())
    if summary.get("schema_version") != SCHEMA_VERSION:
        raise SystemExit(
            f"{path} is schema v{summary.get('schema_version')}, this script writes "
            f"v{SCHEMA_VERSION}. Move it aside and let it rebuild, or migrate it by hand.")
    summary.setdefault("runs", {})
    summary.setdefault("model_complexity", {})
    return summary


def update_summary(summary, records, prune=False):
    """Upsert records into the summary. Returns (added, updated, missing).

    Records already in the summary whose directory is gone are marked
    `present: false` and kept, so a table stays reproducible after the run tree
    is cleaned out. `prune` drops them instead.
    """
    runs = summary["runs"]
    seen = {r["run_id"] for r in records}
    added, updated = [], []
    for record in records:
        if record["run_id"] in runs:
            if runs[record["run_id"]] != record:
                updated.append(record["run_id"])
        else:
            added.append(record["run_id"])
        runs[record["run_id"]] = record

    missing = [rid for rid in runs if rid not in seen]
    for rid in missing:
        if prune:
            del runs[rid]
        else:
            runs[rid]["present"] = False

    summary["generated_at"] = dt.datetime.now().isoformat(timespec="seconds")
    summary["schema_version"] = SCHEMA_VERSION
    summary["run_count"] = len(runs)
    return added, updated, missing


def _sort_key(record):
    return (FAMILY_ORDER.get(record.get("family"), 99),
            SCALE_ORDER.get(record.get("scale"), 99),
            record.get("batch") or 0,
            record["run_id"])


def best_run_per_model(records):
    """One run per model: the highest-fitness variant, batch size and all.

    A model that was trained at two batch sizes appears twice in the ledger but
    once in a comparison table, and picking the better of the two is the same
    selection `best.pt` already makes within a run.
    """
    best = {}
    for record in records:
        key = record.get("model") or record["run_id"]
        fitness = (record["metrics_best"].get("fitness") or -1.0)
        if key not in best or fitness > (best[key]["metrics_best"].get("fitness") or -1.0):
            best[key] = record
    return sorted(best.values(), key=_sort_key)


# --------------------------------------------------------------------------- #
# table
# --------------------------------------------------------------------------- #
def _pct(value):
    return "-" if value is None else f"{value * 100:.1f}"


def baseline_table(summary, group="baseline"):
    """Columns, rows and the JSON payload for the baseline comparison table."""
    records = [r for r in summary["runs"].values() if r.get("group") == group]
    if not records:
        return None
    chosen = best_run_per_model(records)
    _, nc = _current_classes()
    cache = summary["model_complexity"]

    columns = ["Model", "Batch", "Epochs", "P", "R", "mAP@50", "mAP@50-95",
               "Params (M)", "GFLOPs"]
    rows, payload = [], []
    for record in chosen:
        metrics = record["metrics_best"]
        complexity = (model_complexity(record["model"], nc, cache)
                      if record.get("model") else {"params": None, "gflops": None})
        params_m = (complexity["params"] / 1e6) if complexity.get("params") else None
        rows.append([
            record["model"] or record["run_id"],
            str(record.get("batch") or "-"),
            f"{record['epochs_run']}" + ("*" if record["early_stopped"] else ""),
            _pct(metrics.get("precision")), _pct(metrics.get("recall")),
            _pct(metrics.get("map50")), _pct(metrics.get("map50_95")),
            "-" if params_m is None else f"{params_m:.1f}",
            "-" if complexity.get("gflops") is None else f"{complexity['gflops']:.1f}",
        ])
        payload.append({
            "run_id": record["run_id"], "model": record["model"],
            "family": record["family"], "scale": record["scale"],
            "scale_label": SCALE_LABEL.get(record["scale"]),
            "batch": record.get("batch"), "imgsz": record.get("imgsz"),
            "epochs_run": record["epochs_run"],
            "epochs_requested": record.get("epochs_requested"),
            "early_stopped": record["early_stopped"],
            "best_epoch": metrics.get("epoch"),
            "precision": metrics.get("precision"), "recall": metrics.get("recall"),
            "map50": metrics.get("map50"), "map50_95": metrics.get("map50_95"),
            "fitness": metrics.get("fitness"),
            "params": complexity.get("params"), "gflops": complexity.get("gflops"),
            "train_time_s": record.get("train_time_s"),
            "dataset_match": record["provenance"]["dataset_match"],
        })

    stale = [p["run_id"] for p in payload if not p["dataset_match"]]
    data = {
        "table": "baseline_results",
        "group": group,
        "metric_units": "fraction of 1; multiply by 100 for the percentages a "
                        "detection table conventionally prints",
        "metrics_source": "results.csv (val split during training), best epoch by "
                          "fitness = mAP50-95 (Ultralytics weights [0,0,0,1] "
                          "over P/R/mAP50/mAP50-95)",
        "selection": "highest-fitness run per model across batch sizes",
        "complexity_source": f"architecture YAML built at nc={nc}, imgsz=640",
        "runs_considered": len(records),
        "models": len(payload),
        "stale_dataset_runs": stale,
        "classes": _current_classes()[0],
        "rows": payload,
    }
    note = ("Metrics are the val split during training (best epoch by fitness), not a "
            "held-out test evaluation; * marks a run stopped early by patience. "
            "Params/GFLOPs are computed from the architecture at imgsz 640.")
    if stale:
        note += (f" {len(stale)} of {len(payload)} runs were trained against a different "
                 "data.yaml than the current one and do not describe this dataset.")
    return columns, rows, data, note


@contextlib.contextmanager
def _writing_to(output_dir):
    """Point dataset_analysis's renderer at our output directory.

    `_render_table`/`_latex_table`/`_save` all resolve FIGURE_DIR (and the .tex
    header's GENERATOR) as module globals. Rebinding them here reuses the exact
    table styling the dataset tables ship with, instead of a second renderer
    that would drift from it.
    """
    import dataset_analysis as da

    previous = (da.FIGURE_DIR, da.GENERATOR)
    da.FIGURE_DIR = Path(output_dir)
    da.GENERATOR = Path(__file__).name
    da.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        yield da
    finally:
        da.FIGURE_DIR, da.GENERATOR = previous


def render_tables(summary, output_dir=OUTPUT_DIR):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    built = baseline_table(summary)
    if not built:
        print("  no baseline runs in the summary; nothing to render")
        return []
    columns, rows, data, note = built
    with _writing_to(output_dir) as da:
        da._apply_style()
        figures = []
        da._render_table(figures, plt, "table_baseline_results",
                         "Baseline detector comparison", columns, rows, data, note=note)
    return [str(p) for p in figures]


# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", default=None,
                        help="subtree to scan for run directories (default: run/)")
    parser.add_argument("--runs-root", default=str(RUN_DIR),
                        help="root the run ids are relative to (default: run/)")
    parser.add_argument("--summary", default=str(SUMMARY_PATH))
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--no-table", action="store_true",
                        help="update the summary only; skips matplotlib entirely")
    parser.add_argument("--prune", action="store_true",
                        help="drop records whose run directory no longer exists "
                             "(default: keep them, marked present: false)")
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    scan_root = Path(args.runs or runs_root)
    if not scan_root.exists():
        raise SystemExit(f"no such directory: {scan_root}")

    print(f"scanning {scan_root} ...")
    records = collect_runs(runs_root, scan_root)
    print(f"  {len(records)} run(s) with results.csv")

    summary_path = Path(args.summary)
    summary = load_summary(summary_path)
    added, updated, missing = update_summary(summary, records, prune=args.prune)
    print(f"  {len(added)} added, {len(updated)} updated, "
          f"{len(missing)} not on disk ({'pruned' if args.prune else 'kept'})")

    stale = [r for r in summary["runs"].values()
             if not r["provenance"]["dataset_match"]]
    if stale:
        print(f"  warning: {len(stale)} of {len(summary['runs'])} runs were trained "
              f"against a different data.yaml than {DATA_YAML}; their metrics do not "
              "describe the current dataset")

    if not args.no_table:
        print(f"\ntables -> {args.output_dir}")
        for path in render_tables(summary, args.output_dir):
            print(f"  {Path(path).stem}.png + .json + .tex")

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    # Written last so a crash in rendering cannot leave the ledger claiming a
    # table that was never produced.
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nsummary -> {summary_path} ({summary['run_count']} runs)")


if __name__ == "__main__":
    main()
