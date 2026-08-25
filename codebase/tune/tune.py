"""RoadSight hyperparameter search. Config lives in tune.yaml.

    cd codebase && python tune/tune.py

Stock Ultralytics tuning: `Tuner` with a custom search space, run exactly as the
hyperparameter-tuning guide describes. Everything the search produces is written
to disk by Ultralytics itself --

    tune_results.ndjson        one JSON record per trial (iteration, fitness, hyp)
    best_hyperparameters.yaml  the winning configuration
    tune_fitness.png           fitness vs trial, the figure the paper uses
    tune_scatter_plots.png     per-parameter fitness scatter
    weights/best.pt            the tuned checkpoint

-- so there is no experiment-tracker integration here. Ultralytics' own W&B
callbacks are training-level (`Tuner` registers none, and each trial runs in its
own subprocess), so enabling them during a search yields one run per trial and no
sweep-level view. The files above are the record.

WHAT THIS ADDS OVER `model.tune(...)`
-------------------------------------
Two things, both small:

  1. The configuration lives in tune.yaml rather than in a call signature, so the
     reasoning behind each value sits next to it and kfold.yaml can cite the file
     as provenance for the recipe it inherits.
  2. After the search, the winning checkpoint is re-scored on val AND test and
     compared against the same model's untuned model-zoo entry. The tuner's own
     fitness is a maximum over ~100 noisy epochs; it is not the number to report.

TWO SETTINGS THE TUNER REQUIRES
-------------------------------
`save` and `val` must both stay true. Tuner reads each trial's fitness back out
of the saved checkpoint -- `torch_load(ckpt_file)["train_metrics"]` on best.pt or
last.pt -- so with save=false there is no checkpoint to read, and with val=false
there are no validation metrics in it. The minimal example in the tuning guide
passes save=False, val=False; that works for a smoke test on coco8 and would
quietly degrade a real search.
"""

from pathlib import Path
import json
import os

import yaml
from ultralytics import YOLO
from ultralytics.engine.tuner import Tuner

# Two anchors, the split season_val.py and loso_train.py use. HERE owns what
# belongs to this folder -- the config. CODEBASE owns the shared trees: data/ is
# the dataset every stage reads, run/ is where training output lives with the
# other sweeps. Anchoring on the file rather than the cwd means the script runs
# the same from the repo root, from codebase/, or from codebase/tune/.
HERE = Path(__file__).resolve().parent      # codebase/tune
CODEBASE = HERE.parent                      # codebase -- where data/ and run/ live
CONFIG = HERE / "tune.yaml"

NOISE_FLOOR = 0.032   # split-to-split std over the 17-run sweep; see kfold.yaml

with open(CONFIG) as f:
    cfg = yaml.safe_load(f)

tuner_cfg = cfg.get("tuner", {})
train_cfg = cfg.get("train", {})
space = cfg["space"]

TRIALS = tuner_cfg.get("iterations", 100)
MODEL = train_cfg.get("model", "yolo11s.pt")

# Relative dataset paths in tune.yaml resolve against codebase/, matching how
# train.py resolves data/data.yaml -- NOT against this folder, which holds no data.
if train_cfg.get("data") and not os.path.isabs(train_cfg["data"]):
    train_cfg["data"] = str(CODEBASE / train_cfg["data"])

# The tune_dir must be STABLE across invocations, because that is what makes a
# search resumable. Tuner counts the rows already in tune_results.ndjson and
# continues from there:
#
#     start = len(self._load_local_results())   if tune_file.exists()
#     for i in range(start, iterations): ...
#
# So finishing 100 trials and then re-running with iterations: 300 runs trials
# 101-300 against the accumulated history, rather than starting over. It is
# automatic -- there is no resume flag to set. Neither a timestamp nor the trial
# count may appear in the path, or every invocation lands in a fresh directory
# and silently starts from zero.
#
# To start a clean search instead: change `tuner.session`, or move the existing
# session directory aside.
SESSION_NAME = tuner_cfg.get("session") or "main"
PROJECT_NAME = f"RoadSight-tune-{Path(MODEL).stem}"
# run/ lives beside the other sweeps under codebase/, not inside this folder:
# checkpoints are large and belong with kfold and loso output.
PROJECT_DIR = str(CODEBASE / "run/tune" / PROJECT_NAME)

model = YOLO(MODEL)
tune_args = {
    **model.overrides,
    **train_cfg,
    "space": space,
    "project": PROJECT_DIR,
    "name": SESSION_NAME,
}
# strip null-valued keys so Ultralytics' own defaults apply
tune_args = {k: v for k, v in tune_args.items() if v is not None}

tuner = Tuner(args=tune_args)
tuner(iterations=TRIALS, cleanup=tuner_cfg.get("cleanup", False))

tune_dir = Path(tuner.tune_dir)
best_yaml = tune_dir / "best_hyperparameters.yaml"
print(f"\nsearch output: {tune_dir}")
if best_yaml.exists():
    print(f"best hyperparameters: {best_yaml}")

# ---------------------------------------------------------------------------
# Verification: re-score the winning checkpoint on both splits.
#
# The tuner optimises fitness = val mAP50-95 computed DURING training, which is a
# maximum over ~100 noisy epochs. Test is used ONLY here, once, after the search
# has fully finished -- never as an optimisation target.
# ---------------------------------------------------------------------------

# Untuned reference: this same model's model-zoo entry, READ rather than
# hardcoded. Two floats copied in by hand go stale the moment `train.model`
# changes, and the stale pair still prints a plausible-looking delta.
BASELINE_EVAL = CODEBASE / "run/recipe" / Path(MODEL).stem / "eval.json"


def untuned_reference():
    """{mAP50, mAP50-95} for the untuned recipe on test, or None if absent."""
    if not BASELINE_EVAL.exists():
        return None
    doc = json.loads(BASELINE_EVAL.read_text(encoding="utf-8"))
    block = doc["splits"]["test"]
    block = block.get("metrics", block)          # two eval.json layouts ship
    row = block.get(doc.get("primary_head")) or next(iter(block.values()))
    return {"mAP50": row["mAP50"], "mAP50-95": row["mAP50-95"]}


best_pt = tune_dir / "weights" / "best.pt"
if not best_pt.exists():
    raise SystemExit(f"{best_pt} not found -- the search produced no checkpoint")

print(f"\n=== verifying {best_pt} ===")
print(f"{'split':<6}{'mAP50':>9}{'mAP50-95':>10}{'P':>8}{'R':>8}")
verify = {}
for split in ("val", "test"):
    m = YOLO(str(best_pt))
    r = m.val(data=train_cfg["data"], split=split, device=train_cfg.get("device", 0),
              plots=False, verbose=False, project=str(tune_dir),
              name=f"verify-{split}", exist_ok=True)
    verify[split] = {"mAP50": float(r.box.map50), "mAP50-95": float(r.box.map),
                     "precision": float(r.box.mp), "recall": float(r.box.mr)}
    print(f"{split:<6}{r.box.map50:>9.4f}{r.box.map:>10.4f}"
          f"{r.box.mp:>8.3f}{r.box.mr:>8.3f}")
    del m

# The number that decides whether the search was worth the GPU time.
baseline = untuned_reference()
if baseline is None:
    print(f"\nWARNING: {BASELINE_EVAL} not found -- no untuned reference to compare "
          f"against. Run the model-zoo recipe for this model first.")
else:
    shipped = verify["test"]
    d50 = shipped["mAP50"] - baseline["mAP50"]
    d = shipped["mAP50-95"] - baseline["mAP50-95"]
    print(f"\nvs untuned {Path(MODEL).stem} (test): "
          f"mAP50 {baseline['mAP50']:.4f} -> {shipped['mAP50']:.4f} ({d50:+.4f}) | "
          f"mAP50-95 {baseline['mAP50-95']:.4f} -> {shipped['mAP50-95']:.4f} ({d:+.4f})")
    if max(abs(d50), abs(d)) < NOISE_FLOOR:
        print(f"NOTE: |delta| is inside the {NOISE_FLOOR} split-to-split standard "
              "deviation measured across the 17-run sweep. Treat a gain this size "
              "as unproven without repeated seeds or k-fold.")
    verify["delta_vs_untuned"] = {"mAP50": d50, "mAP50-95": d}

(tune_dir / "verify.json").write_text(json.dumps(verify, indent=2), encoding="utf-8")
print(f"\nwritten to {tune_dir / 'verify.json'}")
