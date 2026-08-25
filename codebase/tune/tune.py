from datetime import datetime
from pathlib import Path
from ultralytics import YOLO
from ultralytics.engine.tuner import Tuner
import json
import os
import yaml
import wandb

os.system("clear")  # clear terminal

# Everything is anchored to this file's directory, not the cwd, so the script
# runs the same from the repo root as from codebase/.
ROOT_DIR = Path(__file__).resolve().parent
CONFIG = ROOT_DIR / "tune.yaml"


# The search algorithm this subclasses (BLX-alpha crossover + log-normal
# mutation with a decaying sigma) has no paper of its own; see the ACADEMIC
# REFERENCES block in tune.yaml for the per-mechanism citations and DOIs.
class ConfigTuner(Tuner):
    """Tuner that snaps declared hyperparameters to integers.

    Ultralytics' Tuner int-rounds only close_mosaic and epochs, so any other
    integer-valued search key (batch, nbs, mask_ratio, ...) is emitted as a
    float. A float batch reaches torch's BatchSampler and raises ValueError,
    which Tuner catches and records as fitness=0.0 — every trial fails silently.
    """

    def __init__(self, args, int_params=None, _callbacks=None):
        self.int_params = int_params or {}
        super().__init__(args=args, _callbacks=_callbacks)

    def _mutate(self, *args, **kwargs):
        hyp = super()._mutate(*args, **kwargs)
        for k, step in self.int_params.items():
            if k not in hyp:
                continue
            step = max(int(step or 1), 1)
            lo, hi = self.space[k][0], self.space[k][1]
            v = max(int(round(hyp[k] / step)) * step, step)
            hyp[k] = int(min(max(v, lo), hi))
        return hyp

with open(CONFIG) as f:
    cfg = yaml.safe_load(f)

tuner_cfg = cfg.get("tuner", {})
train_cfg = cfg.get("train", {})
space = cfg[tuner_cfg.get("use_space", "space")]

TRIALS = tuner_cfg.get("iterations", 100)
MODEL = train_cfg.get("model", "yolo26n.pt")

# Relative dataset paths in tune.yaml are read as relative to this file, matching
# how train.py resolves data/data.yaml.
if train_cfg.get("data") and not os.path.isabs(train_cfg["data"]):
    train_cfg["data"] = str(ROOT_DIR / train_cfg["data"])

SESSION_NAME = f"fine-tune-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{TRIALS}"
PROJECT_NAME = f"RoadSight-tune-{os.path.splitext(os.path.basename(MODEL))[0]}-{TRIALS}"
PROJECT_DIR = str(ROOT_DIR / "run/tune" / PROJECT_NAME)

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

wandb.init(project=PROJECT_NAME, name=SESSION_NAME, config=tune_args)

# Trials train in a subprocess, so the parent's trainer callbacks never fire and
# Ultralytics' built-in W&B integration would open one run per trial. Disabling
# W&B for children (after the parent run exists) keeps a single tuning run.
if not tuner_cfg.get("per_trial_wandb", False):
    os.environ["WANDB_MODE"] = "disabled"

tuner = ConfigTuner(args=tune_args, int_params=tuner_cfg.get("int_params"))
tuner(iterations=TRIALS, cleanup=tuner_cfg.get("cleanup", False))

# ---------------------------------------------------------------------------
# Post-run: replay the trial history into W&B, then verify the tuned model.
# ---------------------------------------------------------------------------
tune_dir = Path(tuner.tune_dir)
results_ndjson = tune_dir / "tune_results.ndjson"      # NOT .csv -- see below
best_yaml = tune_dir / "best_hyperparameters.yaml"

# Ultralytics 8.4.60 writes NDJSON, one JSON object per trial
# (engine/tuner.py:131 sets `self.tune_file = self.tune_dir / "tune_results.ndjson"`,
# appended by _save_local_result). An earlier version of this script read
# `tune_results.csv`, which that release never creates, so the whole W&B replay
# block below silently did nothing. Each record is:
#     {"iteration": int, "fitness": float, "hyperparameters": {...},
#      "datasets": {...}, "save_dirs": {...}}
trials = []
if results_ndjson.exists():
    for line in results_ndjson.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                trials.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a trial killed mid-write leaves a partial line
    trials.sort(key=lambda r: r.get("iteration", 0))
else:
    print(f"WARNING: {results_ndjson} not found -- nothing to replay")

if trials:
    best_so_far = float("-inf")
    for r in trials:
        fit = float(r.get("fitness") or 0.0)
        best_so_far = max(best_so_far, fit)
        hyp = r.get("hyperparameters", {})
        wandb.log({"trial": r.get("iteration", 0), "fitness": fit,
                   "best_fitness": best_so_far,
                   **{f"hp/{k}": hyp[k] for k in space if k in hyp}})

    best = max(trials, key=lambda r: float(r.get("fitness") or 0.0))
    wandb.summary["best_fitness"] = float(best.get("fitness") or 0.0)
    wandb.summary["best_trial"] = best.get("iteration")
    print(f"\nbest trial {best.get('iteration')} -- fitness {best.get('fitness')}")

    art = wandb.Artifact("tune_results", type="dataset")
    art.add_file(str(results_ndjson))
    if best_yaml.exists():
        art.add_file(str(best_yaml))
    wandb.log_artifact(art)

if best_yaml.exists():
    raw = "\n".join(l for l in best_yaml.read_text(encoding="utf-8").splitlines()
                    if not l.startswith("#"))
    for k, v in (yaml.safe_load(raw) or {}).items():
        wandb.summary[f"best_hp/{k}"] = v

# --- verification on the held-out split, through both heads -------------------
# The tuner optimises fitness = val mAP50-95 computed DURING training, and that
# validation always runs through the one2one (NMS-free) head: the `end2end`
# override lives in the standalone branch of BaseValidator.__call__
# (engine/validator.py:172), which the in-training path never reaches. Nor can a
# callback fix it -- Tuner runs each trial via `subprocess.run` (tuner.py:513),
# so no parent-process callback fires inside a trial.
#
# WE DEPLOY THE one2many (NMS) HEAD, which is consistently the more accurate one
# on this dataset. Fitness is therefore a PROXY for what we ship, and the tuned
# checkpoint has to be re-scored explicitly or the number that justified the
# search is not the number that ships.
#
# Test is used ONLY here, once, after the search has fully finished. It is never
# an optimisation target -- the search runs on `split: val` (see tune.yaml).
DEPLOY_HEAD = "one2many"          # what we export and run on the edge device

# Current untuned reference: run/recipe/yolo26n, test split, one2many head.
BASELINE = {"mAP50": 0.7993, "mAP50-95": 0.4523}

best_pt = tune_dir / "weights" / "best.pt"
if best_pt.exists():
    print(f"\n=== verifying {best_pt} ===")
    print(f"{'split':<6}{'head':<10}{'mAP50':>9}{'mAP50-95':>10}{'P':>8}{'R':>8}")
    verify = {}
    for split in ("val", "test"):
        for e2e, tag in ((True, "one2one"), (False, "one2many")):
            m = YOLO(str(best_pt))
            head = m.model.model[-1]
            if not getattr(head, "end2end", False):
                if not e2e:
                    continue      # not an end2end model: only one head exists
            else:
                head.end2end = e2e
            r = m.val(data=train_cfg["data"], split=split, device=train_cfg.get("device", 0),
                      plots=False, verbose=False, project=str(tune_dir),
                      name=f"verify-{split}-{tag}", exist_ok=True)
            verify[f"{split}/{tag}"] = {"mAP50": float(r.box.map50), "mAP50-95": float(r.box.map),
                                        "precision": float(r.box.mp), "recall": float(r.box.mr)}
            mark = "  <- DEPLOYED" if (split == "test" and tag == DEPLOY_HEAD) else ""
            print(f"{split:<6}{tag:<10}{r.box.map50:>9.4f}{r.box.map:>10.4f}"
                  f"{r.box.mp:>8.3f}{r.box.mr:>8.3f}{mark}")
            del m

    # The number that decides whether the search was worth 26 hours.
    shipped = verify.get(f"test/{DEPLOY_HEAD}")
    if shipped:
        d50 = shipped["mAP50"] - BASELINE["mAP50"]
        d = shipped["mAP50-95"] - BASELINE["mAP50-95"]
        print(f"\nvs untuned yolo26n (test, {DEPLOY_HEAD}): "
              f"mAP50 {BASELINE['mAP50']:.4f} -> {shipped['mAP50']:.4f} ({d50:+.4f}) | "
              f"mAP50-95 {BASELINE['mAP50-95']:.4f} -> {shipped['mAP50-95']:.4f} ({d:+.4f})")
        if max(abs(d50), abs(d)) < 0.032:
            print("NOTE: |delta| is inside the 0.032 split-to-split standard deviation "
                  "measured across the 17-run sweep. Treat a gain this size as unproven "
                  "without repeated seeds or k-fold.")
        verify["delta_vs_untuned"] = {"mAP50": d50, "mAP50-95": d}

    # Disk first: a W&B export has silently dropped columns before.
    (tune_dir / "verify.json").write_text(json.dumps(verify, indent=2), encoding="utf-8")
    wandb.summary.update({f"verify/{k}/{kk}": vv for k, v in verify.items()
                          if isinstance(v, dict) for kk, vv in v.items()})
    print(f"\nwritten to {tune_dir / 'verify.json'}")
else:
    print(f"WARNING: {best_pt} not found -- skipping verification")

wandb.finish()
