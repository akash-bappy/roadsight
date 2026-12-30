# Rebuttal experiments (CVC 2027 reviews)

Code and results for the reviewer response to the ROADSIGHT paper. The response plan and the
results written for the authors are in the paper repository,
`RoadSight--CVC27/template/sec/rebuttal.tex` (Parts A to E plan, Part F results). This
folder is the source of record for every number in Part F.

## Ground rules

- Branch `rebuttal`, created from `anonymization` (d313d91). New code lives only in
  `codebase/rebuttal/`; `train/`, `loso/`, `kfold/`, `data/` and the paper's result folders
  are not modified.
- The dataset (images, labels, splits, metadata) is accepted and is never written. Ultralytics
  rewrites `data/*/labels.cache`; that file is git-ignored and not part of the release.
- No GPS coordinates or capture times leave the machine or enter any result file.
- `run/`, weights and `*.log` are git-ignored. Each RTX 6000 run's small records (`eval.json`,
  `args.yaml`, `results.csv`, `verify.json`) are copied to `run_record/` and tracked; the weights
  stay under `codebase/run/` on the RTX 6000. `work/` (caches, shifted test copies) is git-ignored.

## Environment

- Batches 1 and 2 (LOSO, YOLO26n optimiser and mosaic controls, k-fold analyses): Ultralytics
  8.4.131, torch 2.15.0+cu132, Python 3.12, one RTX 4500 Ada (24 GB). The venv used is in the
  session scratchpad; `requirements-lock.txt` plus `scipy`, `imagehash`, `scikit-learn` reproduce it.
- Batch 3 (everything compared with Table 3): the RTX 6000 Ada workstation that trained Table 3,
  repo venv `.venv` (Python 3.12.3, torch 2.13.0+cu130, Ultralytics 8.4.131), 2 GPUs. Versions
  and hashes are recorded in `logs/env_rtx6000.txt`. Rerunning Table 3 configurations on the RTX
  4500 did not reproduce Table 3 (see "Not run on purpose").
- Always run from `codebase/` with
  `WANDB_MODE=disabled YOLO_CONFIG_DIR=$PWD/rebuttal/.ultralytics`.
  The global `~/.config/Ultralytics/settings.json` points `weights_dir` at another project and
  makes training fail with a PermissionError.
- Every capture checks that AP recomputed from the captured boxes equals `model.val()` to 1e-4
  (`evalkit.capture`), so all subset numbers are on the validator's own scale.

## Scripts

| Script | Reviewer item | What it does | Output |
|---|---|---|---|
| `evalkit.py` | all | `capture()` records per-image GT and predictions from one `model.val()`; `evaluate()` recomputes AP on image subsets, merged classes, box strata, ignore regions; `error_breakdown()` | (library) |
| `verify_split.py` | Sec. 3.3 | runs Algorithm 1 of the paper as printed and asserts that it reproduces the released split (1,416 of 1,416 images) | (stdout) |
| `near_dup.py` | R1.2 | nearest train/val neighbour of each test image (ResNet-50 cosine, pHash) | `result_test/near_dup.json` |
| `test_analyses.py` | R1.2, R1.6, R2.5 | the paper's 10 k-fold YOLO26n checkpoints (`run/kfold-baseline`) on test: located vs unlocated, T+X merged, AP50/75, errors and confusion, pitch strata, centre strata, horizontal and vertical shifts | `result_test/test_analyses.json` |
| `kfold_located.py` | R1.2 | paired YOLO26n minus RT-DETR-l (k-fold re-run) on all vs located test images | `result_test/kfold_located.json` |
| `make_loso_config.py` | R1.3, R1.4 | writes `loso_rebuttal.yaml` (LOSO protocol of the paper, plus the `strict` variant, rebuttal output paths) | `loso_rebuttal.yaml` |
| `run_gpu.sh` | R1.3, R1.4, R1.5 | batch 1: 9 LOSO runs and the YOLO26n optimiser control (`optim_control.py`) | `run/rebuttal-loso`, `run/rebuttal-optim`, `result_loso/` |
| `loso_strata.py` | R1.3, R1.4 | LOSO checkpoints: full / strict / strict-located, matched vs matched-located gap, area tertiles, scale-standardised mAP, altitude bands | `result_loso/loso_strata.json` |
| `control_train.py` | R1.5 | batch 2: YOLO26 s/m/l/x with AdamW (seed 0) and YOLO26n with mosaic 0 (seeds 0, 1). Idempotent; `--list` shows status | `run/rebuttal-optim`, `run/rebuttal-mosaic` |
| `run_train.sh` | R1.5 | batch 2 driver: two GPU streams, a retry pass, then `control_eval.py` | `logs/control_*.log` |
| `run_rtx6000.sh` | R1.2, R1.5 | batch 3, **runs on the RTX 6000 Ada**: preflight (GPU, versions, config and data hashes, image counts), then `control_train.py --stream rtx6000` = the 8 Table 3 Pareto-front configurations (rtdetr-x AdamW lr 1e-4) and YOLO26 s/m/l/x AdamW, one worker per GPU (jobs claimed by flock); then check, score, copy records | `run/rebuttal-front`, `run/rebuttal-optim`, `run_record/` |
| `check_runs.py` | R1.2, R1.5 | per run: paper protocol in `args.yaml`, 100 epochs, no non-finite loss, no validation collapse | `logs/rtx6000_check.txt` |
| `front_located.py` | R1.2 | `--table3`: located-only test/val scores of all 17 original Table 3 checkpoints (`run/recipe`); default: the 8 batch-3 reruns (superseded) | `result_front/table3_located.json`, `front_located.json` |
| `run_front.sh` | (superseded) | batch 3 on the RTX 4500, discarded (below) | `discarded_rtx4500/` |
| `loso_pooled_cache.py` | R1.3 | LOSO minus pooled gap against the paper's pooled control (`cache=false`) and a `cache=ram` pooled yolo26n (`run/rebuttal-front/yolo26n`), since the LOSO arms ran at `cache=true` | `result_loso/loso_pooled_cache.json` |
| `../bench/run_rebuttal_orin.sh` | R1.5 | ON the Orin NX (MAXN SUPER): YOLO26n TensorRT FP16 anchor (paper 10.195 ms), then the Table 3 RT-DETR-l as PyTorch and TensorRT FP32/FP16/INT8 through `bench.py`; `rebuttal_summary.py` writes latency, FPS, power, mAP, the 30 FPS check and the ratio to YOLO26n. Needs `bench/rtdetr-l.pt` (git-ignored, sha256-checked) | `bench/result/rebuttal-orin-nx/` (`summary.md`) |
| `run_table3cfg.sh` | R1.5, F.6 | batch 4 on the RTX 6000: YOLO26 s/m/l/x AdamW with `cache=false` (the Table 3 setting) and a yolov8n `cache=false` reproduction check, one worker per GPU; check; records | `run/rebuttal-optim-c0`, `run/rebuttal-repro`, `run_record/` |
| `run_optional_rtx4500.sh` | todo.md | optional runs on the RTX 4500 (torch 2.13.0), each with its control from the same machine: `optional_rtx4500.py` = RT-DETR-l letterbox vs stretch, YOLO26s vs YOLO26n k-fold, RT-DETR-l LOSO, third pooled YOLO26n seed (seeds 0, 1 used torch 2.15.0) | `run/optional-rtx4500`, `result_optional/` |
| `control_eval.py` | R1.5 | AdamW minus MuSGD (n paired by seed; s-x against the Table 3 number) and mosaic 0 minus 0.5, on all and located test/val images | `result_control/control_eval.json` |

Re-running a script reuses `work/cache/*.npz`; delete the cache to force new inference.

## Status (2026-11-09; all batches done, all analyses on the paper's own checkpoints)

| Item | Status | Headline (details in rebuttal.tex Part F) |
|---|---|---|
| R1.2 leakage | done | 45 unlocated test images have near-duplicate frames in train/val. Test mAP50-95 0.449 all vs 0.391 located (paper's k-fold YOLO26n, 10 runs). YOLO26n vs RT-DETR-l unchanged (-0.002 all, +0.002 located). Validation shows the same (Table 3 YOLO26n 0.410 vs 0.384), so checkpoint selection is affected too. |
| R1.2 Table 3 | done (original checkpoints) | all 17 Table 3 models (`result_front/table3_located.json`): all minus located 0.049 to 0.098 (mean 0.066), Spearman 0.95; no model leaves a Pareto front, the both-front set and the YOLO26n selection are unchanged. Table 3 reproduces bit-for-bit with `cache=false` (yolov8n, `run/rebuttal-repro`); the batch-3 reruns differed because they used `cache=ram` (train.yaml since b1e901c) and, for RT-DETR-x, momentum 0.937 / warmup bias lr 0.1 |
| R1.3 site overlap | done | full minus strict: summer +0.007, winter -0.046, autumn +0.036; winter still hardest on unseen sites (0.128) |
| R1.3 x R1.2 | done | summer LOSO minus pooled gap is -0.282 on matched but -0.042 on matched-located: mostly leakage. Winter -0.318 either way. With a `cache=ram` pooled control (the LOSO arms' setting) the gaps are -0.299 / -0.315 / -0.103 (summer located -0.036): at most 0.023 apart |
| R1.4 scale, altitude | done | winter lowest in every area tertile and in the same altitude band (>=70 m: 0.055 vs 0.229 / 0.316) |
| R1.5 optimiser n | done | AdamW minus MuSGD +0.006 test (both seeds), +0.009/+0.013 on located test images |
| R1.5 optimiser s-x | done (RTX 6000, `cache=false`) | AdamW minus the original Table 3 MuSGD checkpoint, test all: s -0.010, m +0.013, l +0.012, x -0.032 (mean -0.004); val +0.001, +0.022, +0.011, -0.004. The `cache=ram` arms (rebuttal-optim) and the RTX 4500 arms are superseded |
| R1.5 mosaic | done | YOLO26n mosaic 0 minus 0.5: test -0.007, -0.022 (2 seeds). RT-DETR (no mosaic) is not favoured |
| R1.6 T-class errors | done | misses (~22-23%) and box extent dominate; T/X confusion minor |
| R2.5 centre prior | done | horizontal shifts do not lower mAP (vertical control does slightly) |

## Not run on purpose

- **Retraining Table 3, k-fold or LOSO.** The paper's checkpoints are on the RTX 6000 (found
  2026-11-09; the earlier search covered only the RTX 4500 machine and an SSD copy): Table 3 in
  `run/recipe/` (RT-DETR-x = `rtdetr-x-lr1e4`), k-fold in `run/kfold-baseline` and
  `run/kfold-rtdetr-l`, LOSO in `run/loso`, pooled control = `run/recipe/yolo26n`. Each reproduces
  its published number exactly. The reruns made before (RTX 2080 k-fold, RTX 4500 LOSO and front,
  batch 3 front on the RTX 6000) are superseded; their records stay in `run_record/` and
  `discarded_rtx4500/`.
- **Anything compared with Table 3 must use `cache=false`** and copy the optimiser arguments from
  `result/baseline/args/` (copies of `run/recipe/*/*/args.yaml`); `train.yaml` has `cache: ram` since
  2026-09-18 (b1e901c), as its comment and `codebase/readme.md` now say. The k-fold and LOSO
  checkpoints used `cache: true` (= ram) and match the current recipe.
- Anything whose result is already in a result file or document: check
  `RoadSight--CVC27/todo_results/` and `codebase/result/` before training.

## Not run (needs a person, hardware or an outside service)

- RT-DETR-l on an own Jetson Orin NX (R1.5): needs the board.
- Annotator agreement for T boxes (R1.6): needs a second annotator; write to a side file only.
- Map-derived labels (R2.4): would send capture coordinates to a map service; only possible
  fully offline with a local map extract, and only aggregate counts may be published.
- RT-DETR with mosaic (R1.5): Ultralytics' RT-DETR mosaic trains at 1280 px, so it is not a
  clean control; the YOLO26n mosaic-0 arm measures the mosaic effect from the other side.

## Open decisions for the authors

1. How to report located-only scores in the paper (column in Table 3 and the k-fold table, or
   footnote), and whether to publish the 45 unlocated test stems as an optional exclusion list
   (documentation only, no data change).
2. Whether the abstract's "0.08 to 0.32" and the Sec. 5.4 summer gap get the located-only value
   beside them.
3. The validation split also contains 41 unlocated images (YOLO26n: val mAP50-95 0.411 all,
   0.389 located), so checkpoint selection and the validation Pareto front (Table 5) are
   optimistic in the same direction; this can only be quantified for the k-fold models.

## How to resume

```bash
cd codebase
export WANDB_MODE=disabled YOLO_CONFIG_DIR=$PWD/rebuttal/.ultralytics
python rebuttal/control_train.py --list          # which batch-2 runs are done
python rebuttal/control_train.py --stream all    # finish or retry the rest, one at a time
python rebuttal/control_eval.py                  # deltas once runs exist
```
Then copy the numbers from `result_control/control_eval.json` into rebuttal.tex Part F.5.
Batch 3 runs on the RTX 6000 (from `codebase/`, in tmux; idempotent, finished runs are skipped):
`PY=../.venv/bin/python bash rebuttal/run_rtx6000.sh 2>&1 | tee rebuttal/logs/rtx6000_driver.log`.
Do not use `FORCE=1` past a failed preflight. `control_eval.py` keeps entries whose checkpoints
are on the other machine, so it can be rerun on either. Results for rebuttal.tex Part F.6 and the
F.5 s-x table: `result_front/front_located.json`, `result_control/control_eval.json`, `run_record/`.
