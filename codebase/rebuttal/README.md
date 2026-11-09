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
| `near_dup.py` | R1.2 | nearest train/val neighbour of each test image (ResNet-50 cosine, pHash) | `result_test/near_dup.json` |
| `test_analyses.py` | R1.2, R1.6, R2.5 | 10 re-run k-fold YOLO26n checkpoints on test: located vs unlocated, T+X merged, AP50/75, errors and confusion, pitch strata, centre strata, horizontal and vertical shifts | `result_test/test_analyses.json` |
| `kfold_located.py` | R1.2 | paired YOLO26n minus RT-DETR-l (k-fold re-run) on all vs located test images | `result_test/kfold_located.json` |
| `make_loso_config.py` | R1.3, R1.4 | writes `loso_rebuttal.yaml` (LOSO protocol of the paper, plus the `strict` variant, rebuttal output paths) | `loso_rebuttal.yaml` |
| `run_gpu.sh` | R1.3, R1.4, R1.5 | batch 1: 9 LOSO runs and the YOLO26n optimiser control (`optim_control.py`) | `run/rebuttal-loso`, `run/rebuttal-optim`, `result_loso/` |
| `loso_strata.py` | R1.3, R1.4 | LOSO checkpoints: full / strict / strict-located, matched vs matched-located gap, area tertiles, scale-standardised mAP, altitude bands | `result_loso/loso_strata.json` |
| `control_train.py` | R1.5 | batch 2: YOLO26 s/m/l/x with AdamW (seed 0) and YOLO26n with mosaic 0 (seeds 0, 1). Idempotent; `--list` shows status | `run/rebuttal-optim`, `run/rebuttal-mosaic` |
| `run_train.sh` | R1.5 | batch 2 driver: two GPU streams, a retry pass, then `control_eval.py` | `logs/control_*.log` |
| `run_rtx6000.sh` | R1.2, R1.5 | batch 3, **runs on the RTX 6000 Ada**: preflight (GPU, versions, config and data hashes, image counts), then `control_train.py --stream rtx6000` = the 8 Table 3 Pareto-front configurations (rtdetr-x AdamW lr 1e-4) and YOLO26 s/m/l/x AdamW, one worker per GPU (jobs claimed by flock); then check, score, copy records | `run/rebuttal-front`, `run/rebuttal-optim`, `run_record/` |
| `check_runs.py` | R1.2, R1.5 | per run: paper protocol in `args.yaml`, 100 epochs, no non-finite loss, no validation collapse | `logs/rtx6000_check.txt` |
| `front_located.py` | R1.2 | located-only test/val scores of the 8 front models, beside the rerun's all-image score and the Table 3 number (reproduction check) | `result_front/front_located.json` |
| `run_front.sh` | (superseded) | batch 3 on the RTX 4500, discarded (below) | `discarded_rtx4500/` |
| `control_eval.py` | R1.5 | AdamW minus MuSGD (n paired by seed; s-x against the Table 3 number) and mosaic 0 minus 0.5, on all and located test/val images | `result_control/control_eval.json` |

Re-running a script reuses `work/cache/*.npz`; delete the cache to force new inference.

## Status (2026-11-09; all batches done)

| Item | Status | Headline (details in rebuttal.tex Part F) |
|---|---|---|
| R1.2 leakage | done | 45 unlocated test images have near-duplicate frames in train/val. Test mAP50-95 0.447 all vs 0.389 located (k-fold YOLO26n, 10 runs). YOLO26n vs RT-DETR-l unchanged. Validation shows the same (0.411 vs 0.389), so checkpoint selection is affected too. |
| R1.2 Table 3 | done (RTX 6000) | 8 Pareto-front configurations retrained on the Table 3 machine (`result_front/front_located.json`): all minus located 0.050 to 0.074 (mean 0.065), Spearman all vs located 0.88. **Table 3 not reproduced on its own machine**: rerun minus Table 3 SD 0.048, max_abs 0.111 (RT-DETR-x 0.377 vs 0.488); the other 7 are +0.018 on average (SD 0.016). The other 9 keep the k-fold estimate (0.058) |
| R1.3 site overlap | done | strict minus full: summer -0.010, winter +0.049, autumn -0.040; winter still hardest on unseen sites (0.117) |
| R1.3 x R1.2 | done | summer LOSO minus pooled gap is -0.289 on matched but -0.031 on matched-located: mostly leakage. Winter -0.323 either way |
| R1.4 scale, altitude | done | winter lowest in every area tertile and in the same altitude band (>=70 m: 0.036 vs 0.276 / 0.295) |
| R1.5 optimiser n | done | AdamW minus MuSGD +0.006 test (both seeds), +0.009/+0.013 on located test images |
| R1.5 optimiser s-x | done (RTX 6000) | AdamW minus Table 3 MuSGD, test all: s -0.009, m +0.022, l +0.013, x -0.013 (val: -0.000, +0.015, +0.027, -0.009). The RTX 4500 values (s +0.019, m +0.015, l +0.017, x -0.015) are superseded |
| R1.5 mosaic | done | YOLO26n mosaic 0 minus 0.5: test -0.007, -0.022 (2 seeds). RT-DETR (no mosaic) is not favoured |
| R1.6 T-class errors | done | misses ~25% and box extent dominate; T/X confusion minor |
| R2.5 centre prior | done | horizontal shifts do not lower mAP (vertical control does slightly) |

## Not run on purpose

- **The 9 Table 3 configurations off both Pareto fronts.** Zoo checkpoints are lost: they are not in this
  repository, in `~/Documents/roadsight`, or in the copy on `/media/ubuntu/ssd/github/roadsight`
  (searched 2026-11-08; `RoadSight--CVC27/todo_results/task2/README.md` records the same).
  Table 3 and the validation table (`todo_results/task3/val_zoo.md`) are on record, so only a
  located-only rescoring is missing. Decided 2026-11-09 (option 2): retrain only the 8 front
  configurations; the k-fold shift stands in for the rest. Latency is not remeasured.
- **Batch 3 on the RTX 4500 (discarded 2026-11-09).** The 7 front reruns on this machine
  (torch 2.15.0) did not reproduce Table 3. Rerun minus Table 3 on test had SD 0.033 against
  a seed SD of 0.014; RT-DETR-x came out 0.426 against 0.488, and RT-DETR-l diverged at epoch
  36. Kept for the record only: `run/discarded-rtx4500/`, `discarded_rtx4500/`. Batch 3 moved
  to the RTX 6000 that trained Table 3, together with the s-x AdamW runs, which are compared
  with Table 3.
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
