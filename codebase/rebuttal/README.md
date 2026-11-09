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
- Nothing here has been committed yet. `work/` (caches, shifted test copies) is git-ignored.

## Environment

- Ultralytics 8.4.131, torch 2.15.0+cu132, Python 3.12, one RTX 4500 Ada (24 GB).
  The venv used is in the session scratchpad; `requirements-lock.txt` plus `scipy`,
  `imagehash`, `scikit-learn` reproduce it.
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
| `run_rtx6000.sh` | R1.2, R1.5 | batch 3, **runs on the RTX 6000 Ada** (see `HANDOFF_RTX6000.md`): preflight, then `control_train.py --stream rtx6000` = the 8 Table 3 Pareto-front configurations (rtdetr-x AdamW lr 1e-4) and YOLO26 s/m/l/x AdamW, one at a time; then check, score, pack | `run/rebuttal-front`, `run/rebuttal-optim`, `rtx6000_results.tar.gz` |
| `check_runs.py` | R1.2, R1.5 | per run: paper protocol in `args.yaml`, 100 epochs, no non-finite loss, no validation collapse | `logs/rtx6000_check.txt` |
| `front_located.py` | R1.2 | located-only test/val scores of the 8 front models, beside the rerun's all-image score and the Table 3 number (reproduction check) | `result_front/front_located.json` |
| `run_front.sh` | (superseded) | batch 3 on the RTX 4500, discarded (below) | `discarded_rtx4500/` |
| `control_eval.py` | R1.5 | AdamW minus MuSGD (n paired by seed; s-x against the Table 3 number) and mosaic 0 minus 0.5, on all and located test/val images | `result_control/control_eval.json` |

Re-running a script reuses `work/cache/*.npz`; delete the cache to force new inference.

## Status (2026-11-09; batch 3 pending on the RTX 6000)

| Item | Status | Headline (details in rebuttal.tex Part F) |
|---|---|---|
| R1.2 leakage | done | 45 unlocated test images have near-duplicate frames in train/val. Test mAP50-95 0.447 all vs 0.389 located (k-fold YOLO26n, 10 runs). YOLO26n vs RT-DETR-l unchanged. Validation shows the same (0.411 vs 0.389), so checkpoint selection is affected too. |
| R1.2 Table 3 | **pending, RTX 6000** (`HANDOFF_RTX6000.md`) | 8 Pareto-front configurations retrained on the Table 3 machine for a located-only column; the other 9 keep the k-fold estimate (0.058). Table 3 numbers and latency stay as published |
| R1.3 site overlap | done | strict minus full: summer -0.010, winter +0.049, autumn -0.040; winter still hardest on unseen sites (0.117) |
| R1.3 x R1.2 | done | summer LOSO minus pooled gap is -0.289 on matched but -0.031 on matched-located: mostly leakage. Winter -0.323 either way |
| R1.4 scale, altitude | done | winter lowest in every area tertile and in the same altitude band (>=70 m: 0.036 vs 0.276 / 0.295) |
| R1.5 optimiser n | done | AdamW minus MuSGD +0.006 test (both seeds), +0.009/+0.013 on located test images |
| R1.5 optimiser s-x | provisional (RTX 4500), **rerun pending on RTX 6000** | AdamW minus Table 3 MuSGD: s +0.019, m +0.015, l +0.017, x -0.015, but the partner is on another machine; replaced by the RTX 6000 runs |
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
Batch 3 runs on the RTX 6000: follow `HANDOFF_RTX6000.md`. When `rtx6000_results.tar.gz` is
unpacked into `rebuttal/rtx6000/`, fill rebuttal.tex Part F.6 and the F.5 s-x table from it.
