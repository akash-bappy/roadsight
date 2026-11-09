# Handoff: rebuttal trainings on the RTX 6000 Ada

One script, about 6 to 9 hours, no decisions needed while it runs. Results come back as one
tarball. Written 2026-11-09.

## Why this runs on the RTX 6000

Table 3 was trained on the RTX 6000 Ada workstation (torch 2.13.0, Ultralytics 8.4.131).
Rerunning the same configurations on the RTX 4500 Ada (torch 2.15.0) did not reproduce
Table 3. Test mAP50-95 rerun minus Table 3 had SD 0.033 across the 8 models, against a seed
SD of 0.014 on one machine; RT-DETR-x came out 0.426 against 0.488, and RT-DETR-l diverged at
epoch 36. Those runs are discarded and kept only for the record in
`run/discarded-rtx4500/` and `rebuttal/discarded_rtx4500/`. Numbers that are compared with
Table 3 are therefore produced on the Table 3 machine and environment.

## What runs (12 trainings, one at a time, seed 0, `train.yaml` protocol)

| Reviewer item | Runs | Output | Time on the RTX 4500 |
|---|---|---|---|
| R1.2: located-only column for Table 3 | the 8 Pareto-front configurations: yolov8n, yolo11n, yolo11s, yolo26n, yolo26s, yolo26x, rtdetr-l, rtdetr-x (AdamW, lr 1e-4, as the reported run) | `run/rebuttal-front/` | about 5.0 h |
| R1.5: optimiser control at s to x | YOLO26 s, m, l, x with AdamW (lr 0.001429, momentum 0.9, warmup bias lr 0), against Table 3 MuSGD | `run/rebuttal-optim/yolo26?-adamw-s0` | about 3.7 h |

These stay on the RTX 4500 and are not rerun: LOSO (R1.3, R1.4), the YOLO26n optimiser and
mosaic controls (paired on the same machine), and every k-fold analysis. Each of them compares
models with each other on one machine, never with Table 3.

## Steps on the RTX 6000 machine

1. **Code.** The repository must be at commit `d313d91` (branch `anonymization`, or `rebuttal`
   once it is pushed). Unpack the scripts into `codebase/`:
   ```bash
   tar xzf rebuttal_rtx6000_scripts.tar.gz -C <repo>/codebase      # creates codebase/rebuttal/
   ```
   Do not copy `run/` or `rebuttal/work/` from the RTX 4500; the RTX 6000 must train its own runs.
2. **Environment.** Use the environment that trained Table 3: Python 3.12, torch 2.13.0,
   Ultralytics 8.4.131, plus scipy and pyyaml. If it is gone, run
   `pip install -r codebase/requirements.txt` in a fresh venv.
3. **Run** inside tmux or screen, so a closed terminal does not stop it:
   ```bash
   cd <repo>/codebase
   PY=$(which python) bash rebuttal/run_rtx6000.sh 2>&1 | tee rebuttal/logs/rtx6000_driver.log
   ```
   The preflight stops with exit code 2 if the GPU, torch or Ultralytics version, the
   hashes of `train.yaml`, `train.py`, `metadata.json`, `data.yaml` or
   `baseline_results.json`, or the image counts (977 train, 210 valid, 229 test) differ.
   Fix the cause rather than using `FORCE=1`, since a mismatch is exactly what made the
   RTX 4500 runs unusable.
4. **Monitor** (from `codebase/`):
   ```bash
   python rebuttal/control_train.py --stream rtx6000 --list     # done / todo per run
   tail -f rebuttal/logs/rtx6000_train.log
   ```
   The script is idempotent: after a crash or reboot, run step 3 again and finished runs are
   skipped.
5. **Read the end of the driver log.**
   - `check_runs.py` prints `ALL OK` or names the run with a problem: wrong arguments, fewer
     than 100 epochs, non-finite loss, or validation mAP collapsing after the best epoch.
   - `front_located.py` prints the 8-model table and `rerun_minus_paper_test`.
     If `max_abs` is about 0.005 or less, Table 3 is reproduced on its own machine, and the
     lost zoo checkpoints are effectively recovered for these 8. A larger value is itself a
     result: report it, do not tune anything.
   - If a run diverges (for example RT-DETR-l, as on the RTX 4500), do not change its
     settings. Report it; changing a configuration is an authors' decision.
6. **Bring back** `codebase/rebuttal/rtx6000_results.tar.gz`. It contains logs, versions,
   `args.yaml`, `results.csv`, `eval.json` and the two result JSONs; it has no weights, image
   lists or GPS. The weights stay on the RTX 6000 under `run/`. On the RTX 4500 machine:
   ```bash
   mkdir -p codebase/rebuttal/rtx6000
   tar xzf rtx6000_results.tar.gz -C codebase/rebuttal/rtx6000
   ```

## After the results are back (on the RTX 4500, with Claude)

Ask: *"RTX 6000 results are in codebase/rebuttal/rtx6000. Fill rebuttal.tex F.6 and replace the
F.5 s-x table, following codebase/rebuttal/HANDOFF_RTX6000.md."* That means:

- **F.6:** the per-model table (Table 3, rerun all, located, unlocated, all minus located,
  validation all and located) from `rtx6000/result_front/front_located.json`. Add the
  located-only shift range, the Spearman correlation of all against located, and the
  reproduction check (`rerun_minus_paper_test`, `rerun_minus_paper_val`).
- **F.5 "Other scales":** replace the RTX 4500 s-x numbers (marked provisional) with
  `rtx6000/result_control/control_eval.json`. Its n and mosaic entries print "missing" on the
  RTX 6000; they stay from the RTX 4500.
- Update the Part E rows R1.2 and R1.5, the README status table, and the memory note.

## Files

| File | Role |
|---|---|
| `run_rtx6000.sh` | the whole job: preflight, train, retry, check, score, pack |
| `control_train.py` | job list (`--stream rtx6000`) and training through `train/train.py` |
| `check_runs.py` | protocol and divergence check per run |
| `front_located.py` | R1.2 located-only scores for the 8 front models |
| `control_eval.py` | R1.5 AdamW minus MuSGD |
| `evalkit.py` | per-image capture and subset AP (used by both scorers) |
