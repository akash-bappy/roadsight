# 1. Plackett-Burman screening

**Not yet run.** The code is in place; the allocation is not. The design, analysis
rule, and budget are defined in [`../../todo.md`](../../todo.md#1-pb-screening).

## How it runs

Three separate steps, each resumable, none of which runs another:

    python tune/tune_optuna.py --pb-design     # CPU. Build and write the design.
    sbatch roihu/pb_screen.sbatch              # GPU. 32 rows x 5 folds = 160 fold-trains.
    python tune/tune_optuna.py --pb-analyse    # CPU. Effects, Lenth PSE, include: list.

Settings live under `pb:` in [`../../tune.yaml`](../../tune.yaml); the factor
ranges are the shared `space:` block, so this screen and both searches cannot
drift onto different bounds. Generated files land in this directory. Cheap
end-to-end check first:

  python tune/tune_optuna.py --pb-screen --smoke --mode folds --epochs 10   # 2 rows, separate directory

The configured design has 64 factorial rows plus 4 replicated centre points,
for 68 configurations and 340 fold-trains.

## W&B logging and plots

Each PB row is one W&B run in the `RoadSight-optuna-yolo11s` project and the
`pb-screening` group. The run config contains the actual hyperparameter values,
the coded `-1/0/+1` PB levels, row type, worker, and fold count. The run history
contains each fold's epoch curve (`fold_0/mAP50-95` through
`fold_4/mAP50-95`), the fold score, and the running fold mean. The run summary
contains `J`, `fold_std`, `fold_0_score` through `fold_4_score`, and completion
status. The local JSON files remain the source of record for full curves and
analysis outputs.

For immediate dashboard updates, keep `optuna.wandb.mode: online` and run
`wandb login` once. Epoch validation metrics are sent while each fold trains.
Use `offline` only when network access is unavailable, then run `wandb sync`
on the generated offline directories after screening.

Useful W&B workspace panels:

| Question | Plot | X axis | Y axis |
|---|---|---|---|
| Which settings improve the objective? | Scatter | `config.lr0` (repeat for each factor) | `summary.J` |
| What does training convergence look like? | Line | `epoch` | `fold_0/mAP50-95` through `fold_4/mAP50-95` |
| Are folds consistent? | Scatter | `summary.fold_0_score` | `summary.fold_1_score` |
| Does a PB factor have a directional effect? | Scatter | `config.<factor>` | `summary.J` |

Use `row_type` to distinguish factorial rows from centre points and filter by
the `pb-screening` group. The final factor effects and Lenth thresholds come
from `--pb-analyse`, not from fitting a visual trend to one scatter plot.

## What lands here

Generated directly in this directory:

| File | What it is |
|---|---|
| `design.json` / `design.csv` | The 32 coded rows and the actual hyperparameter values each one trains at. |
| `runs/run_NN.json` | Per row: the configuration, all five fold scores, J, epoch curves, wall time. |
| `effects.csv` / `effects.json` | Main-effect contrasts, Lenth PSE, ME and SME margins, curvature test. |
| `effects_halfnormal.png` | Half-normal effect plot, with the ME and SME lines drawn. |
| `active_factors.yaml` | The emitted `include:` list stage 2 searches over. |

## Caveats that apply to whatever lands here

- A PB contrast is not model accuracy. It is the difference J makes between one
  factor's two bounds, averaged over every other factor's settings.
- "Inactive" means below this design's resolution (the reported Lenth ME), not
  proof of zero effect.
- Main effects are aliased with two-factor interactions. The four centre points
  detect curvature but cannot say which interaction produced it.
- The test split is not opened at this stage, or the next one.
