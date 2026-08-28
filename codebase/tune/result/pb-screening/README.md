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
drift onto different bounds. Cheap end-to-end check first:

    python tune/tune_optuna.py --pb-screen --smoke --epochs 10   # 2 rows, separate directory

## What lands here

Copied out of the screen directory (`run/tune-optuna/<pb.name>/`) once it has run:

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
