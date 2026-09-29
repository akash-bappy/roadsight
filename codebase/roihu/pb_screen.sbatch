#!/bin/bash
# Stage 1: the Plackett-Burman screen on Roihu. One array task = one GH200 = one
# design row = five fold-trains. See tune/todo.md §1 before submitting.
#
#   python3 tune/tune_optuna.py --pb-design      # FIRST, on the login node
#   sbatch roihu/pb_screen.sbatch                # the screen itself
#   python3 tune/tune_optuna.py --pb-analyse     # after, on the login node
#
#   sbatch -p gputest -t 00:15:00 --array=0-1 \
#          --export=ALL,PB_ARGS="--smoke --epochs 10" \
#          roihu/pb_screen.sbatch                # calibration, ~10 BU
#
# HOW THIS DIFFERS FROM tune_optuna.sbatch, and why it is a second file:
#
#   1. FIXED SIZE. The array width is the design, not a parallelism knob. 32 rows
#      means --array=0-31; each task claims the rows where row_index % 32 == its
#      task id, i.e. exactly one. Changing the width does not change the design,
#      only how many rows each task takes -- but it must stay a divisor-friendly
#      number or some tasks idle while others run several rows in series.
#   2. NO RESPAWN LOOP. There is no global budget to race for and no journal to
#      rejoin: a row either has a result JSON or it does not. Rerunning the same
#      sbatch is the resume mechanism -- completed rows are skipped.
#   3. NO PRUNING, at all. Every row trains all five folds. An effect estimate is
#      a contrast over ALL 28 factorial rows; dropping incomplete ones destroys
#      the balance and biases every OTHER factor's estimate too, not just the
#      pruned row's. This is why the screen cannot be made cheaper by pruning.
#
# Cost: 32 rows x 5 folds = 160 fold-trains x 19.9 BU = ~3,200 BU. Fixed in
# advance -- unlike the search, it cannot overrun.

#SBATCH --account=project_XXXXXXX
#SBATCH --job-name=rs-pb
#SBATCH --partition=gpumedium
# One row is 5 sequential fold-trains at ~6 min each (measured, batch 32), so
# ~30 min plus startup. 2 h is headroom for a slow node, not an expectation --
# and unused walltime is not billed.
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
# The per-GPU fair share of an rg* node: 288 CPU / 868 GB across 4 GPUs.
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
# 32 rows, at most 16 at once (gpumedium caps at MaxNodes=4 = 16 GH200s).
#SBATCH --array=0-31%16
#SBATCH --output=/scratch/project_XXXXXXX/tune-optuna/logs/pb-%A_%a.out

set -uo pipefail

module load python-pytorch/2.10
cd "$HOME/roadsight/codebase" || exit 1

# Read once when the CUDA allocator initialises, same as train.py:17.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

STUDY_ROOT=/scratch/project_XXXXXXX/tune-optuna
export WANDB_DIR="$STUDY_ROOT/wandb/pb_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$WANDB_DIR"

echo "=== PB row task $SLURM_ARRAY_TASK_ID on $(hostname) ==="
nvidia-smi -L
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

# design.json is written by the FIRST task to look for it, and every task builds
# an identical matrix, so a race here is harmless. Running --pb-design on the
# login node first is still the habit worth keeping: it is the last chance to
# read the design before paying for it.
python3 tune/tune_optuna.py --pb-screen --worker "$SLURM_ARRAY_TASK_ID" ${PB_ARGS:-}
rc=$?
case $rc in
    0) echo "task $SLURM_ARRAY_TASK_ID: rows done" ;;
    3) echo "task $SLURM_ARRAY_TASK_ID: design complete -- run --pb-analyse" ;;
    *) echo "task $SLURM_ARRAY_TASK_ID: FAILED rc=$rc -- its rows are MISSING and the"
       echo "  design cannot be analysed until they are rerun:"
       echo "  python3 tune/tune_optuna.py --pb-screen --run <rows>"
       exit $rc ;;
esac
