#!/bin/bash
# Stage 3 on Roihu: replication of the TPE finalists at a second seed.
#
#   sbatch --array=0-4 roihu/stage3.sbatch                    # replicate (GPU)
#   sbatch --array=0 --export=ALL,STAGE3_ARGS="--verify \
#          --params run/tune-optuna/<study>/selected.yaml" roihu/stage3.sbatch
#
# WHY THIS IS NOT roihu/tune_optuna.sbatch
# ----------------------------------------
# That script wraps the driver in a respawn loop, because a SEARCH worker exits 0
# to mean "recycle me, there is more of the budget to spend". Stage 3 has a FIXED
# amount of work and exits 0 to mean "done". Reusing the search launcher here
# would therefore restart replicate() forever: every respawn finds each finalist
# already replicated, returns immediately, exits 0, and is started again -- an
# idle spin holding a GH200 until the 36 h walltime. At a 5-wide array that is
# 180 GPU-h, ~36,000 BU, for zero work. Hence: no loop, one invocation, exit.
#
# Modelled on roihu/pb_screen.sbatch, which is fixed-size for the same reason.
#
# WORK SPLITTING: replicate() shards the finalists round-robin over the array by
# SLURM_ARRAY_TASK_ID, so --array=0-4 gives one finalist per task. Each finalist
# is 5 fold-trains, ~30 min, ~100 BU; the whole array is ~500 BU. Re-running is
# safe and cheap -- a finalist whose replication/trial_XXXX.json already exists
# is skipped unless --force.

#SBATCH --account=project_2020497
#SBATCH --job-name=rs-stage3
#SBATCH --partition=gpumedium
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --array=0-4
#SBATCH --output=/scratch/project_2020497/tune-optuna/logs/stage3-%A_%a.out

set -uo pipefail

module load python-pytorch/2.10
cd "$HOME/roadsight/codebase" || exit 1

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

STUDY_ROOT=/scratch/project_2020497/tune-optuna
export WANDB_DIR="$STUDY_ROOT/wandb/stage3_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$WANDB_DIR"

echo "=== stage3 task $SLURM_ARRAY_TASK_ID on $(hostname) ==="
nvidia-smi -L
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

# ONE invocation. No loop -- see the header.
python3 tune/tune_optuna.py --worker "$SLURM_ARRAY_TASK_ID" \
        ${STAGE3_ARGS:---replicate}
rc=$?
echo "stage3 task $SLURM_ARRAY_TASK_ID exited rc=$rc"
exit $rc
