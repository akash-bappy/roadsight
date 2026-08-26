#!/bin/bash
# Distributed Optuna search on Roihu. One array task = one GH200 = one search
# worker; all workers join ONE study over a shared journal file, so the array
# width IS the search parallelism. See roihu/optuna_search.md before submitting.
#
#   sbatch roihu/tune_optuna.sbatch            # the real search
#
#   sbatch -p gputest -t 00:15:00 --array=0-1 \
#          --export=ALL,OPTUNA_ARGS="--smoke" \
#          roihu/tune_optuna.sbatch            # calibration, ~10 BU
#
# The calibration form works because sbatch CLI flags override #SBATCH
# directives, so there is one launcher rather than two that can drift.
#
# Submit from codebase/ (the script cd's there itself, but the relative paths in
# the examples above assume it).

#SBATCH --account=project_2020497
#SBATCH --job-name=rs-optuna
#SBATCH --partition=gpumedium
#SBATCH --time=36:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
# 288 CPU and 868 GB across 4 GPUs on an rg* node, so one GPU's fair share is 72
# CPU / ~217 GB. Asking for the share rather than the node keeps three other jobs
# schedulable beside this one; gpumedium is OverSubscribe=NO but not exclusive.
# No --mem: Roihu assigns the per-GPU share (217086M) and overrides anything
# smaller anyway, so requesting it only produces a confusing override warning.
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
# %16 throttle: gpumedium caps at MaxNodes=4, i.e. 16 GH200s. Raising the array
# width past that just queues.
#SBATCH --array=0-15%16
#SBATCH --output=/scratch/project_2020497/tune-optuna/logs/optuna-%A_%a.out

set -uo pipefail   # NOT -e: the respawn loop inspects exit codes deliberately

module load python-pytorch/2.10
cd "$HOME/roadsight/codebase" || exit 1

# Read once when the CUDA allocator initialises, same as train.py:17.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Per-worker W&B staging. A shared .wandb directory under 16 concurrent writers
# on Lustre is a contention problem, and offline runs are just directories -- one
# per worker costs nothing and keeps `wandb sync` able to walk them independently.
STUDY_ROOT=/scratch/project_2020497/tune-optuna
export WANDB_DIR="$STUDY_ROOT/wandb/worker_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$WANDB_DIR"

# De-lockstep the create_study wave. Every task in an array starts within the same
# second, and while tune_optuna.py retries with jitter and Optuna deduplicates
# CREATE_STUDY on replay, not colliding at all is cheaper than recovering.
sleep $(( SLURM_ARRAY_TASK_ID % 16 ))

echo "=== worker $SLURM_ARRAY_TASK_ID on $(hostname) ==="
nvidia-smi -L
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

# Respawn loop. Ultralytics accumulates module-level state across YOLO()
# instantiations (plot caches, LOGGER handlers), and a fresh interpreter every
# `worker.trials_per_process` trials is the only reliable bound on it.
#
# Exit codes, from tune_optuna.py: 3 = no more work to start (global budget met,
# or inside the walltime safety margin); 0 = recycled, run me again; anything
# else = a real failure, so stop rather than crash-loop for 36 hours.
while true; do
    python3 tune/tune_optuna.py --worker "$SLURM_ARRAY_TASK_ID" ${OPTUNA_ARGS:-}
    rc=$?
    case $rc in
        3) echo "worker $SLURM_ARRAY_TASK_ID: nothing left to start, exiting"; break ;;
        0) echo "worker $SLURM_ARRAY_TASK_ID: process recycled, respawning" ;;
        *) echo "worker $SLURM_ARRAY_TASK_ID: FAILED rc=$rc, not respawning"; exit $rc ;;
    esac
done
