#!/bin/bash
# Push offline W&B runs from /scratch to wandb.ai. LOGIN NODE ONLY.
#
# Compute nodes have no outbound internet, so every trial writes an offline run
# directory and nothing uploads it. That step is manual, it is easy to forget, and
# forgetting is silent -- the search succeeds and the dashboard is simply missing.
# It bit this project once already: 24 of 39 runs sat unsynced on /scratch after a
# verification job, discovered only by querying the W&B API.
#
# Safe to re-run: already-synced directories are skipped.
#
#   bash roihu/wandb_sync.sh                     # default study root
#   bash roihu/wandb_sync.sh /path/to/wandb-root
set -euo pipefail
ROOT="${1:-/scratch/project_XXXXXXX/tune-optuna/wandb}"

command -v wandb >/dev/null || { echo "wandb not on PATH -- module load python-pytorch/2.10"; exit 1; }
wandb login --verify >/dev/null 2>&1 || { echo "not logged in -- run: wandb login"; exit 1; }

mapfile -t DIRS < <(find "$ROOT" -maxdepth 3 -type d -name 'offline-run-*' 2>/dev/null)
echo "found ${#DIRS[@]} offline run(s) under $ROOT"
[ "${#DIRS[@]}" -eq 0 ] && exit 0

# Batched: one wandb invocation per 40 runs keeps the arg list sane on a long search.
printf '%s\n' "${DIRS[@]}" | xargs -n 40 wandb sync

echo
echo "done. Verify against the API rather than trusting the exit code:"
echo "  python3 -c \"import wandb;a=wandb.Api();print(len(list(a.runs(f'{a.default_entity}/RoadSight-optuna-yolo11s'))),'runs')\""
