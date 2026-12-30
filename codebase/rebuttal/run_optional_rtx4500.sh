#!/usr/bin/env bash
# Optional runs (todo.md) on the RTX 4500 Ada: two streams, then a retry pass and the tables.
# Idempotent: re-running skips finished runs.   PY=/path/to/python bash rebuttal/run_optional_rtx4500.sh
set -u
PY=${PY:-python}
cd "$(dirname "$0")/.."
export WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export YOLO_CONFIG_DIR="$PWD/rebuttal/.ultralytics"
L=rebuttal/logs
$PY rebuttal/optional_rtx4500.py rtdetr > $L/optional_rtdetr.log 2>&1 &
$PY rebuttal/optional_rtx4500.py yolo > $L/optional_yolo.log 2>&1 &
wait
$PY rebuttal/optional_rtx4500.py > $L/optional_final.log 2>&1
echo "final exit $?" >> $L/optional_final.log
