#!/usr/bin/env bash
# Batch 3 (option 2): retrain the 8 Pareto-front configurations for a located-only Table 3 column.
# Two GPU streams, a retry pass, then front_located.py. Run from anywhere.
set -u
PY=${PY:-python}
export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/.."
export YOLO_CONFIG_DIR="$PWD/rebuttal/.ultralytics"
mkdir -p rebuttal/logs
$PY rebuttal/control_train.py --stream front_big   > rebuttal/logs/front_big.log 2>&1 &
A=$!
$PY rebuttal/control_train.py --stream front_small > rebuttal/logs/front_small.log 2>&1 &
B=$!
wait $A; echo "big exit $?"
wait $B; echo "small exit $?"
$PY rebuttal/control_train.py --stream front > rebuttal/logs/front_retry.log 2>&1; echo "retry exit $?"
$PY rebuttal/control_train.py --stream front --list
$PY rebuttal/front_located.py > rebuttal/logs/front_located.log 2>&1; echo "front_located exit $?"
