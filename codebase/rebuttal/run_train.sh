#!/usr/bin/env bash
# Batch 2 (R1.5 controls not available elsewhere): YOLO26 s/m/l/x AdamW and YOLO26n mosaic 0.
# Two GPU streams, a retry pass for anything that failed (e.g. OOM while sharing the card),
# then control_eval.py. Run from anywhere.
set -u
PY=${PY:-python}
export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/.."
export YOLO_CONFIG_DIR="$PWD/rebuttal/.ultralytics"
mkdir -p rebuttal/logs
$PY rebuttal/control_train.py --stream big   > rebuttal/logs/control_big.log 2>&1 &
A=$!
$PY rebuttal/control_train.py --stream small > rebuttal/logs/control_small.log 2>&1 &
B=$!
wait $A; echo "big exit $?"
wait $B; echo "small exit $?"
$PY rebuttal/control_train.py --stream all > rebuttal/logs/control_retry.log 2>&1; echo "retry exit $?"
$PY rebuttal/control_train.py --list
$PY rebuttal/control_eval.py > rebuttal/logs/control_eval.log 2>&1; echo "control_eval exit $?"
