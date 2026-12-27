#!/usr/bin/env bash
# optional_rtx6000.py: one worker per GPU, one retry pass, then the summary. Re-running resumes.
# From codebase/:  PY=../.venv/bin/python setsid nohup bash rebuttal/run_optional_rtx6000.sh > rebuttal/logs/optional6000_driver.log 2>&1 &
set -u
PY=${PY:-python}
cd "$(dirname "$0")/.."
export WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True YOLO_CONFIG_DIR="$PWD/rebuttal/.ultralytics"
L=rebuttal/logs; S=rebuttal/optional_rtx6000.py
mkdir -p $L "$YOLO_CONFIG_DIR"
exec 9> $L/optional6000.lock; flock -n 9 || { echo "already running"; exit 1; }
$PY $S check || exit 2
for pass in train retry; do
  CUDA_VISIBLE_DEVICES=0 $PY $S loso > $L/optional6000_${pass}_gpu0.log 2>&1 & a=$!
  CUDA_VISIBLE_DEVICES=1 $PY $S rest > $L/optional6000_${pass}_gpu1.log 2>&1 & b=$!
  wait $a; echo "$pass loso exit $?"; wait $b; echo "$pass rest exit $?"
done
CUDA_VISIBLE_DEVICES=0 $PY $S summary > $L/optional6000_summary.log 2>&1; echo "summary exit $?"
