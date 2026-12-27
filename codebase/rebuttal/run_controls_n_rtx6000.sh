#!/usr/bin/env bash
# controls_n_rtx6000.py: one worker per GPU, one retry pass, then the summary. Re-running resumes.
# From codebase/:  PY=../.venv/bin/python setsid nohup bash rebuttal/run_controls_n_rtx6000.sh > rebuttal/logs/controls_n_driver.log 2>&1 &
set -u
PY=${PY:-python}
cd "$(dirname "$0")/.."
export WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True YOLO_CONFIG_DIR="$PWD/rebuttal/.ultralytics"
L=rebuttal/logs; S=rebuttal/controls_n_rtx6000.py
mkdir -p $L "$YOLO_CONFIG_DIR"
exec 9> $L/controls_n.lock; flock -n 9 || { echo "already running"; exit 1; }
[ -f run/recipe/yolo26n/yolo26n/weights/best.pt ] || { echo "Table 3 YOLO26n missing"; exit 2; }
nvidia-smi --query-gpu=name --format=csv,noheader
for pass in train retry; do
  CUDA_VISIBLE_DEVICES=0 $PY $S train > $L/controls_n_${pass}_gpu0.log 2>&1 & a=$!
  CUDA_VISIBLE_DEVICES=1 $PY $S train --reverse > $L/controls_n_${pass}_gpu1.log 2>&1 & b=$!
  wait $a; echo "$pass gpu0 exit $?"; wait $b; echo "$pass gpu1 exit $?"
done
CUDA_VISIBLE_DEVICES=0 $PY $S summary > $L/controls_n_summary.log 2>&1; echo "summary exit $?"
