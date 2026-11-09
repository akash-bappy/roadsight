#!/usr/bin/env bash
# Two GPU streams for the rebuttal experiments. Run from codebase/.
#   stream A: LOSO, 3 seasons x 3 seeds, scored on plain / matched / strict  (R1.3, R1.4)
#   stream B: optimiser control, YOLO26n MuSGD vs AdamW x 2 seeds            (R1.5)
set -u
PY=${PY:-python}
export WANDB_MODE=disabled
cd "$(dirname "$0")/.."
# private Ultralytics settings: the global file points weights_dir at another project
export YOLO_CONFIG_DIR="$PWD/rebuttal/.ultralytics"
( cd loso && $PY loso_train.py --config ../rebuttal/loso_rebuttal.yaml ) > rebuttal/logs/loso.log 2>&1 &
A=$!
$PY rebuttal/optim_control.py > rebuttal/logs/optim.log 2>&1 &
B=$!
wait $B; echo "optim exit $?"
wait $A; echo "loso exit $?"
