#!/usr/bin/env bash
# Batch 4 on the RTX 6000: R1.5 YOLO26 s-x AdamW with cache=false (the Table 3 setting) and a
# yolov8n cache=false reproduction check, one worker per GPU, then a protocol check and the
# per-run records into git. From codebase/:  PY=../.venv/bin/python bash rebuttal/run_table3cfg.sh
set -u
PY=${PY:-python}
export WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/.."
export YOLO_CONFIG_DIR="$PWD/rebuttal/.ultralytics"
L=rebuttal/logs; mkdir -p $L
for pass in train retry; do
  pids=()
  CUDA_VISIBLE_DEVICES=0 $PY rebuttal/control_train.py --stream table3cfg > $L/table3cfg_${pass}_gpu0.log 2>&1 & pids+=($!)
  CUDA_VISIBLE_DEVICES=1 $PY rebuttal/control_train.py --stream table3cfg --reverse > $L/table3cfg_${pass}_gpu1.log 2>&1 & pids+=($!)
  for p in "${pids[@]}"; do wait $p; echo "$pass worker $p exit $?"; done
done
$PY rebuttal/check_runs.py --stream table3cfg 2>&1 | tee $L/table3cfg_check.txt
for d in run/rebuttal-optim-c0/* run/rebuttal-repro/*; do
  n=$(basename $d); r=rebuttal/run_record/${d#run/}; mkdir -p $r
  cp $d/eval.json $d/$n/args.yaml $d/$n/results.csv $d/$n/verify.json $r/ 2>/dev/null
done
echo "done table3cfg"
