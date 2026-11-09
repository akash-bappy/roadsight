#!/usr/bin/env bash
# Rebuttal trainings on the RTX 6000 Ada workstation that trained Table 3 (README: batch 3).
#   1. preflight: GPU, package versions and dataset/config hashes must match the paper setup
#   2. 12 runs, one at a time: the 8 Table 3 Pareto-front configurations (R1.2) and
#      YOLO26 s/m/l/x with AdamW (R1.5), then a retry pass for anything that failed
#   3. check_runs.py (protocol kept, no divergence), front_located.py, control_eval.py
#   4. copies each run's small records into rebuttal/run_record/ (tracked in git; weights stay in run/)
# Idempotent: re-running skips finished runs. FORCE=1 continues past a failed preflight.
#   PY=/path/to/python bash rebuttal/run_rtx6000.sh
set -u
PY=${PY:-python}
export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/.."                                   # codebase/
export YOLO_CONFIG_DIR="$PWD/rebuttal/.ultralytics"
mkdir -p rebuttal/logs "$YOLO_CONFIG_DIR"
L=rebuttal/logs
ENV=$L/env_rtx6000.txt

# ---- 1. preflight ----------------------------------------------------------------------------
bad=0
{
  date -Is
  hostname
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  $PY -c "import sys,torch,ultralytics,numpy,scipy;print('python',sys.version.split()[0]);print('torch',torch.__version__,'cuda',torch.version.cuda,'cudnn',torch.backends.cudnn.version());print('ultralytics',ultralytics.__version__);print('numpy',numpy.__version__,'scipy',scipy.__version__)"
  git -C .. rev-parse HEAD 2>/dev/null | sed 's/^/commit /'
  sha256sum *.pt 2>/dev/null    # COCO-pretrained starts; missing ones are downloaded by Ultralytics
} > $ENV 2>&1
cat $ENV
grep -q "RTX 6000 Ada" $ENV            || { echo "PREFLIGHT: GPU is not an RTX 6000 Ada"; bad=1; }
grep -q "^ultralytics 8.4.131$" $ENV   || { echo "PREFLIGHT: need ultralytics 8.4.131"; bad=1; }
grep -q "^torch 2.13.0" $ENV           || { echo "PREFLIGHT: need torch 2.13.0 (the Table 3 environment)"; bad=1; }
# hashes on branch rebuttal / commit d313d91 (dataset and training config as accepted)
sha256sum -c --quiet - <<'EOF' || { echo "PREFLIGHT: dataset/config differs from d313d91"; bad=1; }
803f396ad799ff612f14692b348e25120755a6a9febc241c8a1c9db0cbd80c36  train/train.yaml
76d2cb4f2f0e3aad2394a7d43e2c43896ce6f62e5b438d5699ec03215d1659ce  train/train.py
f86ef9cbb45162e15ea25a29545365eb614de8898325bf5e58eeb213c29f4cd9  data/metadata.json
1c202e9b9b3831f0e58cd9162089934ed2a27d026a46f337ef4e130da5301235  data/data.yaml
983f9eeb51c4bbf928f9aefaa1d98f9f7b464752103dc096841b6f496bdb58a1  result/baseline/baseline_results.json
EOF
for s in train:977 valid:210 test:229; do
  n=$(ls data/${s%:*}/images/*.jpg | wc -l)   # .npy disk-cache files sit beside the jpgs
  [ "$n" = "${s#*:}" ] || { echo "PREFLIGHT: data/${s%:*} has $n images, want ${s#*:}"; bad=1; }
done
if [ $bad = 1 ] && [ "${FORCE:-0}" != 1 ]; then echo "preflight failed; fix it or run with FORCE=1"; exit 2; fi
echo "preflight bad=$bad" >> $ENV

# ---- 2. train, one run at a time, then one retry pass ------------------------------------------
# one worker per GPU over the same job list (claimed by flock); CUDA_VISIBLE_DEVICES keeps
# device 0 in every args.yaml. GPUS=0 runs a single worker as before.
GPUS=${GPUS:-0,1}
for pass in train retry; do
  i=0; pids=()
  for g in ${GPUS//,/ }; do
    rev=""; [ $i = 1 ] && rev=--reverse
    CUDA_VISIBLE_DEVICES=$g $PY rebuttal/control_train.py --stream rtx6000 $rev \
      > $L/rtx6000_${pass}_gpu$g.log 2>&1 &
    pids+=($!); i=$((i+1))
  done
  for p in "${pids[@]}"; do wait $p; echo "$pass worker $p exit $?"; done
done
$PY rebuttal/control_train.py --stream rtx6000 --list | tee $L/rtx6000_list.txt

# ---- 3. checks and scoring ---------------------------------------------------------------------
$PY rebuttal/check_runs.py --stream rtx6000 2>&1 | tee $L/rtx6000_check.txt
$PY rebuttal/front_located.py > $L/rtx6000_front_located.log 2>&1; echo "front_located exit $?"
$PY rebuttal/control_eval.py  > $L/rtx6000_control_eval.log 2>&1; echo "control_eval exit $?"
grep -A20 "^model " $L/rtx6000_front_located.log

# ---- 4. per-run records into git (run/ and *.pt are ignored; weights stay on this machine) -------
for d in run/rebuttal-front/* run/rebuttal-optim/yolo26?-adamw-s0; do
  n=$(basename $d); r=rebuttal/run_record/${d#run/}
  mkdir -p $r
  cp $d/eval.json $d/$n/args.yaml $d/$n/results.csv $d/$n/verify.json $r/ 2>/dev/null
done
echo "records: $PWD/rebuttal/run_record"
