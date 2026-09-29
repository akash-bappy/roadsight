#!/bin/bash
# The untuned yolo11s model-zoo recipe, needed as stage 3's baseline.
#
#   sbatch roihu/recipe_yolo11s.sbatch
#
# WHY: tune_optuna.py --verify compares the tuned model against
# untuned_reference(), which reads run/recipe/yolo11s/eval.json. That file does
# not exist on Roihu -- the model-zoo runs behind result/model_zoo_val.json were
# done on the other machine, and only their VAL numbers were carried over
# (yolo11s mAP50-95 0.43962). The paper's claim is about the TEST split, so the
# untuned test number has to be produced here.
#
# This trains ONE variant, not the whole yolo11 family. train/train.py selects by
# family from argv, so `train.py yolo11` would train n/s/m/l/x -- five models,
# hours, ~340 BU -- to get the one that is needed. Rather than mutate
# train/train.yaml's `variants` list (a tracked file, and a race against the
# scheduler reading it at job start), this calls train.train('yolo11', 's', cfg)
# directly: the same recipe, the same code path, one model.
#
# COST: 100 epochs at batch 16, measured ~5.48 s/epoch => ~9.3 min = ~31 BU.
# Writes run/recipe/yolo11s/{weights,eval.json} under $HOME (80 GB quota, 900 MB
# used, so the ~40 MB is fine).

#SBATCH --account=project_XXXXXXX
#SBATCH --job-name=rs-recipe-11s
#SBATCH --partition=gpumedium
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=/scratch/project_XXXXXXX/tune-optuna/logs/recipe-yolo11s-%j.out

set -uo pipefail

module load python-pytorch/2.10
cd "$HOME/roadsight/codebase" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DIR=/scratch/project_XXXXXXX/tune-optuna/wandb/recipe
mkdir -p "$WANDB_DIR"

echo "=== untuned yolo11s recipe on $(hostname) ==="
nvidia-smi -L

python3 - <<'PY'
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('rs_train', 'train/train.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)          # safe: everything else is under __main__

cfg = m.load_config()               # train/train.yaml, unmodified
print('recipe:', {k: v for k, v in cfg['common'].items()})
m.train('yolo11', 's', cfg)

p = Path(cfg['common']['project']) / 'yolo11s' / 'eval.json'
print(f'eval.json exists: {p.exists()}  ->  {p}')
if p.exists():
    print(p.read_text()[:800])
PY
rc=$?
echo "recipe yolo11s exited rc=$rc"
exit $rc
