# RoadSight Training Code

This folder contains the model training, tuning, and evaluation scripts used for road intersection detection with Ultralytics YOLO.

## What Is In This Folder

- train.py: Baseline training for selected model variants.
- kfold_train.py: 5-fold cross-validation training.
- merge_kfold_results.py: Merges per-fold CSV metrics into one averaged CSV.
- tune_wandb.py: Hyperparameter sweep with Weights and Biases.
- tune.yaml: Sweep search space configuration.
- bench.py: Inference/export benchmark helper.
- requirements.txt: Python dependencies for these scripts.
- clear.sh: Utility cleanup script.
- run/: Output directory for experiment artifacts.

## Prerequisites

- Python 3.9+ recommended.
- NVIDIA GPU + CUDA for practical training speed.
- Dataset prepared in YOLO format under ../data.
- A W&B account for experiment tracking.

## Setup

From the code directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
wandb login
```

## Data Expectations

Training scripts expect a dataset YAML file at:

- ../data/data.yaml

For k-fold training, generated files should exist at:

- ../data/kfold/split_1/split_1_dataset.yaml
- ...
- ../data/kfold/split_5/split_5_dataset.yaml

If these are missing, run the split creation utilities in the data folder first.

## Baseline Training

Run:

```bash
python train.py
```

Notes:

- The script currently trains variants listed in variants (default is only s).
- It uses Ultralytics YOLO and logs to W&B project Road-Intersection-rtx2080.
- Main hyperparameters are set inside train.py (epochs, augmentation, lr, batch size).
- Outputs are written under run/baseline.

## K-Fold Cross Validation

Run:

```bash
python kfold_train.py
```

Then merge results:

```bash
python merge_kfold_results.py
```

Notes:

- kfold_train.py expects exactly 5 split YAML files.
- Training logs go to W&B project Road-Intersection-kfold.
- Per-fold outputs are saved under run/kfold.
- merge_kfold_results.py reads fold results.csv files and writes averaged metrics CSV.

## Hyperparameter Tuning (W&B Sweeps)

Run:

```bash
python tune_wandb.py
```

Notes:

- Sweep settings come from tune.yaml.
- The script creates a sweep and runs an agent for number_of_trials.
- It trains from a model config (yolo11s.yaml) and logs each run to W&B.
- Sweep outputs are saved under run/tune.

## Benchmarking

Run:

```bash
python bench.py
```

Notes:

- The default model is `run/baseline/yolo11s/yolo11s/weights/best.pt` and the
  default dataset is `data/data.yaml`; paths are resolved relative to `bench.py`.
- The board is auto-detected. By default, `bench.py` discovers every format in
  the installed Ultralytics version and runs FP32 plus every FP16/INT8 variation
  declared by that exporter.
- Every combination runs in an isolated child process so an exporter crash does
  not terminate the remaining study. Unsupported hardware combinations,
  missing dependencies, and failed exports remain visible in the result table.
- On Jetson, GPU-capable formats use CUDA and CPU-only formats fall back to CPU.
- Preview or restrict the complete matrix from the command line:

  ```bash
  python bench.py --target raspberry-pi --dry-run
  python bench.py --target jetson
  python bench.py --formats pytorch onnx ncnn engine --precisions all
  python bench.py --model run/baseline/yolo26n/yolo26n/weights/best.pt
  ```

- Each timestamped directory under `benchmark_results/` contains:
  `results.csv`, `results.json`, `report.md`, `metadata.json`, a complete
  `benchmark.log`, and one raw log per format/precision combination.

## Important Path Configuration

Several scripts include absolute paths from a specific machine (for example /home/ubuntu/...).

Before running on your environment, review and update path variables in:

- train.py
- kfold_train.py
- merge_kfold_results.py

Recommended approach:

- Replace hardcoded roots with dynamic paths based on __file__ where possible.
- Keep relative references to ../data and ./run for portability.

## Common Outputs

- Weights: best.pt and last.pt inside each run folder.
- Metrics: results.csv and validation metrics from Ultralytics.
- Visuals: confusion matrices, curves, and prediction samples in run subfolders.

## Troubleshooting

- Out-of-memory (CUDA): reduce batch size in train.py or kfold_train.py.
- Missing fold files: ensure ../data/kfold/split_i/split_i_dataset.yaml exists for i=1..5.
- W&B errors: run wandb login and verify network access.
- Slow first epoch: expected due to dataset/cache initialization.

## Suggested Workflow

1. Verify dataset structure and YAML files in ../data.
2. Run baseline training with train.py.
3. Run k-fold training for robustness.
4. Merge fold metrics with merge_kfold_results.py.
5. Run sweep tuning with tune_wandb.py if further optimization is needed.
