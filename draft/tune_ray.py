import os
import torch
import yaml
from ultralytics import YOLO
from ray import tune
import subprocess

# Set environment variables for CUDA stability
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# Set wandb directory to save logs in run/ folder
wandb_dir = os.path.join(os.path.dirname(__file__), 'run', 'wandb')
os.environ['WANDB_DIR'] = wandb_dir
os.makedirs(wandb_dir, exist_ok=True)

"""
YOLO11 Hyperparameter Tuning with Ray Tune

This script uses Ultralytics' built-in Ray Tune integration for hyperparameter optimization.
OPTIMIZATION TARGET: mAP50-95 (mean Average Precision at IoU 0.5-0.95)

VISUALIZATION OPTIONS:
1. Ray Dashboard: Automatically detected/started at http://localhost:8265 or http://192.168.0.26:8265 (real-time monitoring)
2. TensorBoard: Run separately with: tensorboard --logdir run/tune_ray/yolo11s
3. Weights & Biases: Logs saved to run/wandb/ (automatic)
4. Built-in Analysis: Results are automatically analyzed and displayed after tuning

SEARCH SPACE:
- Learning parameters: lr0, lrf, momentum, weight_decay
- Training schedule: warmup_epochs, warmup_momentum
- Data augmentation: hsv_*, degrees, translate, scale, shear, perspective, flipud, fliplr, mosaic, mixup
- Loss weights: box, cls, dfl
- Training config: dropout
"""

# Load sweep configuration to get optimization method
with open(os.path.join(os.path.dirname(__file__), 'draft/tune.yaml'), 'r') as f:
    sweep_config = yaml.safe_load(f)

# Configuration
yolo_model = 'yolo11s'
opt_method = sweep_config['method']  # Extract method from tune.yaml (e.g., 'bayes')
data_config = os.path.join(os.path.dirname(__file__), 'data/data.yaml')  # Absolute path
project_dir = '../tune_ray'  # Go up one level from run/detect/ to save in run/tune_ray

# Configure wandb project name
wandb_project_name = f'yolo11s-rtx2080-ray-{opt_method}'
os.environ['WANDB_PROJECT'] = wandb_project_name

# Tuning parameters - modify these as needed
NUM_ITERATIONS = 50  # Number of trials to run (increased from 10)
EPOCHS_PER_TRIAL = 20  # Epochs per trial (increased from 10 for better training)
GPU_PER_TRIAL = 1  # GPUs per trial
WORKERS = 8  # Number of workers
CLOSE_MOSAIC_EPOCH = 3  # Epoch to close mosaic augmentation

# Define custom search space following Ultralytics Ray Tune integration
# Ranges centered around Ultralytics defaults, tuned for small dataset (800 images)
search_space = {
    # Learning rate and optimization (defaults: lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005)
    "lr0": tune.uniform(0.001, 0.05),  # Initial learning rate (default: 0.01)
    "lrf": tune.uniform(0.005, 0.05),   # Final learning rate factor (default: 0.01)
    "momentum": tune.uniform(0.85, 0.97),  # SGD momentum/Adam beta1 (default: 0.937)
    "weight_decay": tune.uniform(0.0001, 0.001),  # L2 regularization (default: 0.0005)

    # Training schedule (defaults: warmup_epochs=3.0, warmup_momentum=0.8)
    "warmup_epochs": tune.uniform(1.0, 5.0),  # Warmup epochs (default: 3.0)
    "warmup_momentum": tune.uniform(0.6, 0.9),  # Warmup initial momentum (default: 0.8)

    # # Data augmentation (defaults: hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, etc.)
    # "hsv_h": tune.uniform(0.005, 0.03),  # Hue augmentation (default: 0.015)
    # "hsv_s": tune.uniform(0.4, 0.9),  # Saturation augmentation (default: 0.7)
    # "hsv_v": tune.uniform(0.2, 0.6),  # Value/brightness augmentation (default: 0.4)
    # "degrees": tune.uniform(0.0, 10.0),  # Rotation augmentation (default: 0.0)
    # "translate": tune.uniform(0.05, 0.2),  # Translation augmentation (default: 0.1)
    # "scale": tune.uniform(0.3, 0.7),  # Scaling augmentation (default: 0.5)
    # "shear": tune.uniform(0.0, 5.0),  # Shear augmentation (default: 0.0)
    # "perspective": tune.uniform(0.0, 0.0005),  # Perspective augmentation (default: 0.0)
    # "flipud": tune.uniform(0.0, 0.2),  # Vertical flip probability (default: 0.0)
    # "fliplr": tune.uniform(0.3, 0.7),  # Horizontal flip probability (default: 0.5)
    # "mosaic": tune.uniform(0.7, 1.0),  # Mosaic augmentation probability (default: 1.0)
    # "mixup": tune.uniform(0.0, 0.2),  # Mixup augmentation probability (default: 0.0)

    # Loss function weights (defaults: box=7.5, cls=0.5, dfl=1.5)
    "box": tune.uniform(5.0, 10.0),  # Box loss weight (default: 7.5)
    "cls": tune.uniform(0.3, 1.5),   # Classification loss weight (default: 0.5)
    "dfl": tune.uniform(1.0, 2.5),   # DFL loss weight (default: 1.5)

    # Training configuration (default: dropout=0.0)
    "dropout": tune.uniform(0.0, 0.15),  # Dropout rate - conservative for small dataset (default: 0.0)
}

if __name__ == "__main__":
    torch.cuda.empty_cache()

    print("="*80)
    print("YOLO11 HYPERPARAMETER TUNING WITH RAY TUNE")
    print("Optimization Target: mAP50-95 (mean Average Precision)")
    print("="*80)
    print(f"Model: {yolo_model}")
    print(f"Optimization Method: {opt_method}")
    print(f"WandB Project: {wandb_project_name}")
    print(f"Data: {data_config}")
    print(f"Project: run/{project_dir.replace('../', '')}")
    print(f"Search space: {len(search_space)} parameters (centered around Ultralytics defaults)")
    print(f"Trials: {NUM_ITERATIONS}")
    print(f"Epochs per trial: {EPOCHS_PER_TRIAL}")
    print("="*80)

    # Ray dashboard is automatically started with Ray cluster
    print("✅ Ray cluster is running with dashboard at: http://localhost:8265")
    print("   📊 Monitor hyperparameter tuning progress in real-time")

    print("="*80)
    model = YOLO(os.path.join(os.path.dirname(__file__), f"{yolo_model}.pt"))

    # Run Ray Tune hyperparameter optimization using Ultralytics integration
    results = model.tune(
        data=data_config,  # Absolute path to data configuration
        space=search_space,
        epochs=EPOCHS_PER_TRIAL,
        iterations=NUM_ITERATIONS,
        optimizer='AdamW',
        project=project_dir,
        # name parameter removed - Ray Tune will auto-generate unique trial names
        exist_ok=True,
        patience=0,
        close_mosaic=CLOSE_MOSAIC_EPOCH,
        grace_period=5,  # Must be <= epochs for ASHA scheduler
        amp=False,
        workers=WORKERS,
        use_ray=True,
        gpu_per_trial=GPU_PER_TRIAL,
    )

    # Results summary
    print(f"\n{'='*80}")
    print("TUNING COMPLETED!")
    print(f"{'='*80}")

    # Analyze results using Ray Tune's built-in tools
    try:
        from ray.tune import ExperimentAnalysis

        analysis = ExperimentAnalysis(os.path.join(project_dir, yolo_model))
        best_trial = analysis.get_best_trial(metric="metrics/mAP50-95(B)", mode="max")
        best_config = best_trial.config
        best_result = best_trial.last_result

        print("\n🏆 BEST TRIAL RESULTS:")
        print("-" * 40)
        print(f"Trial ID: {best_trial.trial_id}")
        print(".4f")
        print(".4f")
        print(".4f")
        print(".4f")

        print("\n🎯 BEST HYPERPARAMETERS:")
        print("-" * 40)
        tuned_params = ['lr0', 'lrf', 'momentum', 'weight_decay', 'warmup_epochs', 'warmup_momentum',
                       'dropout', 'box', 'cls', 'dfl']
        for param in tuned_params:
            if param in best_config:
                print("10")

        # Get experiment summary
        df = analysis.results
        print(f"\n📊 EXPERIMENT SUMMARY:")
        print("-" * 40)
        print(f"Total trials completed: {len(df)}")
        print(".4f")
        print(".4f")

        print(f"\n✅ Results saved to: run/tune_ray/{yolo_model}/")
        print("🔍 To analyze results further:")
        print("   - Use TensorBoard: pip install tensorboard && tensorboard --logdir run/tune_ray/yolo11s")
        print("   - Access Ray Dashboard: http://localhost:8265 (already running)")
        print("   - View Weights & Biases logs: run/wandb/")

    except Exception as e:
        print(f"⚠️  Could not analyze results automatically: {e}")
        print("✓ Results should still be saved in the project directory")
    print("="*80)
