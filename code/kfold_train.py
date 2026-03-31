import os
import torch
import wandb
from pathlib import Path
from ultralytics import YOLO

# Configuration
path = "/home/ubuntu/thesis-Intersection/yolo"
yolo_model = "yolo11"
variants = ["s"]  # Model variants to train
batch_size = 16
ksplit = 5

def clear_gpu_memory():
    """Clear GPU memory cache"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def train_kfold(variant, ds_yamls):
    """Train YOLO model on each k-fold split"""
    global path, yolo_model, batch_size, ksplit
    results = {}

    for k, dataset_yaml in enumerate(ds_yamls):
        try:
            clear_gpu_memory()

            model_name = f"{yolo_model}{variant}"
            run_name = f"{model_name}-fold-{k+1}"

            print(f"\n=== TRAINING FOLD {k+1}/{ksplit} ===")
            print(f"Model: {model_name}")
            print(f"Dataset: {dataset_yaml}")

            # Initialize WandB for training
            train_run = wandb.init(project="Road-Intersection-kfold", name=run_name)

            # Set save directory
            save_dir = Path(path) / 'run' / 'kfold'
            run_dir = save_dir / run_name

            # Load model
            model = YOLO(f"{model_name}.pt")
            model.info()

            results[k] = model.train(
                data=dataset_yaml,
                epochs=100,
                patience=15,
                close_mosaic=10,

                batch=batch_size,
                imgsz=640,
                project=run_dir.parent,
                name=run_name,
                save=True,
                verbose=True,
                resume=False,
                deterministic=False,

                # Regularization
                dropout=0.2,
                weight_decay=0.0005,

                # Learning rate
                lr0=0.01,
                lrf=0.01,

                # Class balancing
                cls=0.5,
                box=7.5,

                # Augmentation
                mosaic=0.7,
                mixup=0.15,
                erasing=0.4,
                degrees=10,
                shear=5,
                scale=0.2,
                translate=0.1,
                copy_paste=0.3,
            )

            train_run.finish()
            del model
            del results[k]
            clear_gpu_memory()

            print(f"Completed training fold {k+1}")

        except Exception as e:
            print(f"Error training fold {k+1}: {e}")
            if 'train_run' in locals():
                train_run.finish()
            clear_gpu_memory()
            raise

def load_kfold_splits():
    """Load existing k-fold split configurations"""
    dataset_path = Path(path) / 'data'
    save_path = dataset_path / "kfold"

    if not save_path.exists():
        raise FileNotFoundError(f"K-fold splits not found at {save_path}. Run data/kfold_create.py first.")

    ds_yamls = []
    for i in range(1, ksplit + 1):
        yaml_file = save_path / f"split_{i}" / f"split_{i}_dataset.yaml"
        if not yaml_file.exists():
            raise FileNotFoundError(f"Missing YAML file: {yaml_file}")
        ds_yamls.append(str(yaml_file))

    print(f"Loaded {len(ds_yamls)} fold configurations:")
    for yaml_file in ds_yamls:
        print(f"  - {yaml_file}")

    return ds_yamls

# Main execution
if __name__ == "__main__":
    # Set environment variables
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    os.environ['TORCH_USE_CUDA_DSA'] = '1'
    os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
    os.environ['PYTHONUNBUFFERED'] = '1'
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

    torch.cuda.empty_cache()

    # Load existing k-fold splits
    ds_yamls = load_kfold_splits()

    # Train on each fold for each variant
    for variant in variants:
        print(f"\n{'='*50}")
        print(f"TRAINING VARIANT: {variant}")
        print(f"{'='*50}")
        train_kfold(variant, ds_yamls)

    print("\nK-fold training completed for all variants!")