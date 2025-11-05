import os
import sys
import gc
import torch
import wandb
from ultralytics import YOLO
import yaml

# Load sweep configuration
with open('tune.yaml', 'r') as f:
    sweep_config = yaml.safe_load(f)

path = '/home/ubuntu/thesis-Intersection/yolo'
yolo_model = 'yolo11s'  # Using s variant as in train.py

# Add CUDA error checking and memory management
def clear_gpu_memory():
    """Clear GPU memory and cache"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

def train():
    # Initialize WandB run
    wandb.init()

    # Get hyperparameters from WandB
    config = wandb.config

    try:
        # Clear GPU memory before starting
        clear_gpu_memory()

        # Set save directory
        save_dir = os.path.join(path, 'run/tune')
        run_name = f"{yolo_model}-tune-{wandb.run.name}"
        run_dir = os.path.join(save_dir, run_name)

        # Load model and train with swept parameters
        model = YOLO(f"{yolo_model}.pt")
        results = model.train(
            data=os.path.join(path, "data/data.yaml"),
            epochs=50,  # Reduced for tuning
            patience=10,
            close_mosaic=10,

            batch=config.batch,
            imgsz=640,
            project=run_dir,
            name=run_name,
            save=True,
            verbose=True,
            resume=False,

            # Regularization
            dropout=config.dropout,
            weight_decay=config.weight_decay,

            # Learning rate optimization
            lr0=config.lr0,
            lrf=config.lrf,

            # Class balancing
            cls=config.cls,
            box=config.box,

            # Augmentation
            mosaic=config.mosaic,
            mixup=config.mixup,
            erasing=config.erasing,
            degrees=config.degrees,
            shear=config.shear,
            scale=config.scale,
            translate=config.translate,
            copy_paste=config.copy_paste,
        )

        # Clear memory after training
        del model
        del results
        clear_gpu_memory()

    except Exception as e:
        print(f"Error during training: {e}")
        clear_gpu_memory()
        raise

if __name__ == "__main__":
    # Set environment variables for better CUDA debugging and stability
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    os.environ['TORCH_USE_CUDA_DSA'] = '1'
    os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
    os.environ['PYTHONUNBUFFERED'] = '1'

    # Limit memory fragmentation
    torch.cuda.empty_cache()

    # Create sweep
    sweep_id = wandb.sweep(sweep_config, project="Road-Intersection-rtx2080")

    # Run sweep
    wandb.agent(sweep_id, function=train, count=20)  # Run 20 trials
