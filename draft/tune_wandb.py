import os
import sys
import gc
import torch
import wandb
from ultralytics import YOLO
import yaml
import time

path = os.path.dirname(os.path.abspath(__file__))

# Load sweep configuration
with open(os.path.join(path, 'tune.yaml'), 'r') as f:
    sweep_config = yaml.safe_load(f)

yolo_model = 'yolo11s'  # Using s variant as in train.py
opt_method = sweep_config['method']
project_name = 'yolo11s-sweep-rtx2080-' + opt_method
number_of_trials = 3  # Number of trials for the sweep
number_of_epochs = 2  # Number of epochs for tuning
patience = 1
close_mosaic = 1


# Add CUDA error checking and memory management
def clear_gpu_memory():
    """Clear GPU memory and cache"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

def set_cuda_env():
    """Set CUDA environment variables for better debugging and stability"""
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    os.environ['TORCH_USE_CUDA_DSA'] = '1'
    os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
    os.environ['PYTHONUNBUFFERED'] = '1'
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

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
        model = YOLO(os.path.join(path, f"{yolo_model}.pt"))
        results = model.train(
            data=os.path.join(path, "data/data.yaml"),
            epochs=number_of_epochs,  # Reduced for tuning
            patience=patience,
            close_mosaic=close_mosaic,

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
            momentum=config.momentum,

            # Learning rate optimization
            lr0=config.lr0,
            lrf=config.lrf,
            warmup_epochs=config.warmup_epochs,
            warmup_momentum=config.warmup_momentum,

            # Class balancing
            cls=config.cls,
            box=config.box,
            dfl=config.dfl,

            # Augmentation
            mosaic=config.mosaic,
            mixup=config.mixup,
            erasing=config.erasing,
            degrees=config.degrees,
            shear=config.shear,
            scale=config.scale,
            translate=config.translate,
            copy_paste=config.copy_paste,
            hsv_h=config.hsv_h,
            hsv_s=config.hsv_s,
            hsv_v=config.hsv_v,
            perspective=config.perspective,
            flipud=config.flipud,
            fliplr=config.fliplr,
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
    set_cuda_env()

    # Limit memory fragmentation
    torch.cuda.empty_cache()

    # Create sweep
    sweep_id = wandb.sweep(sweep_config, project=project_name)

    # Start timing the sweep
    start_time = time.time()

    # Run sweep
    wandb.agent(sweep_id, function=train, count=number_of_trials)  # Run 10 trials

    # End timing and calculate total time
    end_time = time.time()
    trial_duration = round((end_time - start_time) / 60, 2)
    print(f"Trial Duration: {trial_duration:.2f} minutes")

    # Fetch best run from sweep
    try:
        api = wandb.Api()
        entity = api.default_entity
        sweep = api.sweep(f"{entity}/{project_name}/{sweep_id}")
        best_run = sweep.best_run()
        print(f"Best run found: {best_run.name}")
    except Exception as e:
        print(f"Could not fetch best run: {e}")
        best_run = None

    # Log total time to WandB
    with wandb.init(project=project_name, name="tuning-summary") as run:
        summary_data = {
            "tuning_duration_hr": trial_duration / 60,  
            "number_of_trials": number_of_trials,
            "number_of_epochs": number_of_epochs,
            "patience": patience,
            "close_mosaic": close_mosaic,
            "optimization_method": opt_method,
            "model_variant": yolo_model,
            "average_trial_duration_min": trial_duration / number_of_trials,
            "sweep_id": sweep_id
        }
        
        if best_run:
            summary_data.update({
                "best_run_id": best_run.id,
                "best_run_name": best_run.name,
                "best_metric_score": best_run.summary.get(sweep_config['metric']['name']),
                "best_config": best_run.config
            })

        run.log(summary_data)
