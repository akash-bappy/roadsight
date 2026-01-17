import os
import sys

# Set environment variables BEFORE importing torch
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['TORCH_USE_CUDA_DSA'] = '1' 
os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import gc
import torch
import wandb
from ultralytics import YOLO
import yaml
import time
import subprocess

path = os.path.dirname(os.path.abspath(__file__))

# Load sweep configuration
with open(os.path.join(path, 'tune.yaml'), 'r') as f:
    sweep_config = yaml.safe_load(f)

yolo_model = 'yolo11s'  # Using s variant as in train.py
opt_method = sweep_config['method']
project_name = 'yolo11s-sweep-rtx2080-' + opt_method
number_of_trials = 50  # Number of trials for the sweep
number_of_epochs = 30  # Number of epochs for tuning
patience = 10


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
        model = YOLO(os.path.join(path, f"{yolo_model}.pt"))
        results = model.train(
            data=os.path.join(path, "data/data.yaml"),
            epochs=number_of_epochs,  # Reduced for tuning
            patience=patience,
            close_mosaic=config.close_mosaic,
            amp=False,  # Disable mixed precision for stability
            workers=1,  # Single worker to avoid race conditions

            optimizer=config.optimizer,
            batch=config.batch,
            imgsz=640,
            project=save_dir,
            name=run_name,
            save=True,
            verbose=True,
            resume=False,

            # Regularization
            dropout=config.dropout,
            weight_decay=config.weight_decay,

            # Learning rate optimization
            lrf=config.lrf,
            warmup_epochs=config.warmup_epochs,
            warmup_momentum=config.warmup_momentum,

            # # Class balancing
            # cls=config.cls,
            # box=config.box,
            # dfl=config.dfl,

            # Augmentation (disabled) - Color & Photometric
            # hsv_h=config.hsv_h,
            # hsv_s=config.hsv_s,
            # hsv_v=config.hsv_v,

            # Augmentation (disabled) - Geometric
            # degrees=config.degrees,
            # translate=config.translate,
            # scale=config.scale,
            # shear=config.shear,
            # perspective=config.perspective,
            # flipud=config.flipud,
            # fliplr=config.fliplr,

            # Augmentation (disabled) - Composition
            # mosaic=config.mosaic,
            # mixup=config.mixup,
            # copy_paste=config.copy_paste,
            # erasing=config.erasing,
        )

        # Clear memory after training
        del model
        del results
        clear_gpu_memory()
        
        # Finish the WandB run to register it with the sweep
        wandb.finish()

    except Exception as e:
        print(f"Error during training: {e}")
        clear_gpu_memory()
        wandb.finish()  # Ensure run is finished even on error
        raise

def create_summary_run(project_name, sweep_id, entity, trial_duration, number_of_trials, 
                       number_of_epochs, patience, opt_method, yolo_model,
                       best_run_id=None, best_run_name=None, best_metric_score=None, best_config=None):
    """Create a standalone summary run for the sweep results"""
    import wandb
    
    summary_name = f"tuning-summary-{sweep_id}"
    
    run = wandb.init(
        project=project_name,
        name=summary_name,
        group="sweep-summary",
        job_type="summary"
    )
    
    run.summary["tuning_duration_hr"] = trial_duration / 60
    run.summary["number_of_trials"] = number_of_trials
    run.summary["number_of_epochs"] = number_of_epochs
    run.summary["patience"] = patience
    run.summary["optimization_method"] = opt_method
    run.summary["model_variant"] = yolo_model
    run.summary["average_trial_duration_min"] = trial_duration / number_of_trials
    run.summary["sweep_id"] = sweep_id
    run.summary["sweep_url"] = f"https://wandb.ai/{entity}/{project_name}/sweeps/{sweep_id}"
    run.summary["runs_url"] = f"https://wandb.ai/{entity}/{project_name}/runs/{best_run_id}"
    
    if best_run_id:
        run.summary["best_run_id"] = best_run_id
        run.summary["best_run_name"] = best_run_name
        run.summary["best_metric_score"] = best_metric_score
    
    if best_config:
        run.summary["best_config"] = best_config
    
    run.finish()
    print(f"✓ Summary run created: {summary_name}")

if __name__ == "__main__":
    #  Set CUDA environment for stability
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

    # Explicitly finish any lingering wandb context from the sweep agent
    print("\nFinishing sweep...")
    try:
        wandb.finish()
    except:
        pass
    
    # Clear wandb environment variables to ensure clean state
    for key in list(os.environ.keys()):
        if key.startswith('WANDB_'):
            del os.environ[key]
    
    # Wait to ensure all sweep context is completely cleared
    time.sleep(3)

    # Fetch best run from sweep
    print("Fetching best run from sweep...")
    try:
        api = wandb.Api()
        entity = api.default_entity
        sweep_obj = api.sweep(f"{entity}/{project_name}/{sweep_id}")
        best_run = sweep_obj.best_run()
        print(f"Best run found: {best_run.name}")
        best_run_data = {
            'id': best_run.id,
            'name': best_run.name,
            'metric_score': best_run.summary.get(sweep_config['metric']['name']),
            'config': dict(best_run.config)
        }
    except Exception as e:
        print(f"Could not fetch best run: {e}")
        best_run_data = {}

    # Create summary in a completely separate Python process to avoid any context conflicts
    print("\nCreating summary run in separate process...")
    
    # Convert best_config to JSON string for passing to subprocess
    import json
    best_config_json = json.dumps(best_run_data.get('config', {})) if best_run_data.get('config') else '{}'
    
    # Build command to call the create_summary_run function
    cmd = [
        sys.executable, "-c",
        f"import json; from tune_wandb import create_summary_run; "
        f"create_summary_run("
        f"'{project_name}', '{sweep_id}', '{entity}', "
        f"{trial_duration}, {number_of_trials}, {number_of_epochs}, "
        f"{patience}, '{opt_method}', '{yolo_model}', "
        f"'{best_run_data.get('id', '')}', '{best_run_data.get('name', '')}', "
        f"{best_run_data.get('metric_score', 'None')}, "
        f"json.loads('{best_config_json}'))"
    ]
    
    result = subprocess.run(cmd, cwd=path, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(f"Error: {result.stderr}")
