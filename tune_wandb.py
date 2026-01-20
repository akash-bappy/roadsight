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
from datetime import datetime

path = os.path.dirname(os.path.abspath(__file__))

# Load sweep configuration
with open(os.path.join(path, 'tune.yaml'), 'r') as f:
    sweep_config = yaml.safe_load(f)

yolo_model = 'yolo11s'  # Using s variant as in train.py
opt_method = sweep_config['method']
project_name = 'yolo11s-sweep-rtx2080-' + opt_method
number_of_trials = 200  # Number of trials for the sweep
number_of_epochs = 100  # Number of epochs for tuning
patience = 10
close_mosaic = 10  # Epoch to close mosaic augmentation


# Add CUDA error checking and memory management
def get_gpu_memory_info():
    """Get detailed GPU memory information"""
    if not torch.cuda.is_available():
        return "CUDA not available"
    
    device = torch.cuda.current_device()
    total = torch.cuda.get_device_properties(device).total_memory / 1024**3  # GB
    reserved = torch.cuda.memory_reserved(device) / 1024**3
    allocated = torch.cuda.memory_allocated(device) / 1024**3
    free = total - allocated
    
    return {
        'device': device,
        'total_gb': round(total, 2),
        'allocated_gb': round(allocated, 2),
        'reserved_gb': round(reserved, 2),
        'free_gb': round(free, 2),
        'utilization_pct': round((allocated / total) * 100, 2)
    }

def clear_gpu_memory():
    """Clear GPU memory and cache"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        time.sleep(1)  # Give GPU time to release memory

def train():
    # Initialize WandB run
    wandb.init()

    # Get hyperparameters from WandB
    config = wandb.config
    
    # Store run reference AND name before it can become None
    # This is critical because wandb.run becomes None after training
    current_run = wandb.run
    run_name = current_run.name if current_run else "unknown"
    
    print(f"\n{'='*60}")
    print(f"[DEBUG-INIT] WandB run initialized: {run_name}")
    print(f"[DEBUG-INIT] current_run id: {current_run.id if current_run else 'None'}")
    print(f"[DEBUG-INIT] wandb.run id: {wandb.run.id if wandb.run else 'None'}")
    print(f"[DEBUG-INIT] Run finished: {getattr(current_run, 'finished', 'N/A')}")
    print(f"{'='*60}\n")
    
    # Track the BEST mAP50-95 across all epochs (not just last epoch)
    best_metric = {'value': 0.0, 'epoch': 0, 'logged_count': 0}
    
    # Callback to track the BEST metric during training
    def on_val_end_callback(validator):
        """Track the BEST mAP50-95 and log to WandB immediately while run is active"""
        print(f"\n[DEBUG-CALLBACK] === Callback triggered ===")
        print(f"[DEBUG-CALLBACK] Has validator: {validator is not None}")
        print(f"[DEBUG-CALLBACK] Has metrics attr: {hasattr(validator, 'metrics')}")
        
        try:
            if hasattr(validator, 'metrics') and validator.metrics:
                print(f"[DEBUG-CALLBACK] Metrics object exists: {validator.metrics is not None}")
                print(f"[DEBUG-CALLBACK] Has results_dict: {hasattr(validator.metrics, 'results_dict')}")
                
                if hasattr(validator.metrics, 'results_dict'):
                    results_dict = validator.metrics.results_dict
                    print(f"[DEBUG-CALLBACK] results_dict keys: {list(results_dict.keys()) if results_dict else 'None'}")
                    
                    if 'metrics/mAP50-95(B)' in results_dict:
                        current_map50_95 = results_dict['metrics/mAP50-95(B)']
                        print(f"[DEBUG-CALLBACK] Current mAP50-95: {current_map50_95:.5f}")
                        print(f"[DEBUG-CALLBACK] Best so far: {best_metric['value']:.5f}")
                        print(f"[DEBUG-CALLBACK] Is new best: {current_map50_95 > best_metric['value']}")
                        
                        # Update if this is a new best
                        if current_map50_95 > best_metric['value']:
                            best_metric['value'] = current_map50_95
                            # Get epoch from validator if available
                            if hasattr(validator, 'epoch'):
                                best_metric['epoch'] = validator.epoch
                            print(f"[DEBUG-CALLBACK] ✓ New best mAP50-95: {current_map50_95:.5f} (epoch {best_metric['epoch']})")
                            
                            # Log to WandB IMMEDIATELY while run is still active
                            print(f"[DEBUG-CALLBACK] current_run exists: {current_run is not None}")
                            print(f"[DEBUG-CALLBACK] wandb.run exists: {wandb.run is not None}")
                            print(f"[DEBUG-CALLBACK] current_run.finished: {getattr(current_run, 'finished', 'N/A')}")
                            print(f"[DEBUG-CALLBACK] wandb.run.finished: {getattr(wandb.run, 'finished', 'N/A') if wandb.run else 'N/A'}")
                            
                            if current_run:
                                # FIXED: Default should be False, not True! If attribute doesn't exist, run is likely still active
                                is_finished = getattr(current_run, 'finished', False)
                                print(f"[DEBUG-CALLBACK] Attempting to log... (finished={is_finished})")
                                
                                if not is_finished:
                                    try:
                                        print(f"[DEBUG-CALLBACK] Setting summary['sweep_metric'] = {current_map50_95}")
                                        current_run.summary['sweep_metric'] = current_map50_95
                                        current_run.summary['best_epoch'] = best_metric['epoch']
                                        best_metric['logged_count'] += 1
                                        print(f"[DEBUG-CALLBACK] ✓✓✓ SUCCESS! Logged sweep_metric: {current_map50_95:.5f} (count: {best_metric['logged_count']})")
                                    except Exception as log_err:
                                        print(f"[DEBUG-CALLBACK] ✗✗✗ FAILED to log: {log_err}")
                                        print(f"[DEBUG-CALLBACK] Error type: {type(log_err).__name__}")
                                else:
                                    print(f"[DEBUG-CALLBACK] ✗ Run is already finished, cannot log")
                            else:
                                print(f"[DEBUG-CALLBACK] ✗ current_run is None")
                    else:
                        print(f"[DEBUG-CALLBACK] ✗ 'metrics/mAP50-95(B)' not in results_dict")
                else:
                    print(f"[DEBUG-CALLBACK] ✗ No results_dict attribute")
            else:
                print(f"[DEBUG-CALLBACK] ✗ No metrics or validator")
        except Exception as e:
            print(f"[DEBUG-CALLBACK] ✗✗✗ Exception in callback: {e}")
            import traceback
            traceback.print_exc()
        
        print(f"[DEBUG-CALLBACK] === Callback completed ===")

    try:
        # Clear GPU memory before starting
        clear_gpu_memory()
        
        # Check GPU status and log to wandb
        gpu_info = get_gpu_memory_info()
        wandb.log({"gpu_free_gb_before": gpu_info.get('free_gb', 0)})
        
        # Check if we have enough free memory (at least 2GB)
        if isinstance(gpu_info, dict) and gpu_info.get('free_gb', 0) < 2.0:
            clear_gpu_memory()
            time.sleep(3)
            gpu_info = get_gpu_memory_info()

        # Set save directory
        save_dir = os.path.join(path, 'run/tune')
        save_run_name = f"{yolo_model}-tune-{run_name}"
        run_dir = os.path.join(save_dir, save_run_name)

        # Load model and train with swept parameters
        model = YOLO(os.path.join(path, f"{yolo_model}.pt"))
        
        # Add callback to capture metric after each validation
        print(f"\n[DEBUG-TRAIN] Registering on_val_end callback...")
        model.add_callback("on_val_end", on_val_end_callback)
        print(f"[DEBUG-TRAIN] Callback registered successfully\n")
        
        train_start_time = time.time()
        
        results = model.train(
            data=os.path.join(path, "data/data.yaml"),
            epochs=number_of_epochs,  # Reduced for tuning
            patience=patience,
            close_mosaic=close_mosaic,
            amp=True,  
            workers=8,  # Reduced workers to lower memory pressure
            cache=False,  # Don't cache to save memory

            optimizer=config.optimizer,
            batch=config.batch,
            imgsz=640,
            project=save_dir,
            name=save_run_name,
            save=True,
            verbose=False,
            resume=False,

            # Regularization
            dropout=config.dropout,
            weight_decay=config.weight_decay,

            # Learning rate optimization
            lr0=config.lr0,  # CRITICAL: Initial learning rate
            lrf=config.lrf,
            momentum=config.momentum,  # CRITICAL: Momentum for optimizer
            warmup_epochs=config.warmup_epochs,
            warmup_momentum=config.warmup_momentum,

            # Loss balancing - CRITICAL for mAP!
            cls=config.cls,
            box=config.box,
            dfl=config.dfl,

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

        train_duration = time.time() - train_start_time
        
        print(f"\n{'='*60}")
        print(f"[DEBUG-POST] Training completed!")
        print(f"[DEBUG-POST] Best mAP50-95 tracked: {best_metric['value']:.5f}")
        print(f"[DEBUG-POST] Best epoch: {best_metric['epoch']}")
        print(f"[DEBUG-POST] Times logged: {best_metric['logged_count']}")
        print(f"[DEBUG-POST] current_run exists: {current_run is not None}")
        print(f"[DEBUG-POST] wandb.run exists: {wandb.run is not None}")
        print(f"[DEBUG-POST] current_run.finished: {getattr(current_run, 'finished', 'N/A') if current_run else 'N/A'}")
        print(f"[DEBUG-POST] wandb.run.finished: {getattr(wandb.run, 'finished', 'N/A') if wandb.run else 'N/A'}")
        
        if current_run:
            try:
                current_summary = dict(current_run.summary)
                print(f"[DEBUG-POST] Current summary keys: {list(current_summary.keys())}")
                print(f"[DEBUG-POST] sweep_metric in summary: {'sweep_metric' in current_summary}")
                if 'sweep_metric' in current_summary:
                    print(f"[DEBUG-POST] sweep_metric value: {current_summary['sweep_metric']}")
            except Exception as e:
                print(f"[DEBUG-POST] Could not read summary: {e}")
        print(f"{'='*60}\n")
        
        # Best metric was already logged during training via callback
        best_map50_95 = best_metric['value']
        best_epoch = best_metric['epoch']
        
        print(f"\n✓ Training completed in {train_duration:.1f}s")
        print(f"  Best mAP50-95: {best_map50_95:.5f} (epoch {best_epoch})")
        print(f"  Logged to WandB: {best_metric['logged_count']} times\n")
        
        # Clear memory after training
        del model
        del results
        clear_gpu_memory()
        
        # Finish the WandB run to register it with the sweep
        wandb.finish()

    except Exception as e:
        error_type = type(e).__name__
        error_msg = str(e)
        print(f"ERROR in trial {run_name}: {error_type} - {error_msg}")
        
        # Check if it's a CUDA/memory error and log to summary if run is still active
        if wandb.run:
            if "cuda" in error_msg.lower() or "out of memory" in error_msg.lower():
                gpu_info = get_gpu_memory_info()
                wandb.run.summary.update({
                    "error_type": "CUDA_OOM",
                    "batch_size": config.batch,
                    "gpu_free_gb": gpu_info.get('free_gb', 0)
                })
            elif "nan" in error_msg.lower() or "inf" in error_msg.lower():
                wandb.run.summary.update({
                    "error_type": "NaN_Inf",
                    "optimizer": config.optimizer,
                    "lrf": config.lrf
                })
            else:
                wandb.run.summary.update({"error_type": error_type})
        
        clear_gpu_memory()
        wandb.finish(exit_code=1)  # Mark as failed
        
        # Don't re-raise to allow sweep to continue
        return

def create_summary_run(project_name, sweep_id, entity, trial_duration, number_of_trials, 
                       number_of_epochs, patience, close_mosaic, opt_method, yolo_model,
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
    run.summary["close_mosaic"] = close_mosaic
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
    
    print(f"Starting hyperparameter sweep: {project_name}")
    print(f"Model: {yolo_model}, Trials: {number_of_trials}, Epochs: {number_of_epochs}")

    # Create sweep
    sweep_id = wandb.sweep(sweep_config, project=project_name)
    print(f"Sweep ID: {sweep_id}")

    # Start timing the sweep
    start_time = time.time()

    # Wrapper to add delay between trials
    trial_count = [0]  # Use list to allow modification in nested function
    
    def train_with_delay():
        time.sleep(1)
        clear_gpu_memory()
        train()
    
    # Run sweep with delay wrapper
    wandb.agent(sweep_id, function=train_with_delay, count=number_of_trials)

    # End timing and calculate total time
    end_time = time.time()
    trial_duration = round((end_time - start_time) / 60, 2)
    
    print(f"\nSweep completed: {trial_count[0]} trials in {trial_duration:.2f} minutes")

    # Stop the sweep to prevent it from continuing to run
    try:
        api = wandb.Api()
        sweep = api.sweep(f"{api.default_entity}/{project_name}/{sweep_id}")
        sweep.stop()
        print(f"✓ Sweep {sweep_id} stopped successfully")
    except Exception as e:
        print(f"Warning: Could not stop sweep {sweep_id}: {e}")

    # Explicitly finish any lingering wandb context from the sweep agent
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
    try:
        api = wandb.Api()
        entity = api.default_entity
        sweep_obj = api.sweep(f"{entity}/{project_name}/{sweep_id}")
        best_run = sweep_obj.best_run()
        
        best_run_data = {
            'id': best_run.id,
            'name': best_run.name,
            'metric_score': best_run.summary.get(sweep_config['metric']['name']),
            'config': dict(best_run.config)
        }
        
        print(f"Best run: {best_run.name} (score: {best_run_data['metric_score']})")
    except Exception as e:
        print(f"Could not fetch best run: {e}")
        best_run_data = {}

    # Create summary in a completely separate Python process to avoid any context conflicts
    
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
    if result.stdout:
        print(result.stdout)
    if result.returncode != 0:
        print(f"Error creating summary: {result.stderr}")
    
    print("\nHyperparameter sweep completed!")
