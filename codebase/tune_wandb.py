# clear terminal
import subprocess
subprocess.run('clear')

import wandb
from ultralytics import YOLO
from datetime import datetime
import sys
import os
import yaml
import time


# # Set environment variables BEFORE importing torch
# os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
# os.environ['TORCH_USE_CUDA_DSA'] = '1' 
# os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
# os.environ['PYTHONUNBUFFERED'] = '1'
# os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'




path = os.path.dirname(os.path.abspath(__file__))

# Load sweep configuration
try:
    with open(os.path.join(path, 'tune.yaml'), 'r') as f:
        sweep_config = yaml.safe_load(f)
except Exception as e:
    print(f"Error loading tune.yaml: {e}")
    sys.exit(1)

yolo_model = 'yolo11s'  # Using s variant as in train.py
opt_method = sweep_config['method']
project_name = 'yolo11s-sweep-rtx2080-' + opt_method
number_of_trials = 100  # Number of trials for the sweep
number_of_epochs = 100  # Number of epochs for tuning
patience = 10
close_mosaic = 10  # Epoch to close mosaic augmentation


def train():
    # Initialize a new wandb run
    wandb.init()


    # # Define metrics for validation to allow out-of-order logging
    # wandb.define_metric("metrics/mAP50-95(B)", step_metric="epoch")
    # wandb.define_metric("metrics/mAP50(B)", step_metric="epoch")
    # wandb.define_metric("metrics/precision(B)", step_metric="epoch")
    # wandb.define_metric("metrics/recall(B)", step_metric="epoch")
    # wandb.define_metric("final/fitness", step_metric="epoch")

    # Set save directory
    save_dir = os.path.join(path, 'run/tune')

    # Get hyperparameters from wandb config
    config = wandb.config

    run_name = f"{yolo_model}-tune-{wandb.run.name}"
    run_dir = os.path.join(save_dir, run_name)

    # Load the YOLO model
    model = YOLO(f'{yolo_model}.yaml')

    # Prepare training arguments
    train_args = {
        'data': 'data/data.yaml',
        'epochs': number_of_epochs,
        'batch': config.batch,
        'imgsz': 640,
        'patience': patience,
        'close_mosaic': close_mosaic,
        'lr0': config.lr0,
        'lrf': config.lrf,
        'momentum': config.momentum,
        'weight_decay': config.weight_decay,
        'optimizer': config.optimizer,
        'box': config.box,
        'cls': config.cls,
        'dfl': config.dfl,
        'dropout': config.dropout,
        'warmup_epochs': config.warmup_epochs,
        'warmup_momentum': config.warmup_momentum,
        'project': 'run/tune',
        'name': wandb.run.name,
        'exist_ok': True,
        'save': True,
    }

    # Train the model
    results = model.train(**train_args)

    # final_fitness = float(results.fitness)   # usually a tensor with shape (1,) or scalar-like
    # wandb.log({
    #         "final/fitness":     final_fitness,
    #         # "final/mAP50-95(B)": float(results.box.map),     # mAP@0.5:0.95
    #         # "final/mAP50(B)":    float(results.box.map50),   # mAP@0.5
    #         # "final/precision(B)": float(results.box.p),
    #         # "final/recall(B)":   float(results.box.r),
    #         # "epoch":             number_of_epochs,
    #     }, step=number_of_epochs)

    # print(f"Final fitness: {final_fitness}")

    # Optional: force flush / finish cleanly
    wandb.finish()   # ← recommended in sweeps

if __name__ == '__main__':
    os.environ["WANDB_SILENT"] = "true"

    # Initialize the sweep
    sweep_id = wandb.sweep(sweep_config, project=project_name)

    # Start the sweep agent
    wandb.agent(sweep_id, function=train, count=number_of_trials)