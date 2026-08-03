import os

# Must precede the torch import: read once when the CUDA allocator initialises.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import gc
from pathlib import Path

import torch
import wandb
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent
MODEL = 'yolo26'
# VARIANTS = ['n', 's', 'm', 'l']
VARIANTS = ['n']  # l is too large for the RTX 2080 8GB VRAM
BATCH = 16
DEVICE = 0  # explicit: raises if CUDA is unavailable rather than silently using the CPU


def train(variant):
    name = f'{MODEL}{variant}'
    with wandb.init(project='RoadSight-rtx2080-base', name=f'{name}-training-{BATCH}'):
        model = YOLO(f'{name}.pt')
        model.info()
        model.train(
            data=ROOT_DIR / 'data/data.yaml',
            project=ROOT_DIR / 'run/baseline' / name,
            name=name,
            device=DEVICE,
            epochs=10,
            patience=5,
            close_mosaic=2,
            batch=BATCH,
        )
    # Hyperparameters beyond these defaults are searched in tune.yaml.
    del model
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == '__main__':
    for variant in VARIANTS:
        train(variant)
