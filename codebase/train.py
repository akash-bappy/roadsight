import os

# Must precede the torch import: read once when the CUDA allocator initialises.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import gc
from pathlib import Path

import torch
import wandb
from ultralytics import YOLO
from ultralytics.utils import LOGGER

ROOT_DIR = Path(__file__).resolve().parent
MODEL = 'yolo26'
# VARIANTS = ['n', 's', 'm', 'l']
VARIANTS = ['n']  # l is too large for the RTX 2080 8GB VRAM
BATCH = 16
DEVICE = 0  # explicit: raises if CUDA is unavailable rather than silently using the CPU

# Callbacks registered on the model land ahead of Ultralytics' own W&B integration, which is
# only attached later in BaseTrainer.__init__ via add_integration_callbacks(). Running first is
# what lets these log on the step the integration is about to commit, instead of behind it.

# Ultralytics prints these per class but only ever sends the 'all' row to W&B.
_PER_CLASS_KEYS = {'Box-P': 'precision', 'Box-R': 'recall', 'Box-F1': 'F1',
                   'mAP50': 'mAP50', 'mAP50-95': 'mAP50-95'}


def _log_config(trainer):
    """Log the hyperparameters Ultralytics skips because we opened the run ourselves.

    Its on_pretrain_routine_start bails out on `if not wb.run`, taking config=vars(trainer.args)
    with it, so without this the run records no epochs, batch, lr, or augmentation settings.
    """
    args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(trainer.args).items()}
    wandb.run.config.update(args, allow_val_change=True)


def _log_per_class(trainer):
    """Log per-class metrics and validation speed, at the step the integration is on.

    final_eval() fires this event too (with trainer.epoch bumped), so the post-training
    validation of best.pt becomes the last point on every curve.
    """
    try:
        metrics = trainer.validator.metrics
        payload = {f'speed/{k}_ms': v for k, v in metrics.speed.items()}
        for row in metrics.summary():
            for src, dst in _PER_CLASS_KEYS.items():
                payload[f'per_class/{row["Class"]}/{dst}'] = float(row[src])
        wandb.run.log(payload, step=trainer.epoch + 1)
    except Exception as e:  # never let logging take down a training run
        LOGGER.warning(f'per-class W&B logging failed: {e}')


def _log_finals(trainer):
    """Log the end-of-run table and results.png before Ultralytics finishes the run.

    Its own on_train_end logs plots at step=trainer.epoch + 1, but final_eval() already
    committed a step beyond that, so those uploads are rejected as out-of-order. Omitting
    `step` here pins the payload to the live cursor instead.
    """
    try:
        rows = trainer.validator.metrics.summary()
        payload = {}
        if rows:
            columns = list(rows[0])
            payload['final/per_class'] = wandb.Table(
                columns=columns, data=[[r[c] for c in columns] for r in rows]
            )
        results = Path(trainer.save_dir) / 'results.png'  # written by plot_metrics() just above
        if results.exists():
            payload['results'] = wandb.Image(str(results))
        wandb.run.log(payload, commit=True)
    except Exception as e:
        LOGGER.warning(f'final W&B logging failed: {e}')


def train(variant):
    name = f'{MODEL}{variant}'
    with wandb.init(
        # Entity is left to wandb's default resolution: this account is a member of
        # 'akash-bappy-university-of-oulu' only. Runs before 2026-08-04 landed under the
        # 'UniOulu' team, where artifact creation was rejected server-side.
        project='RoadSight-rtx2080-base',
        name=f'{name}-training-{BATCH}',
        group=MODEL,
        job_type='baseline',
        tags=[MODEL, variant, f'batch{BATCH}'],
    ):
        model = YOLO(f'{name}.pt')
        model.info()
        model.add_callback('on_pretrain_routine_start', _log_config)
        model.add_callback('on_fit_epoch_end', _log_per_class)
        model.add_callback('on_train_end', _log_finals)
        model.train(
            data=ROOT_DIR / 'data/data.yaml',
            project=ROOT_DIR / 'run/baseline' / name,
            name=name,
            device=DEVICE,
            epochs=5,
            patience=2,
            close_mosaic=1,
            batch=BATCH,
        )
    # Hyperparameters beyond these defaults are searched in tune.yaml.
    del model
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == '__main__':
    for variant in VARIANTS:
        train(variant)
