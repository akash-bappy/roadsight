import os

# Must precede the torch import: read once when the CUDA allocator initialises.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import gc
from pathlib import Path

import torch
import wandb
from ultralytics import RTDETR, YOLO
from ultralytics.utils import LOGGER

ROOT_DIR = Path(__file__).resolve().parent
# Per family: checkpoint stem template, the variants that ship pretrained, and the wrapper
# class carrying the right trainer. Ordered newest-first so the headline family lands early
# in an overnight sweep.
#
# RT-DETR breaks all three assumptions the YOLO families share: it hyphenates its stem, it
# ships only l/x (there is no rtdetr-n/s/m), and it needs RTDETRTrainer — YOLO() would load
# the weights but hand them DetectionTrainer, silently training a DETR with the wrong loss.
FAMILIES = {
    'yolo26': ('yolo26{v}', ['n', 's', 'm', 'l', 'x'], YOLO),
    'yolo11': ('yolo11{v}', ['n', 's', 'm', 'l', 'x'], YOLO),
    'yolov8': ('yolov8{v}', ['n', 's', 'm', 'l', 'x'], YOLO),
    'rtdetr': ('rtdetr-{v}', ['l', 'x'], RTDETR),
}
BATCH = 16
MIN_BATCH = 4  # below this an OOM is a broken environment, not a batch that needs shrinking
DEVICE = 0  # explicit: raises if CUDA is unavailable rather than silently using the CPU
EPOCHS = 100
PATIENT = 20  
CLOSE_MOSAIC = 10  

# Per-family departures from the shared recipe. Both are corrections that make the family
# trainable or on-recipe, not tuning; everything else is identical across all 17 runs.
#
# yolo26 — YOLO26 is designed around MuSGD, but `optimizer='auto'` only hands it out above
#   10k optimiser steps, and that count is post-accumulation:
#   ceil(974 / max(batch, nbs=64)) * 100 = 1600. So 'auto' silently picks AdamW(lr=0.001429)
#   and YOLO26 trains off-recipe, at any batch <= 64. Naming MuSGD also activates the 3x head
#   learning rate build_optimizer applies to `model.23.*cv3*` — both classification heads,
#   including the one2one branch YOLO26 actually predicts from.
#
# rtdetr — RTDETRDataset.build_transforms calls v8_transforms(..., stretch=True), which sets
#   RandomPerspective(size=None), so the 2x-imgsz mosaic canvas is never resized back down and
#   training silently runs at 1280 rather than 640. That is 4x the pixels: rtdetr-l then OOMs
#   on an 11GB card at every batch down to 2, and it would not be comparable with the YOLO
#   families even if it fit. Disabling mosaic restores 640 (measured: 6.65GB at batch 8) and
#   also avoids close_mosaic changing the training resolution 10 epochs from the end.
OVERRIDES = {
    'yolo26': {'optimizer': 'MuSGD'},
    'rtdetr': {'mosaic': 0.0},
}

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
        # _log_config ran at on_pretrain_routine_start, so config['batch'] is what we asked for.
        # Ultralytics may have halved it since (see train()), rewriting self.args.batch in place
        # without touching the run name, so record what actually trained.
        wandb.run.config.update({'batch_actual': trainer.batch_size}, allow_val_change=True)
        wandb.run.summary['batch_actual'] = trainer.batch_size
    except Exception as e:
        LOGGER.warning(f'final W&B logging failed: {e}')


def _log_one2many(model, name):
    """Re-validate an end-to-end model through its one2many head, for the NMS-free ablation.

    YOLO26 predicts from a one2one head trained at tal_topk=1 on detached features, so it
    carries far less positive signal per epoch than the topk=10 head v8/v11 predict from.
    Toggling Detect.end2end scores the same weights both ways, which separates 'YOLO26 is a
    weaker detector here' from 'YOLO26 pays for dropping NMS'. No-op on v8/v11.
    """
    head = model.model.model[-1]
    if not getattr(head, 'end2end', False):
        return
    try:
        head.end2end = False
        m = model.val(data=ROOT_DIR / 'data/data.yaml', device=DEVICE, plots=False, verbose=False,
                      project=ROOT_DIR / 'run/baseline' / name, name=f'{name}-one2many', exist_ok=True)
        wandb.run.log({'final/one2many/mAP50': m.box.map50, 'final/one2many/mAP50-95': m.box.map,
                       'final/one2many/precision': m.box.mp, 'final/one2many/recall': m.box.mr,
                       'final/one2many/postprocess_ms': m.speed['postprocess']}, commit=True)
    except Exception as e:
        LOGGER.warning(f'one2many ablation failed: {e}')
    finally:
        head.end2end = True  # restore, so anything reading this model back sees YOLO26 as shipped


def _release():
    """Drop whatever the last attempt left on the GPU so a retry starts from a clean allocator."""
    torch.cuda.empty_cache()
    gc.collect()


# Memory exhaustion does not reliably arrive as OutOfMemoryError. Once the allocator is
# starved, the failure surfaces from whichever library allocated next, under that library's
# own type and a message that never says "out of memory" — rtdetr-l on this card raised
# `RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)`,
# and torch 2.8 also has its own AcceleratorError. Ultralytics' inner retry only recognises
# the two cuDNN spellings, so the cuBLAS one reached train() and was re-raised as fatal.
_OOM_SIGNATURES = ('out of memory', 'cublas_status_alloc_failed',
                   'cudnn_status_internal_error', 'unable to find an engine')


def _is_oom(e):
    """True for CUDA memory exhaustion, however torch or a CUDA library chose to surface it."""
    text = str(e).lower()
    return isinstance(e, torch.OutOfMemoryError) or any(s in text for s in _OOM_SIGNATURES)


def _run(family, variant, batch):
    """One W&B run: train this variant at `batch`, then log the end-to-end ablation."""
    stem, _, model_cls = FAMILIES[family]
    name = stem.format(v=variant)
    with wandb.init(
        # Entity is left to wandb's default resolution: this account is a member of
        # 'akash-bappy-university-of-oulu' only. Runs before 2026-08-04 landed under the
        # 'UniOulu' team, where artifact creation was rejected server-side.
        project='RoadSight-rtx2080-base',
        name=f'{name}-training-{batch}',
        group=family,
        job_type='baseline',
        tags=[family, variant, f'batch{batch}'],
    ):
        model = model_cls(f'{name}.pt')
        model.info()
        model.add_callback('on_pretrain_routine_start', _log_config)
        model.add_callback('on_fit_epoch_end', _log_per_class)
        model.add_callback('on_train_end', _log_finals)
        model.train(
            data=ROOT_DIR / 'data/data.yaml',
            project=ROOT_DIR / 'run/baseline' / name,
            name=name,
            device=DEVICE,
            epochs=EPOCHS,
            patience=PATIENT,
            close_mosaic=CLOSE_MOSAIC,
            batch=batch,
            **OVERRIDES.get(family, {}),
        )
        _log_one2many(model, name)
    # Hyperparameters beyond these defaults are searched in tune.yaml.
    del model


def train(family, variant):
    """Train one variant, halving the batch and retrying whenever CUDA runs out of memory.

    This is the *outer* of two layers. Ultralytics already halves the batch on OOM inside
    _do_train, but only under `epoch == start_epoch and _oom_retries < 3 and RANK == -1` —
    first epoch, single GPU, three tries. An 11GB 2080 Ti sits right on the edge at batch 16
    and yolo11l fell outside every one of those conditions: it survived epoch 1, then died in
    backward() on epoch 2 needing another 34MiB, and the guard re-raised. This layer covers
    that gap, and only that gap; when the inner one fires we never see the exception.

    Each attempt opens its own W&B run named for the batch it asked for. The batch that
    actually trained is recorded separately by _log_finals, because the inner layer can lower
    it mid-run without the name ever changing.
    """
    name = FAMILIES[family][0].format(v=variant)
    batch = BATCH
    while True:
        try:
            _run(family, variant, batch)
            return
        except Exception as e:
            _release()
            if not _is_oom(e) or batch <= MIN_BATCH:
                raise
            batch //= 2
            LOGGER.warning(f'{name}: CUDA OOM at batch {batch * 2}, retrying at batch {batch}')


if __name__ == '__main__':
    failed = []
    for family, (stem, variants, _) in FAMILIES.items():
        for variant in variants:
            name = stem.format(v=variant)
            try:
                train(family, variant)
            except Exception as e:
                # A 17-run sweep is an overnight job; one broken model must not cost the rest.
                LOGGER.error(f'{name} failed, continuing: {e}')
                failed.append(name)
            finally:
                _release()
    if failed:
        LOGGER.error(f'runs that did not complete: {", ".join(failed)}')
