import os

# Must precede the torch import: read once when the CUDA allocator initialises.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import gc
import json
from pathlib import Path

import torch
import wandb
import yaml
from ultralytics import RTDETR, YOLO
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import unwrap_model

ROOT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = ROOT_DIR / 'train.yaml'

# The wrapper class per family — the one thing that CANNOT live in train.yaml, because it
# is a Python class rather than data. Everything else (variants, epochs, batch, per-family
# overrides) is config, so a sweep is re-scoped by editing the YAML, not this file.
#
# RT-DETR is the reason this mapping is explicit rather than inferred. It breaks all three
# assumptions the YOLO families share: it hyphenates its stem (`rtdetr-l.pt`), it ships only
# l/x, and it needs RTDETRTrainer. `YOLO('rtdetr-l.pt')` happens to resolve correctly on
# ultralytics 8.4.60 — verified: it returns an RTDETR instance carrying RTDETRTrainer — but
# that is upstream behaviour that could regress silently, and getting it wrong trains a DETR
# with DetectionTrainer's loss and raises nothing.
WRAPPERS = {
    'yolo26': YOLO,
    'yolo11': YOLO,
    'yolov8': YOLO,
    'rtdetr': RTDETR,
}


def load_config(path=None):
    """Read train.yaml and resolve its relative paths against this file's directory.

    Anchoring to the script rather than the cwd means the sweep behaves the same from the
    repo root and from codebase/, matching how tune.py resolves tune.yaml.
    """
    path = Path(path) if path else CONFIG_PATH
    if not path.exists():
        raise SystemExit(f'config not found: {path}')
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))

    common = cfg.setdefault('common', {})
    for key in ('data', 'project'):
        if common.get(key) and not os.path.isabs(common[key]):
            common[key] = str(ROOT_DIR / common[key])

    unknown = [f for f in cfg.get('families', {}) if f not in WRAPPERS]
    if unknown:
        raise SystemExit(f'{path.name}: no wrapper class for family/families {unknown}; '
                         f'add them to WRAPPERS in train.py')
    return cfg

# Callbacks registered on the model land ahead of Ultralytics' own W&B integration, which is
# only attached later in BaseTrainer.__init__ via add_integration_callbacks(). Running first is
# what lets these log on the step the integration is about to commit, instead of behind it.

# Ultralytics prints these per class but only ever sends the 'all' row to W&B.
_PER_CLASS_KEYS = {'Box-P': 'precision', 'Box-R': 'recall', 'Box-F1': 'F1',
                   'mAP50': 'mAP50', 'mAP50-95': 'mAP50-95'}

# Per-epoch ProgLoss weights for the run in progress, as [(epoch, o2m, o2o), ...].
# Recorded rather than recomputed from E2ELoss.decay() so the audit never drifts from
# whatever Ultralytics actually did. Reset at the top of _run().
_PROGLOSS_HISTORY = []


def _log_config(trainer):
    """Log the hyperparameters Ultralytics skips because we opened the run ourselves.

    Its on_pretrain_routine_start bails out on `if not wb.run`, taking config=vars(trainer.args)
    with it, so without this the run records no epochs, batch, lr, or augmentation settings.
    """
    args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(trainer.args).items()}
    wandb.run.config.update(args, allow_val_change=True)


def _log_optimizer(trainer):
    """Record which optimizer was actually built, and the per-group learning rates.

    Verifies the two things `optimizer='auto'` can silently get wrong for YOLO26:

    1. THAT MuSGD WAS USED. build_optimizer selects on post-accumulation step count —
       ("MuSGD", 0.01, 0.9) if iterations > 10000 else ("AdamW", lr_fit, 0.9) — and
       RoadSight yields ceil(977 / max(batch, nbs=64)) * 100 = 1600. Under 'auto' the
       family trains on AdamW off-recipe and the only trace is a log line that scrolls
       past. train.yaml's yolo26 override forces MuSGD; this asserts it actually took.
    2. THAT THE 3x HEAD LR BOOST FIRED. Naming MuSGD makes build_optimizer match
       r"(?=.*23)(?=.*cv3)" and give those parameters lr * 3 — 84 tensors on yolo26n,
       42 in cv3 and 42 in one2one_cv3, i.e. both classification heads including the
       under-supervised one2one branch. A boosted group shows up here as a group whose
       lr is 3x the base; if every group shares one lr, the boost did not happen.
    """
    try:
        opt = trainer.optimizer
        groups = [{'params': len(g['params']), 'lr': g['lr'],
                   'weight_decay': g.get('weight_decay', 0.0)}
                  for g in opt.param_groups]
        lrs = [g['lr'] for g in groups]
        base = min(lrs) if lrs else 0.0
        # A ratio near 3.0 on some group is the boost's signature.
        boosted = [i for i, lr in enumerate(lrs) if base and round(lr / base, 2) == 3.0]
        payload = {
            'optimizer/name': type(opt).__name__,
            'optimizer/num_groups': len(groups),
            'optimizer/lr_min': base,
            'optimizer/lr_max': max(lrs) if lrs else 0.0,
            'optimizer/head_boost_groups': len(boosted),
            'optimizer/head_boost_params': sum(groups[i]['params'] for i in boosted),
        }
        wandb.run.summary.update(payload)
        wandb.run.config.update({'optimizer_actual': type(opt).__name__}, allow_val_change=True)
        LOGGER.info(f'[verify] optimizer={type(opt).__name__} groups={len(groups)} '
                    f'lr {base:g}..{max(lrs) if lrs else 0:g} '
                    f'head-boost groups={len(boosted)} '
                    f'params={sum(groups[i]["params"] for i in boosted)}')
    except Exception as e:
        LOGGER.warning(f'optimizer verification logging failed: {e}')


def _log_progloss(trainer):
    """Record YOLO26's ProgLoss weights for the epoch that is about to train.

    Fires on on_train_epoch_start, BEFORE criterion.update() runs at the end of the
    epoch (trainer.py:527), so these are the weights this epoch actually trains under —
    not the next epoch's. That ordering is the whole point: it lets the saved checkpoint
    be matched to the weight it was trained at.

    No-op on v8/v11/rtdetr, which have no `update` on their criterion. Also a no-op on
    epoch 0, where the criterion does not exist until the first forward pass.
    """
    try:
        criterion = getattr(unwrap_model(trainer.model), 'criterion', None)
        if criterion is None or not hasattr(criterion, 'o2o'):
            return
        o2m, o2o = float(criterion.o2m), float(criterion.o2o)
        # Stored 1-indexed to match EarlyStopping.best_epoch (the trainer calls
        # stopper(epoch + 1, ...)) and the epoch column in results.csv. Storing the raw
        # 0-indexed trainer.epoch here makes the best-epoch lookup silently miss.
        _PROGLOSS_HISTORY.append((int(trainer.epoch) + 1, o2m, o2o))
        wandb.run.log({'progloss/o2m': o2m, 'progloss/o2o': o2o}, step=trainer.epoch + 1)
    except Exception as e:
        LOGGER.warning(f'ProgLoss logging failed: {e}')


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
    _write_run_summary(trainer)


def _write_run_summary(trainer):
    """Write run/baseline/<name>/verify.json — the audit artifact for this run.

    Written to disk deliberately. The 2026-08-20 W&B export silently omitted the
    `final/one2many/*` columns, so the one ablation that explains the YOLO26 gap was
    invisible in the CSV the analysis was built from. Anything needed to verify a claim
    about this sweep belongs in a file next to the weights, not only in a service whose
    column selection is set elsewhere.

    Records, per run: the requested vs actual batch (the inner OOM retry rewrites
    args.batch in place without renaming the run), the optimizer actually constructed,
    whether early stopping fired, and the ProgLoss weight at the epoch whose checkpoint
    was saved as best.pt.
    """
    try:
        stopper = getattr(trainer, 'stopper', None)
        best_epoch = int(getattr(stopper, 'best_epoch', -1))
        # patience fires only if training ended before the configured epoch count
        last_epoch = int(getattr(trainer, 'epoch', -1)) + 1
        early_stopped = last_epoch < int(trainer.args.epochs)

        # ProgLoss weight the best checkpoint was trained under. Looked up from the
        # recorded history rather than recomputed, so it cannot drift from Ultralytics.
        o2o_at_best = next((o2o for ep, _, o2o in _PROGLOSS_HISTORY if ep == best_epoch), None)
        o2o_final = _PROGLOSS_HISTORY[-1][2] if _PROGLOSS_HISTORY else None

        summary = {
            'name': Path(trainer.save_dir).name,
            'model': str(trainer.args.model),
            'epochs_configured': int(trainer.args.epochs),
            'epochs_run': last_epoch,
            'patience': int(trainer.args.patience),
            'early_stopped': early_stopped,
            'best_epoch': best_epoch,
            'best_fitness': float(getattr(stopper, 'best_fitness', 0.0) or 0.0),
            'batch_requested': int(wandb.run.config.get('batch', -1)) if wandb.run else -1,
            'batch_actual': int(trainer.batch_size),
            'optimizer_requested': str(trainer.args.optimizer),
            'optimizer_actual': type(trainer.optimizer).__name__,
            'close_mosaic': int(trainer.args.close_mosaic),
            'mosaic': float(trainer.args.mosaic),
            # None on every family except YOLO26 — only E2ELoss carries the schedule.
            'progloss_o2o_at_best_epoch': o2o_at_best,
            'progloss_o2o_final': o2o_final,
            'progloss_history': [{'epoch': e, 'o2m': m, 'o2o': o} for e, m, o in _PROGLOSS_HISTORY],
        }
        out = Path(trainer.save_dir) / 'verify.json'
        out.write_text(json.dumps(summary, indent=2), encoding='utf-8')

        LOGGER.info(f'[verify] epochs {last_epoch}/{trainer.args.epochs} '
                    f'(early_stopped={early_stopped}) best_epoch={best_epoch} '
                    f'batch {summary["batch_requested"]}->{summary["batch_actual"]} '
                    f'optimizer={summary["optimizer_actual"]}'
                    + (f' progloss_o2o@best={o2o_at_best:.3f}' if o2o_at_best is not None else ''))
        if wandb.run:
            wandb.run.summary.update({
                'verify/epochs_run': last_epoch,
                'verify/early_stopped': early_stopped,
                'verify/best_epoch': best_epoch,
                'verify/progloss_o2o_at_best': o2o_at_best,
                'verify/progloss_o2o_final': o2o_final,
            })
    except Exception as e:
        LOGGER.warning(f'run summary write failed: {e}')


def _log_one2many(model, name, out_root, data, device, weights=None):
    """Score the trained checkpoint through BOTH heads, for the NMS-free ablation.

    YOLO26 predicts from a one2one head trained at a lower assignment density on detached
    features, so it carries far less positive signal per epoch than the topk=10 head
    v8/v11 predict from. Detect.end2end has a setter, so the same weights can be scored
    both ways with no retraining — which separates 'YOLO26 is a weaker detector here' from
    'YOLO26 pays for dropping NMS'. No-op on v8/v11/rtdetr.

    Both passes reload `weights` from disk into a FRESH model. Two reasons, the first
    learned the hard way: toggling end2end on the in-memory post-training model and
    re-validating raises KeyError('feats'), because that object is not in the state a
    fresh predictor expects. Second, reloading scores the checkpoint that actually ships
    (best.pt) rather than whatever the trainer happened to leave in memory.
    """
    head = model.model.model[-1]
    if not getattr(head, 'end2end', False):
        return
    weights = weights or getattr(getattr(model, 'trainer', None), 'best', None)
    if not weights or not Path(weights).exists():
        LOGGER.warning(f'one2many ablation skipped: best.pt not found for {name}')
        return
    model_cls = type(model)
    try:
        # Paired, back to back, in one process. Only a paired measurement is quotable —
        # postprocess_ms taken from separate runs reflects thermal and loading differences
        # rather than the heads (train_baseline.md §2.2).
        def _score(end2end, tag):
            m = model_cls(str(weights))
            m.model.model[-1].end2end = end2end
            return m.val(data=data, device=device, plots=False,
                         verbose=False, project=Path(out_root) / name,
                         name=f'{name}-{tag}', exist_ok=True)

        one2one = _score(True, 'one2one')
        m = _score(False, 'one2many')

        # DISK FIRST, W&B SECOND — the order matters and this is why the data went missing.
        # Ultralytics' own on_train_end callback calls run.finish(), and _log_one2many runs
        # after model.train() returns, so by this point wandb.run is None. The previous
        # version opened with wandb.run.log(...) and therefore raised
        # AttributeError: 'NoneType' object has no attribute 'log' on EVERY run, was
        # swallowed by the except below as a warning, and wrote nothing. That is the whole
        # explanation for `final/one2many/*` being absent from the 2026-08-20 export and
        # the ablation having to be reconstructed by hand.
        ablation = {
            'model': name,
            'one2one': {'mAP50-95': float(one2one.box.map), 'mAP50': float(one2one.box.map50),
                        'precision': float(one2one.box.mp), 'recall': float(one2one.box.mr),
                        'postprocess_ms': float(one2one.speed['postprocess'])},
            'one2many': {'mAP50-95': float(m.box.map), 'mAP50': float(m.box.map50),
                         'precision': float(m.box.mp), 'recall': float(m.box.mr),
                         'postprocess_ms': float(m.speed['postprocess'])},
            'delta_one2many_minus_one2one': {
                'mAP50-95': float(m.box.map - one2one.box.map),
                'mAP50': float(m.box.map50 - one2one.box.map50),
                'recall': float(m.box.mr - one2one.box.mr),
                'postprocess_ms': float(m.speed['postprocess'] - one2one.speed['postprocess']),
            },
        }
        out = Path(out_root) / name / 'one2many_ablation.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(ablation, indent=2), encoding='utf-8')
        d = ablation['delta_one2many_minus_one2one']
        LOGGER.info(f'[verify] {name} one2many-one2one: mAP50-95 {d["mAP50-95"]:+.4f} '
                    f'mAP50 {d["mAP50"]:+.4f} recall {d["recall"]:+.3f} '
                    f'postprocess {d["postprocess_ms"]:+.2f}ms')

        # Best-effort W&B mirror. Guarded because the run is normally already finished
        # here (see above); the JSON above is the authoritative copy either way.
        if wandb.run is not None:
            flat = {f'final/{head_name}/{k}': v
                    for head_name in ('one2one', 'one2many')
                    for k, v in ablation[head_name].items()}
            wandb.run.log(flat, commit=True)
            wandb.run.summary.update(flat)
        else:
            LOGGER.info(f'[verify] W&B run already closed — ablation saved to {out}')
    except Exception as e:
        LOGGER.warning(f'one2many ablation failed: {e}')
    # No end2end restore needed any more: both passes mutate their own freshly-loaded
    # copy, so the caller's model and the checkpoint on disk are never touched.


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


def _run(family, variant, batch, cfg):
    """One W&B run: train this variant at `batch`, then log the end-to-end ablation."""
    common = cfg['common']
    wb = cfg.get('wandb', {})
    fam = cfg['families'][family]
    name = fam['stem'].format(v=variant)
    model_cls = WRAPPERS[family]
    out_root = Path(common['project'])
    with wandb.init(
        # Entity is left to wandb's default resolution: this account is a member of
        # 'akash-bappy-university-of-oulu' only. Runs before 2026-08-04 landed under the
        # 'UniOulu' team, where artifact creation was rejected server-side.
        project=wb.get('project', 'RoadSight'),
        name=f'{name}-training-{batch}',
        group=family,
        job_type=wb.get('job_type', 'baseline'),
        tags=[family, variant, f'batch{batch}'],
    ):
        _PROGLOSS_HISTORY.clear()  # per-run, and _run() may be re-entered after an OOM retry
        model = model_cls(f'{name}.pt')
        model.info()
        model.add_callback('on_pretrain_routine_start', _log_config)
        # on_train_start: the optimizer exists by here, so it can be inspected rather than
        # trusted — see _log_optimizer for the two failure modes this catches.
        model.add_callback('on_train_start', _log_optimizer)
        # on_train_epoch_start: before criterion.update(), so the recorded ProgLoss weight
        # is the one this epoch trains under.
        model.add_callback('on_train_epoch_start', _log_progloss)
        model.add_callback('on_fit_epoch_end', _log_per_class)
        model.add_callback('on_train_end', _log_finals)
        model.train(
            data=common['data'],
            project=out_root / name,
            name=name,
            device=common['device'],
            epochs=common['epochs'],
            patience=common['patience'],
            close_mosaic=common['close_mosaic'],
            batch=batch,
            **(fam.get('overrides') or {}),
        )
        # No-op unless the model has an end2end head, i.e. YOLO26 only.
        _log_one2many(model, name, out_root, common['data'], common['device'])
    # Hyperparameters beyond these defaults are searched in tune.yaml.
    del model


def train(family, variant, cfg):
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
    common = cfg['common']
    name = cfg['families'][family]['stem'].format(v=variant)
    batch = int(common['batch'])
    min_batch = int(common.get('min_batch', 4))
    while True:
        try:
            _run(family, variant, batch, cfg)
            return
        except Exception as e:
            _release()
            if not _is_oom(e) or batch <= min_batch:
                raise
            batch //= 2
            LOGGER.warning(f'{name}: CUDA OOM at batch {batch * 2}, retrying at batch {batch}')


if __name__ == '__main__':
    import sys

    cfg = load_config()
    families = cfg['families']

    # Optional family filter: `python train.py yolo26 rtdetr`. With no argument the sweep
    # runs every family in train.yaml. WHICH VARIANTS run is config, not a flag — edit
    # `variants` in train.yaml, so the file always records what a given sweep covered.
    selected = [a for a in sys.argv[1:] if not a.startswith('-')] or list(families)
    unknown = [f for f in selected if f not in families]
    if unknown:
        raise SystemExit(f'unknown family/families {unknown}; '
                         f'train.yaml has {list(families)}')

    common = cfg['common']
    planned = [(f, v) for f in selected for v in families[f]['variants']]
    LOGGER.info(f'=== sweep: {len(planned)} run(s) across {len(selected)} family/families '
                f'| epochs={common["epochs"]} patience={common["patience"]} '
                f'close_mosaic={common["close_mosaic"]} batch={common["batch"]} ===')
    for f in selected:
        LOGGER.info(f'    {f:<8} {families[f]["variants"]} '
                    f'overrides={families[f].get("overrides") or "none"}')

    failed = []
    for family, variant in planned:
        name = families[family]['stem'].format(v=variant)
        try:
            train(family, variant, cfg)
        except Exception as e:
            # A multi-run sweep is an overnight job; one broken model must not cost the rest.
            LOGGER.error(f'{name} failed, continuing: {e}')
            failed.append(name)
        finally:
            _release()

    if failed:
        LOGGER.error(f'runs that did not complete: {", ".join(failed)}')
    else:
        LOGGER.info(f'all {len(planned)} run(s) completed')
