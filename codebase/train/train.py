"""RoadSight baseline training. Config lives in train.yaml.

    python train.py                  # every family in train.yaml
    python train.py yolo26           # one family
    python train.py --eval           # re-score existing checkpoints, no training

Final validation is on the TEST split. Ultralytics never evaluates test on its own:
default.yaml sets `split: val`, and the trainer's validation loader is built from
`self.data.get("val") or self.data.get("test")` (trainer.py:275), so while a `val:` key
exists it never sees test. Per-epoch validation therefore stays on val — that is what
selects best.pt — and _eval_checkpoint re-scores the saved checkpoint on test at the end.
"""

import os

# Must precede the torch import: read once when the CUDA allocator initialises.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import csv
import gc
import json
from pathlib import Path

import torch
import wandb
import yaml
from ultralytics import RTDETR, YOLO
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import unwrap_model

HERE = Path(__file__).resolve().parent      # codebase/train
ROOT_DIR = HERE.parent                      # codebase -- where data/ and run/ live
CONFIG_PATH = HERE / 'train.yaml'

# The wrapper class per family — the one thing that cannot live in train.yaml, because it is
# a Python class. RT-DETR needs RTDETR explicitly: `YOLO('rtdetr-l.pt')` happens to resolve
# on 8.4.60, but getting it wrong trains a DETR with DetectionTrainer's loss and raises
# nothing.
WRAPPERS = {'yolo26': YOLO, 'yolo11': YOLO, 'yolov8': YOLO, 'rtdetr': RTDETR}

# Keys train.py consumes itself. Everything else under `common` is forwarded to
# model.train() verbatim, so a new shared setting is one edit in train.yaml.
_CONSUMED = {'data', 'project', 'device', 'batch', 'min_batch', 'eval_splits'}

# Ours, not Ultralytics'. Must be stripped before model.train() or it raises.
_TRAIN_ONLY = {'progloss_final_o2m', 'primary_head'}

_PROGLOSS = []  # [(epoch, o2m, o2o)] for the run in progress; reset in _run()

# Integrations whose callbacks are stripped per-process. Ultralytics ships these
# as training-level callbacks and they are actively harmful here -- see
# _quiet_integrations(). Same list as tune_optuna.py's; kept in both because the
# two scripts are independently runnable and neither imports the other.
_NOISY_CALLBACKS = ('ultralytics.utils.callbacks.wb',
                    'ultralytics.utils.callbacks.mlflow',
                    'ultralytics.utils.callbacks.clearml',
                    'ultralytics.utils.callbacks.comet',
                    'ultralytics.utils.callbacks.dvc')


def _purge(holder):
    """Drop every tracker callback from a model or trainer's callback dict."""
    n = 0
    for event, fns in holder.callbacks.items():
        keep = [f for f in fns
                if not getattr(f, '__module__', '').startswith(_NOISY_CALLBACKS)]
        n += len(fns) - len(keep)
        # Rebind rather than mutate: run_callbacks() may be iterating one of
        # these lists right now and holds a reference to the old object.
        holder.callbacks[event] = keep
    return n


def _quiet_integrations(model):
    """Strip Ultralytics' own tracker callbacks from THIS model instance.

    Not `settings.update({'wandb': False})`: SettingsManager persists to a single
    shared ~/.config/Ultralytics/settings.json, so it would silently change
    behaviour for tune_optuna.py and kfold_train.py too. Per-instance is narrower.

    Two concrete failures this prevents, both observed on the recipe path:

      MLflow. `project=` is a Path, and mlflow's callback feeds it to
      set_experiment() verbatim -> `MlflowException: Invalid experiment name`,
      21 s into the run, before epoch 1.

      W&B. Ultralytics' wb.on_train_end() calls run.finish(), which closes the
      run THIS script opened in _run() -- so _eval_checkpoint's summary.update()
      lands on a dead run and writes nothing. The `if wandb.run is not None`
      guard below is the symptom of exactly that.

    First of two passes; see _purge_trainer() for why one is not enough. Kept
    anyway because model.val() builds a validator, not a trainer, and so never
    reaches the second.
    """
    n = _purge(model)
    if n:
        LOGGER.debug(f'[train] stripped {n} tracker callback(s) from the model')


def _purge_trainer(trainer):
    """on_pretrain_routine_start hook -- the SECOND, load-bearing purge.

    Stripping the model's callbacks is not enough on its own. BaseTrainer.__init__
    does

        self.callbacks = _callbacks or callbacks.get_default_callbacks()
        callbacks.add_integration_callbacks(self)      # <-- re-adds them
        self.run_callbacks("on_pretrain_routine_start")

    so every integration is put back on the TRAINER after the model was cleaned.
    The re-add happens immediately before this event fires, which is what makes
    on_pretrain_routine_start the right place to undo it.
    """
    n = _purge(trainer)
    if n:
        LOGGER.info(f'[train] stripped {n} tracker callback(s) from the trainer')


def load_config(path=None):
    """Read train.yaml, resolving relative paths against this file rather than the cwd."""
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
        raise SystemExit(f'{path.name}: no wrapper for {unknown}; add it to WRAPPERS')
    return cfg


# --------------------------------------------------------------------------------------
# Callbacks. Registered on the model, so they run ahead of Ultralytics' W&B integration.
# --------------------------------------------------------------------------------------

def _progloss_setter(final_o2m):
    """Retarget YOLO26's ProgLoss ramp. Matters only if you infer through the NMS head.

    E2ELoss blends `loss_o2m * o2m + loss_o2o * (1 - o2m)` and walks o2m from 0.8 down to
    `final_o2m` (0.1) across `epochs`, shifting supervision onto the NMS-free one2one head.
    If you evaluate with end2end=False that schedule is backwards: the head you actually use
    ends training at 10% weight. Only `final_o2m` is retargeted, so the knob stays
    continuous — 0.1 upstream, 0.8 no ramp at all. None of this is a hyperparameter
    upstream; o2m, o2m_copy and final_o2m are plain instance attributes.

    On epoch start, not train start: the criterion is built lazily on the first forward pass.
    """
    def _set(trainer):
        crit = getattr(unwrap_model(trainer.model), 'criterion', None)
        if crit is None or not hasattr(crit, 'final_o2m'):
            return  # no-op on v8/v11/rtdetr
        if getattr(crit, '_rs_set', None) == final_o2m:
            return
        crit.final_o2m = crit._rs_set = float(final_o2m)
        crit.o2m = crit.decay(crit.updates)
        crit.o2o = max(crit.total - crit.o2m, 0)
        LOGGER.info(f'[progloss] final_o2m -> {crit.final_o2m} '
                    f'(o2m={crit.o2m:.3f} o2o={crit.o2o:.3f})')
    return _set


def _record_progloss(trainer):
    """Record the ProgLoss weights this epoch trains under (update() runs at epoch END).

    Epoch stored 1-indexed to match EarlyStopping.best_epoch; the raw 0-indexed
    trainer.epoch makes the best-epoch lookup silently miss.
    """
    crit = getattr(unwrap_model(trainer.model), 'criterion', None)
    if crit is not None and hasattr(crit, 'o2o'):
        _PROGLOSS.append((int(trainer.epoch) + 1, float(crit.o2m), float(crit.o2o)))


def _verify(trainer):
    """Log the hyperparameters, and check the two things that silently go wrong for YOLO26.

    Ultralytics' W&B integration skips its own init — and with it `config=vars(trainer.args)`
    — because we opened the run first, so without this the run records no hyperparameters.

    The checks: (1) MuSGD was actually built. `optimizer='auto'` can never pick it here,
    because build_optimizer selects on post-accumulation steps and 977 images gives 1600,
    under the 10000 threshold at any batch. (2) The 3x head-LR boost fired — naming MuSGD
    matches r"(?=.*23)(?=.*cv3)" and triples those groups' LR. One shared LR means it did not.
    """
    if wandb.run is not None:
        wandb.run.config.update({k: str(v) if isinstance(v, Path) else v
                                 for k, v in vars(trainer.args).items()}, allow_val_change=True)
    lrs = [g['lr'] for g in trainer.optimizer.param_groups]
    base = min(lrs) if lrs else 0.0
    boosted = [i for i, lr in enumerate(lrs) if base and round(lr / base, 2) == 3.0]
    params = sum(len(trainer.optimizer.param_groups[i]['params']) for i in boosted)
    LOGGER.info(f'[verify] optimizer={type(trainer.optimizer).__name__} groups={len(lrs)} '
                f'lr {base:g}..{max(lrs):g} head-boost {len(boosted)} groups / {params} params')


def _summary(trainer):
    """Write verify.json next to the weights — the audit trail.

    On disk deliberately: a W&B export silently dropped the one2many columns once, and the
    ablation that explained the YOLO26 gap had to be reconstructed by hand.
    """
    stopper = getattr(trainer, 'stopper', None)
    best = int(getattr(stopper, 'best_epoch', -1))
    ran = int(getattr(trainer, 'epoch', -1)) + 1
    s = {
        'name': Path(trainer.save_dir).name,
        'model': str(trainer.args.model),
        'epochs_run': ran,
        'epochs_configured': int(trainer.args.epochs),
        'early_stopped': ran < int(trainer.args.epochs),
        'best_epoch': best,
        # The inner OOM retry rewrites args.batch in place without renaming the run.
        'batch_actual': int(trainer.batch_size),
        'optimizer_actual': type(trainer.optimizer).__name__,
        'mosaic': float(trainer.args.mosaic),
        'close_mosaic': int(trainer.args.close_mosaic),
        # None on every family except YOLO26 — only E2ELoss carries the schedule.
        'progloss_o2o_at_best': next((o for e, _, o in _PROGLOSS if e == best), None),
        'progloss_o2o_final': _PROGLOSS[-1][2] if _PROGLOSS else None,
    }
    (Path(trainer.save_dir) / 'verify.json').write_text(json.dumps(s, indent=2), encoding='utf-8')
    LOGGER.info(f'[verify] {s["epochs_run"]}/{s["epochs_configured"]} epochs, best={best}, '
                f'batch={s["batch_actual"]}, opt={s["optimizer_actual"]}, '
                f'o2o@best={s["progloss_o2o_at_best"]}')


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------

_PER_CLASS = {'Box-P': 'precision', 'Box-R': 'recall', 'mAP50': 'mAP50', 'mAP50-95': 'mAP50-95'}


def _metrics(r):
    """Flatten one val() result into the numbers the paper needs."""
    return {
        'mAP50-95': float(r.box.map), 'mAP50': float(r.box.map50),
        'precision': float(r.box.mp), 'recall': float(r.box.mr),
        'speed_ms': {k: float(v) for k, v in r.speed.items()},
        # Ultralytics prints per-class rows but only ever sends the 'all' row anywhere.
        'per_class': {row['Class']: {d: float(row[s]) for s, d in _PER_CLASS.items()}
                      for row in r.summary() if row['Class'] != 'all'},
    }


def _eval_checkpoint(weights, name, out_root, data, device, model_cls=None,
                     splits=('test',), primary=None):
    """Score best.pt on each split, through every head the architecture exposes.

    YOLO26 is scored twice: one2one is the NMS-free head it ships, one2many is the NMS head
    reached with end2end=False. Detect.end2end has a setter, so both come from one training
    run. Measured here, one2many wins on every scale and split (+0.012..0.020 mAP50-95).
    `primary` picks which head the summary table quotes.

    Each pass reloads the weights into a FRESH model: toggling end2end on the in-memory
    post-training model and re-validating raises KeyError('feats').
    """
    weights = Path(weights) if weights else None
    if not weights or not weights.exists():
        LOGGER.warning(f'eval skipped: no weights for {name}')
        return None
    model_cls = model_cls or (RTDETR if 'rtdetr' in name else YOLO)

    probe = model_cls(str(weights))
    end2end = bool(getattr(probe.model.model[-1], 'end2end', False))
    del probe
    heads = (('one2one', True), ('one2many', False)) if end2end else (('default', None),)

    report = {'model': name, 'weights': str(weights), 'end2end': end2end, 'splits': {}}
    for split in splits:
        scored = {}
        for tag, flag in heads:
            m = model_cls(str(weights))
            _quiet_integrations(m)
            if flag is not None:
                m.model.model[-1].end2end = flag
            scored[tag] = _metrics(m.val(data=data, split=split, device=device, plots=False,
                                         verbose=False, project=str(Path(out_root) / name),
                                         name=f'{name}-{split}-{tag}', exist_ok=True))
            del m
            _release()
        report['splits'][split] = scored
        head = primary if (end2end and primary in scored) else next(iter(scored))
        report['primary_head'] = head
        p = scored[head]
        LOGGER.info(f'[eval] {name} {split} [{head}]: mAP50 {p["mAP50"]:.4f} '
                    f'mAP50-95 {p["mAP50-95"]:.4f} P {p["precision"]:.3f} R {p["recall"]:.3f}')

    out = Path(out_root) / name / 'eval.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    # W&B second: Ultralytics' on_train_end calls run.finish(), so wandb.run is usually None
    # by here. An earlier version led with wandb.run.log() and silently wrote nothing at all.
    if wandb.run is not None:
        wandb.run.summary.update({f'{s}/{h}/{k}': v
                                  for s, sc in report['splits'].items()
                                  for h, row in sc.items()
                                  for k, v in row.items() if isinstance(v, (int, float))})
    return report


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

def _release():
    torch.cuda.empty_cache()
    gc.collect()


# Memory exhaustion does not reliably arrive as OutOfMemoryError: rtdetr-l on this card
# raised `CUDA error: CUBLAS_STATUS_ALLOC_FAILED`. Ultralytics' inner retry only recognises
# the cuDNN spellings, so the cuBLAS one reaches us.
_OOM = ('out of memory', 'cublas_status_alloc_failed',
        'cudnn_status_internal_error', 'unable to find an engine')


def _is_oom(e):
    return isinstance(e, torch.OutOfMemoryError) or any(s in str(e).lower() for s in _OOM)


def _run(family, variant, batch, cfg, arm='', arm_overrides=None):
    """One W&B run: train, then score the checkpoint on the configured splits."""
    common, fam = cfg['common'], cfg['families'][family]
    wb = cfg.get('wandb', {})
    stem = fam['stem'].format(v=variant)      # checkpoint to start from
    name = f'{stem}-{arm}' if arm else stem   # run directory / W&B run
    model_cls = WRAPPERS[family]
    out_root = Path(common['project'])

    # Precedence, least to most specific: common < family overrides < arm.
    kwargs = {k: v for k, v in common.items() if k not in _CONSUMED}
    kwargs.update(fam.get('overrides') or {})
    kwargs.update(arm_overrides or {})
    extras = {k: kwargs.pop(k) for k in list(kwargs) if k in _TRAIN_ONLY}

    with wandb.init(project=wb.get('project', 'RoadSight'), name=f'{name}-{batch}',
                    group=family, job_type=wb.get('job_type', 'baseline'),
                    tags=[family, variant] + ([arm] if arm else []),
                    config={'arm': arm or 'default', **extras}):
        _PROGLOSS.clear()  # _run() may be re-entered after an OOM retry
        model = model_cls(f'{stem}.pt')
        # Before any of our own callbacks: strip Ultralytics' trackers from the
        # model, then re-strip them off the trainer once it re-adds them.
        _quiet_integrations(model)
        model.add_callback('on_pretrain_routine_start', _purge_trainer)
        model.add_callback('on_train_start', _verify)
        # Registration order matters: the setter must run before the recorder, so the
        # recorded weights are the corrected ones.
        if extras.get('progloss_final_o2m') is not None:
            model.add_callback('on_train_epoch_start',
                               _progloss_setter(extras['progloss_final_o2m']))
        model.add_callback('on_train_epoch_start', _record_progloss)
        model.add_callback('on_train_end', _summary)
        # str(), not Path: trackers that survive a purge feed `project` straight
        # into their own APIs, and a Path is what MLflow rejected.
        model.train(data=common['data'], project=str(out_root / name), name=name,
                    device=common['device'], batch=batch, **kwargs)
        _eval_checkpoint(getattr(model.trainer, 'best', None), name, out_root,
                         common['data'], common['device'], model_cls=model_cls,
                         splits=common.get('eval_splits') or ('test',),
                         primary=extras.get('primary_head') or common.get('primary_head'))
    del model


def train(family, variant, cfg, arm='', arm_overrides=None):
    """Train one variant, halving the batch and retrying on CUDA OOM.

    Outer of two layers. Ultralytics halves the batch inside _do_train, but only on the
    first epoch and only three times; yolo11l survived epoch 1 then died in backward() on
    epoch 2, and the guard re-raised. This covers that gap only.
    """
    common = cfg['common']
    stem = cfg['families'][family]['stem'].format(v=variant)
    batch, min_batch = int(common['batch']), int(common.get('min_batch', 4))
    while True:
        try:
            return _run(family, variant, batch, cfg, arm, arm_overrides)
        except Exception as e:
            _release()
            if not _is_oom(e) or batch <= min_batch:
                raise
            batch //= 2
            LOGGER.warning(f'{stem}: CUDA OOM at batch {batch * 2}, retrying at {batch}')


# --------------------------------------------------------------------------------------
# --eval: re-score existing checkpoints without retraining
# --------------------------------------------------------------------------------------

def _find_checkpoint(out_root, name):
    """Pick the run directory that actually completed.

    Ultralytics does not overwrite: a re-run lands in `<name>-2`. run/baseline holds a
    1-epoch OOM casualty at yolo11l/yolo11l next to the real run at yolo11l-2. So select on
    epochs completed, tie-broken toward the older directory (the original sweep).
    """
    cands = []
    for d in sorted(Path(out_root).glob(f'{name}/{name}*')):
        best, results = d / 'weights/best.pt', d / 'results.csv'
        if best.exists() and results.exists():
            n = max(sum(1 for ln in results.open(encoding='utf-8') if ln.strip()) - 1, 0)
            cands.append((n, -best.stat().st_mtime, d, best))
    if not cands:
        return None, 0
    n, _, d, best = max(cands)
    if len(cands) > 1:
        LOGGER.info(f'[eval] {name}: {len(cands)} dirs, chose {d.name} ({n} epochs)')
    return best, n


def eval_existing(cfg, selected):
    """Re-score trained checkpoints without retraining, and write one comparison table."""
    common, families = cfg['common'], cfg['families']
    out_root = Path(common['project'])
    splits = list(common.get('eval_splits') or ('test',))
    rows, missing = [], []

    for family in selected:
        # Variants come from DISK, not train.yaml's `variants` — that list records what a
        # training sweep covered and is routinely narrowed, but --eval should score
        # everything that exists.
        prefix, suffix = families[family]['stem'].split('{v}')
        for name in sorted({d.name for d in out_root.glob(f'{prefix}*{suffix}')
                            if d.is_dir() and d.name.startswith(prefix)}):
            weights, epochs = _find_checkpoint(out_root, name)
            report = _eval_checkpoint(weights, name, out_root, common['data'],
                                      common['device'], model_cls=WRAPPERS[family],
                                      splits=splits, primary=common.get('primary_head'))
            _release()
            if not report:
                missing.append(name)
                continue
            head = report.get('primary_head', 'default')
            for split, scored in report['splits'].items():
                m = scored[head]
                row = {'model': name, 'family': family, 'split': split, 'head': head,
                       'epochs': epochs, 'mAP50': m['mAP50'], 'mAP50-95': m['mAP50-95'],
                       'precision': m['precision'], 'recall': m['recall'],
                       'inference_ms': m['speed_ms'].get('inference'),
                       'postprocess_ms': m['speed_ms'].get('postprocess')}
                for cls, pc in m['per_class'].items():
                    row[f'{cls}_mAP50'] = pc['mAP50']
                    row[f'{cls}_mAP50-95'] = pc['mAP50-95']
                rows.append(row)

    if not rows:
        raise SystemExit('no checkpoints evaluated')
    fields = list(dict.fromkeys(k for r in rows for k in r))
    out = out_root / 'eval_table.csv'
    with out.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    LOGGER.info(f'[eval] {len(rows)} rows -> {out}')

    for split in splits:
        print(f'\n=== {split} ===')
        print(f"{'model':<18}{'head':<10}{'mAP50':>9}{'mAP50-95':>10}{'P':>8}{'R':>8}")
        for r in sorted((r for r in rows if r['split'] == split), key=lambda r: -r['mAP50-95']):
            print(f"{r['model']:<18}{r['head']:<10}{r['mAP50']:>9.4f}"
                  f"{r['mAP50-95']:>10.4f}{r['precision']:>8.3f}{r['recall']:>8.3f}")
    if missing:
        print(f'\nno usable checkpoint for: {", ".join(missing)}')


if __name__ == '__main__':
    import sys

    cfg = load_config()
    families = cfg['families']
    selected = [a for a in sys.argv[1:] if not a.startswith('-')] or list(families)
    unknown = [f for f in selected if f not in families]
    if unknown:
        raise SystemExit(f'unknown family/families {unknown}; train.yaml has {list(families)}')

    if '--eval' in sys.argv:
        eval_existing(cfg, selected)
        sys.exit(0)

    common = cfg['common']
    # (family, variant, arm, overrides). A family with no `arms:` block yields one unnamed
    # arm, so a config without arms behaves exactly as before.
    planned = [(f, v, arm, ov or {})
               for f in selected
               for v in families[f]['variants']
               for arm, ov in (families[f].get('arms') or {'': {}}).items()]
    shared = {k: v for k, v in common.items() if k not in _CONSUMED}
    LOGGER.info(f'=== {len(planned)} run(s) | project={common["project"]} '
                f'| batch={common["batch"]} ===')
    LOGGER.info(f'    shared: {shared}')
    for f, v, arm, ov in planned:
        LOGGER.info(f'    {f}{v}{"-" + arm if arm else ""}: {ov or "{}"}')

    failed = []
    for family, variant, arm, ov in planned:
        stem = families[family]['stem'].format(v=variant)
        name = f'{stem}-{arm}' if arm else stem
        try:
            train(family, variant, cfg, arm, ov)
        except Exception as e:
            # An overnight sweep must not lose the remaining runs to one broken model.
            LOGGER.error(f'{name} failed, continuing: {e}')
            failed.append(name)
        finally:
            _release()

    if failed:
        LOGGER.error(f'did not complete: {", ".join(failed)}')
    else:
        LOGGER.info(f'all {len(planned)} run(s) completed')
