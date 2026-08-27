"""RoadSight hyperparameter search, Optuna backend. Config lives in tune.yaml.

    python tune/tune_optuna.py --create-only     # pre-flight: seed the study
    python tune/tune_optuna.py --worker 0        # one search worker (needs a GPU)
    python tune/tune_optuna.py --finalize        # importances + summary, after
    python tune/tune_optuna.py --verify          # retrain the winner, score val+test

The second search backend, beside tune/tune.py. Both read tune.yaml: tune.py uses
`tuner`, this uses `optuna`, and BOTH use `train` and `space`, so the two cannot
drift into training different models or searching different ranges.

WHY THIS EXISTS
---------------
tuning.md §2.1 permutation-tests the genetic Tuner at p = 0.503 and p = 0.988 --
it did no better than a random reordering of its own trials. §5 ranks the causes,
and the largest is the objective, not the sampler:

    Ultralytics fitness = box mAP50-95, read back out of best.pt, i.e. the MAXIMUM
    over ~100 noisy epochs, scored on one fixed 210-image val split.

The maximum of a noisy sequence is upward-biased by construction, and the split is
small enough that the search optimises its idiosyncrasies. The val->test gap on
this dataset (~0.033 mAP50-95) is larger than the entire gain being searched for.

That is structural, not a setting: `Tuner` reads fitness from the checkpoint, so a
fold-averaged objective requires writing the trial loop. This file is that loop.
Per tuning.md §5, Optuna buys the objective and a smaller space -- NOT a better
search algorithm. Do not expect the sampler alone to rescue anything.

WHAT IT ADDS OVER tune.py
-------------------------
  1. objective.mode: folds -- the objective is the MEAN over K site-grouped folds
     (kfold/kfold_split.py's trees), so the dominant noise term is averaged down
     ~1/sqrt(K): FOLD_STD 0.0196 -> 0.0088 at K=5.
  2. objective.reduce: mean_last_n -- the score is the mean of the final N epochs
     rather than the max, removing the upward bias for free.
  3. Distributed by construction. Every worker joins ONE study over a shared
     journal file, so an N-way SLURM array is N-way search parallelism.
  4. Parameter importances at --finalize, which turns tuning.md §2.3's one-off
     gene-effect check into a standing one.

RESUME
------
Automatic, and it works the same way tune.py's does: the study directory and its
journal.log are STABLE across invocations, so re-running the same sbatch replays
the journal and continues. There is no resume flag. To start clean, change
`optuna.study` in tune.yaml or move the study directory aside.
"""

import os

# Must precede the torch import: read once when the CUDA allocator initialises.
# Same reason train.py:17 does it.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import argparse
import gc
import json
import math
import random
import shutil
import statistics
import sys
import time
from pathlib import Path

import optuna
import torch
import wandb
import yaml
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileSymlinkLock
from optuna.trial import TrialState
from ultralytics import YOLO
from ultralytics.utils import LOGGER

# Two anchors, the split tune.py, season/ and kfold/ use. HERE owns what belongs
# to this folder -- the config. CODEBASE owns the shared trees: data/ is the
# dataset every stage reads, run/ is where output lives with the other sweeps.
HERE = Path(__file__).resolve().parent      # codebase/tune
CODEBASE = HERE.parent                      # codebase -- where data/ and run/ live
CONFIG = HERE / 'tune.yaml'

# Both from tuning_gain.py:52-53, re-declared rather than imported for the same
# reason tune.py:58 re-declares NOISE_FLOOR: importing tuning_gain runs it.
NOISE_FLOOR = 0.032   # split-to-split std over the 17-run sweep
FOLD_STD = 0.0196     # tuned-arm fold-to-fold std, the noise a K-fold mean divides

# The Ultralytics metric key the objective reads off each epoch.
METRIC_KEY = 'metrics/mAP50-95(B)'

# Exit status meaning "there is no more work to start -- stop respawning me".
# Status 0 means the opposite: this process hit its trials_per_process recycle
# limit and the sbatch loop should start a fresh one. Anything else is an error.
EXIT_DONE = 3

# The trial states that COUNT AGAINST THE BUDGET, defined once because two
# places need them and they must never disagree: MaxTrialsCallback (which stops
# optimize()) and the worker's exit-code check (which tells the sbatch loop
# whether to respawn). When those two used different state sets the result was
# not an error but an infinite respawn loop -- the callback stopped each fresh
# process after one trial, the exit check said "not done, recycle", and the loop
# started another. FAIL is excluded deliberately: an OOM or a broken config is
# not a measurement and should not consume budget.
BUDGET_STATES = (TrialState.COMPLETE, TrialState.PRUNED)

# Per-fold-train timings, appended by train_one() and reported by --smoke. A list
# rather than a return value because it has to survive the objective's exception
# paths to be useful in a calibration run.
TIMING = []

# Integrations whose callbacks are stripped per-process. Ultralytics ships these
# as training-level callbacks; under a search they are actively harmful --
# see _quiet_integrations().
_NOISY_CALLBACKS = ('ultralytics.utils.callbacks.wb',
                    'ultralytics.utils.callbacks.mlflow',
                    'ultralytics.utils.callbacks.clearml',
                    'ultralytics.utils.callbacks.comet',
                    'ultralytics.utils.callbacks.dvc')

# Memory exhaustion does not reliably arrive as OutOfMemoryError. Copied from
# train.py:246-247 rather than imported, because `import train` executes its
# module-level env mutation; the cuBLAS spelling is the one Ultralytics' own
# inner retry misses.
_OOM = ('out of memory', 'cublas_status_alloc_failed',
        'cudnn_status_internal_error', 'unable to find an engine')


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(path=None):
    """Read tune.yaml and assemble the Optuna view of it.

    Returns (cfg, opt, train_cfg, space) where `train_cfg` is tune.yaml's `train`
    block with `optuna.train_overrides` applied. The overrides exist because three
    keys are correct for Tuner and wrong for a per-trial loop; see the comments on
    that block in tune.yaml.
    """
    path = Path(path) if path else CONFIG
    if not path.exists():
        raise SystemExit(f'config not found: {path}')
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))

    if 'optuna' not in cfg:
        raise SystemExit(f'{path.name}: no `optuna:` block -- this script reads the '
                         f'same file as tune.py, under its own key')
    opt = cfg['optuna']
    train_cfg = dict(cfg.get('train') or {})

    # Overrides applied, then null-valued keys dropped so Ultralytics' own
    # defaults apply -- the same filter tune.py:105 uses on tune_args.
    train_cfg.update(opt.get('train_overrides') or {})
    train_cfg = {k: v for k, v in train_cfg.items() if v is not None}

    # The one that silently destroys a search rather than failing. Tuner needs
    # resume=true; a per-trial model.train() with it resumes from the PREVIOUS
    # trial's last.pt, so trial N trains from trial N-1's weights and every
    # measurement is contaminated. Loud, because it produces plausible numbers.
    if train_cfg.get('resume'):
        raise SystemExit(
            'train.resume is true. That is required by tune.py (Tuner resumes a '
            'search from it) and CORRUPTS this one: every trial would resume from '
            "the previous trial's last.pt instead of the pretrained checkpoint. "
            'Set `optuna.train_overrides.resume: null` in tune.yaml.')

    # Relative dataset paths resolve against codebase/, matching tune.py:72-73.
    if train_cfg.get('data') and not os.path.isabs(train_cfg['data']):
        train_cfg['data'] = str(CODEBASE / train_cfg['data'])

    space = build_space(cfg['space'], opt)
    return cfg, opt, train_cfg, space


def build_space(raw, opt):
    """{name: (low, high, kind)} for the genes this search will vary.

    Ranges come from tune.yaml's `space` block -- the same one tune.py uses -- and
    `optuna.include` selects a subset of them. Two searches over one set of bounds
    means widening a range for one widens it for both, and neither can drift.
    """
    include = opt.get('include') or list(raw)
    unknown = [g for g in include if g not in raw]
    if unknown:
        raise SystemExit(f'optuna.include names genes absent from `space`: {unknown}')

    log_names = set(opt.get('log') or ())
    int_names = set(opt.get('int') or ())

    space = {}
    for name in include:
        bounds = raw[name]
        # Entries are [min, max] or [min, max, gain]. `gain` is the genetic
        # tuner's log-normal mutation scale and has no meaning to Optuna, so the
        # third element is dropped rather than misread as a bound.
        low, high = float(bounds[0]), float(bounds[1])
        if name in int_names:
            space[name] = (low, high, 'int')
        elif name in log_names:
            # log sampling is undefined at zero; nudge a 0.0 floor up rather than
            # silently falling back to uniform, which would change the search.
            if low <= 0:
                low = 1e-6
                LOGGER.warning(f'[optuna] {name}: log range starts at 0, clamped to {low}')
            space[name] = (low, high, 'log')
        else:
            space[name] = (low, high, 'float')
    return space


def suggest(trial, space, epochs):
    """One configuration drawn from the space."""
    hyp = {}
    for name, (low, high, kind) in space.items():
        if kind == 'int':
            # close_mosaic disables mosaic for the final N epochs, so N >= epochs
            # would disable it for the whole run -- a different experiment.
            hyp[name] = trial.suggest_int(name, int(low), min(int(high), epochs - 1))
        elif kind == 'log':
            hyp[name] = trial.suggest_float(name, low, high, log=True)
        else:
            hyp[name] = trial.suggest_float(name, low, high)
    return hyp


# ---------------------------------------------------------------------------
# Runtime environment
# ---------------------------------------------------------------------------

def resolve_device():
    """The GPU index to train on, or a hard failure.

    Under SLURM one array task is granted one GPU and CUDA_VISIBLE_DEVICES is
    masked to it, so device 0 is that GPU. Mapping SLURM_LOCALID onto a device
    index would index into an ALREADY-masked list and pick the wrong card.

    The failure is deliberate and loud: Ultralytics falls back to CPU when no GPU
    is visible, which on a 36 h allocation means burning the whole walltime to
    produce nothing. A crash in the first second is strictly better.
    """
    n = torch.cuda.device_count()
    if n == 0:
        raise SystemExit(
            'no CUDA device visible -- refusing to train on CPU.\n'
            f'  CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)")}\n'
            '  On Roihu the login node has no GPU; this must run under srun/sbatch '
            'with --gres=gpu:gh200:N.')
    if n == 1:
        return 0
    return int(os.environ.get('SLURM_LOCALID', 0)) % n


def resolve_worker(args):
    """This process's worker id, from SLURM when it is there."""
    if args.worker is not None:
        return int(args.worker)
    return int(os.environ.get('SLURM_ARRAY_TASK_ID', 0))


def remaining_seconds(opt, margin_min=None):
    """Seconds of walltime left to START trials in, or None if unbounded.

    Optuna checks its timeout only BETWEEN trials, so the margin has to exceed one
    whole trial -- K folds, not one train -- or the last trial is SIGKILLed
    mid-flight and left permanently RUNNING in the study.

    The margin is capped at half the allocation. The configured default is sized
    for a 5-fold 100-epoch trial (~30 min); applied unchanged to a short
    calibration job it exceeds the entire walltime, and the worker correctly but
    uselessly declines to start anything. Half is the most that can be reserved
    while still leaving room to run.
    """
    end = os.environ.get('SLURM_JOB_END_TIME')
    if not end:
        return None
    start = float(os.environ.get('SLURM_JOB_START_TIME') or time.time())
    if margin_min is None:
        margin_min = float(opt.get('worker', {}).get('safety_margin_min', 30))
    margin = margin_min * 60
    budget = float(end) - start
    if margin > budget / 2:
        margin = budget / 2
        LOGGER.warning(f'[optuna] safety margin {margin_min:g} min exceeds half the '
                       f'{budget / 60:.0f} min allocation; capped at '
                       f'{margin / 60:.1f} min')
    return max(float(end) - time.time() - margin, 0.0)


def n_folds_for(opt):
    """K, for sizing the pruner -- 1 in single mode, else the folds on disk.

    Read from disk rather than from config because kfold_split.py -k is what
    actually determines it, and a pruner sized for the wrong K silently degrades
    into a no-op (see build_pruner).
    """
    if (opt.get('objective', {}) or {}).get('mode') != 'folds':
        return 1
    try:
        return len(discover_folds(CODEBASE / 'data' / 'folds')) or 5
    except Exception:                               # noqa: BLE001
        return 5


def discover_folds(folds_dir):
    """[(index, data.yaml)] for every fold_i kfold_split.py materialised.

    Copied from kfold/kfold_train.py:171-185 rather than imported: importing it
    pulls in train.py, whose module-level code mutates the environment. Read from
    disk rather than from a `k:` setting so the two cannot disagree.
    """
    folds = []
    for d in sorted(Path(folds_dir).glob('fold_*'),
                    key=lambda p: int(p.name.split('_')[1])):
        yml = d / 'data.yaml'
        if yml.exists():
            folds.append((int(d.name.split('_')[1]), yml))
    if not folds:
        raise SystemExit(f'no folds under {folds_dir} -- run '
                         f'`python kfold/kfold_split.py -k 5` first')
    return folds


# ---------------------------------------------------------------------------
# Storage and study
# ---------------------------------------------------------------------------

def study_dir(opt):
    d = opt.get('dir', 'run/tune-optuna')
    root = Path(d) if os.path.isabs(d) else (CODEBASE / d)
    return root / opt['study']


def make_storage(opt):
    """JournalStorage over a symlink-locked file. Not SQLite.

    Optuna's own docs warn against SQLite on NFS-style filesystems, and Roihu's
    /scratch is Lustre. JournalFileSymlinkLock builds its lock out of os.symlink,
    which is atomic there, so N workers on N nodes can append safely.
    """
    sdir = study_dir(opt)
    sdir.mkdir(parents=True, exist_ok=True)
    journal = sdir / 'journal.log'
    return JournalStorage(JournalFileBackend(str(journal),
                                             JournalFileSymlinkLock(str(journal))))


def build_sampler(opt, worker):
    s = opt.get('sampler', {}) or {}
    if (s.get('type') or 'tpe').lower() != 'tpe':
        raise SystemExit(f'unsupported sampler.type: {s.get("type")}')
    seed = s.get('seed')
    return optuna.samplers.TPESampler(
        n_startup_trials=int(s.get('n_startup_trials', 32)),
        multivariate=bool(s.get('multivariate', True)),
        group=bool(s.get('group', True)),
        # Without this every worker fits the same model to the same completed
        # history and proposes the same argmax, so N GPUs evaluate ~1 config.
        constant_liar=bool(s.get('constant_liar', True)),
        # NOTE on pruned trials: fold-pruning leaves only ~30 of 100 trials
        # COMPLETE, which would matter a great deal if TPE fitted on completions
        # alone. It does not. Optuna >=4 hard-codes
        # `states = (COMPLETE, PRUNED)` in _tpe/sampler.py, so pruned trials
        # enter the model at their last reported fold mean; the old
        # `consider_pruned_trials` flag was removed in 4.0 precisely because that
        # became unconditional. Passing it raises TypeError on 4.9.
        #
        # Per-worker seed, deliberately. A shared seed recreates the collision
        # constant_liar exists to prevent.
        seed=None if seed is None else int(seed) + worker,
    )


def build_pruner(opt, n_folds=None):
    """The pruner, with defaults that follow the STEP UNIT of the objective.

    This is the one place where the two objective modes need different numbers,
    because `step` means different things:

      single mode -- step is an EPOCH. tuning.md §3 scored 46 full-length trials
        at each epoch against their own final fitness: rho 0.196 at epoch 10,
        0.507 at 50, 0.668 at 70. An early cut kills good trials, so warmup
        stays >= 50 and pruning is close to a wash. Hence `enabled: false`.

      folds mode -- step is a FOLD INDEX, 0..K-1, and each one is a COMPLETE
        measurement rather than a partial one. Pruning is cheap here and it is
        what makes the search affordable.

    Carrying single-mode defaults into folds mode is not conservative, it is
    inert: n_warmup_steps=50 against a maximum step of 4 never fires, so the
    search pays full price while appearing to prune. That silent no-op is why
    the folds branch overrides rather than inherits, and why it warns.
    """
    p = opt.get('pruner', {}) or {}
    if not p.get('enabled'):
        return optuna.pruners.NopPruner()
    folds_mode = (opt.get('objective', {}) or {}).get('mode') == 'folds'

    if folds_mode:
        K = int(n_folds or 5)
        # Prune from the first fold on: simulation over the measured FOLD_STD
        # (see roihu/optuna_search.md §2) puts the regret of doing so at <=0.0002
        # mAP50-95 while halving the bill.
        warmup = int(p.get('n_warmup_steps_folds', 0))
        interval = int(p.get('interval_steps_folds', 1))
        if warmup >= K - 1:
            LOGGER.warning(
                f'[optuna] pruner.n_warmup_steps_folds={warmup} with K={K} folds '
                f'can never fire (max step is {K - 1}); pruning is a no-op and the '
                f'search will cost full price. Use 0 or 1.')
        startup = int(p.get('n_startup_trials', 15))
    else:
        warmup = int(p.get('n_warmup_steps', 50))
        interval = int(p.get('interval_steps', 10))
        startup = int(p.get('n_startup_trials', 20))
        if warmup < 50:
            LOGGER.warning(f'[optuna] pruner.n_warmup_steps={warmup} < 50. tuning.md '
                           f'§3 measures rank correlation to final fitness at only '
                           f'0.196 (epoch 10) and 0.507 (epoch 50) -- an early cut '
                           f'discards good trials.')

    pct = p.get('percentile')
    if pct is not None and float(pct) != 50.0:
        return optuna.pruners.PercentilePruner(
            float(pct), n_startup_trials=startup,
            n_warmup_steps=warmup, interval_steps=interval)
    return optuna.pruners.MedianPruner(
        n_startup_trials=startup, n_warmup_steps=warmup, interval_steps=interval)


def get_study(opt, storage, worker=0, n_folds=None):
    """Create or join the one study, tolerating a simultaneous-start collision.

    load_if_exists alone is not airtight when a whole array lands in the same
    second: two workers can both replay a journal that has no CREATE_STUDY record
    yet and both append one. The retry is jittered rather than fixed so a
    collision does not simply repeat in lockstep. `--create-only` on the login
    node before submitting removes the race entirely.
    """
    last = None
    for attempt in range(5):
        try:
            return optuna.create_study(
                study_name=opt['study'], storage=storage, direction='maximize',
                load_if_exists=True, sampler=build_sampler(opt, worker),
                pruner=build_pruner(opt, n_folds))
        except Exception as e:                      # noqa: BLE001 -- retried below
            last = e
            time.sleep(1.0 + random.random() * 3.0)
            LOGGER.warning(f'[optuna] create/load attempt {attempt + 1} failed: {e}')
    raise SystemExit(f'could not create or load study {opt["study"]!r}: {last}')


def fail_stale_running(study):
    """Mark permanently-RUNNING trials failed, and report how many.

    JournalStorage has no heartbeat, so a trial killed by walltime stays RUNNING
    forever. That matters beyond tidiness: constant_liar treats every RUNNING
    trial as an in-flight point to steer away from, so stale ones permanently
    repel the sampler from whatever region they occupied.
    """
    stale = study.get_trials(deepcopy=False, states=(TrialState.RUNNING,))
    for t in stale:
        try:
            study.tell(t.number, state=TrialState.FAIL)
        except Exception as e:                      # noqa: BLE001
            LOGGER.warning(f'[optuna] could not fail stale trial {t.number}: {e}')
    return len(stale)


# ---------------------------------------------------------------------------
# W&B
# ---------------------------------------------------------------------------

def wandb_init(opt, trial, hyp, worker, extra=None):
    """One run per trial, grouped so the study reads as a single view.

    Returns a run object or None -- W&B never gets to fail a trial. Note the run
    OBJECT is what callers must log through: a fold trial runs K trains, and any
    stray finish() sets the wandb.run global to None while this handle stays
    valid. train.py:224-226 records what that cost the first time.
    """
    wb = (opt.get('wandb') or {})
    try:
        return wandb.init(
            project=wb.get('project', 'RoadSight-optuna'),
            name=f'trial-{trial.number:04d}',
            group=opt['study'],
            job_type=wb.get('job_type', 'optuna-trial'),
            tags=['optuna', str(opt.get('objective', {}).get('mode', 'single')),
                  f'worker{worker}'],
            config={**hyp, 'trial': trial.number, 'worker': worker,
                    'slurm_job': os.environ.get('SLURM_JOB_ID'),
                    **(extra or {})},
            mode=wb.get('mode', 'offline'),
            reinit=True)
    except Exception as e:                          # noqa: BLE001
        LOGGER.warning(f'[wandb] init failed, continuing untracked: {e}')
        return None


def wb_log(run, payload):
    if run is None:
        return
    try:
        run.log(payload)
    except Exception as e:                          # noqa: BLE001
        LOGGER.warning(f'[wandb] log failed: {e}')


def wb_finish(run):
    if run is None:
        return
    try:
        run.finish()
    except Exception as e:                          # noqa: BLE001
        LOGGER.warning(f'[wandb] finish failed: {e}')


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _purge(holder):
    """Drop every tracker callback from a model or trainer's callback dict."""
    n = 0
    for event, fns in holder.callbacks.items():
        keep = [f for f in fns
                if not getattr(f, '__module__', '').startswith(_NOISY_CALLBACKS)]
        n += len(fns) - len(keep)
        # Rebind rather than mutate: run_callbacks() is iterating one of these
        # lists right now, and it holds a reference to the old object.
        holder.callbacks[event] = keep
    return n


def _purge_trainer(trainer):
    """on_pretrain_routine_start hook -- the SECOND, load-bearing purge.

    Stripping the model's callbacks is not enough on its own. BaseTrainer.__init__
    does

        self.callbacks = _callbacks or callbacks.get_default_callbacks()
        callbacks.add_integration_callbacks(self)      # <-- re-adds them
        self.run_callbacks("on_pretrain_routine_start")

    so every integration is put back on the TRAINER after the model was cleaned.
    Measured, not theorised: a 5-trial smoke run left 9 experiment directories
    under codebase/runs/mlflow and a non-fatal MLflow traceback per fold.

    The re-add happens immediately before this event fires, which is what makes
    on_pretrain_routine_start the right place to undo it.
    """
    n = _purge(trainer)
    if n:
        LOGGER.info(f'[optuna] stripped {n} tracker callback(s) from the trainer')


def _quiet_integrations(model):
    """Strip Ultralytics' own tracker callbacks from THIS model instance.

    Not `settings.update({'wandb': False})`: SettingsManager persists to a single
    shared ~/.config/Ultralytics/settings.json, so N array tasks rewriting it race
    on a Lustre file AND silently change behaviour for train.py and kfold_train.py.
    Per-instance is both safer and narrower.

    Two things this prevents. Ultralytics' wb.on_train_end calls run.finish(),
    which in fold mode would close the trial's run after fold 0 and drop folds
    1..K-1 on the floor. And its auto-init names the project after the output
    PATH -- this account already carries three projects called
    `-media-ubuntu-ssd-github-roadsight-codebase-run-tune-...` from exactly that.

    This is the first of two passes; see _purge_trainer() for why one is not
    enough. Kept anyway because model.val() builds a validator, not a trainer,
    and never reaches the second.
    """
    _purge(model)


def _is_oom(e):
    return isinstance(e, torch.OutOfMemoryError) or any(s in str(e).lower() for s in _OOM)


def _release():
    torch.cuda.empty_cache()
    gc.collect()


def _epoch_recorder(curve, stamps=None):
    """on_fit_epoch_end callback appending this epoch's val mAP50-95.

    The objective is computed from THIS, not from the checkpoint. Reading fitness
    back out of best.pt is what forces Ultralytics' max-over-epochs definition;
    holding the curve lets `reduce` choose (see score_curve).

    `stamps` collects wall-clock time per epoch. Total-time/epochs is NOT the
    marginal cost of an epoch -- it folds in ~30 s of fixed startup (weights load,
    dataset scan, RAM cache, AMP check) that does not recur -- and extrapolating a
    100-epoch budget from it overstates the cost by nearly 2x.
    """
    def _record(trainer):
        v = (trainer.metrics or {}).get(METRIC_KEY)
        if v is not None:
            curve.append((int(trainer.epoch) + 1, float(v)))
            if stamps is not None:
                stamps.append(time.time())
    return _record


def score_curve(curve, objective):
    """One number from an epoch curve, per objective.reduce."""
    if not curve:
        return float('nan')
    vals = [v for _, v in curve]
    how = objective.get('reduce', 'mean_last_n')
    if how == 'best':
        return float(max(vals))
    if how == 'mean_last_n':
        n = max(1, int(objective.get('last_n', 10)))
        return float(statistics.fmean(vals[-n:]))
    raise SystemExit(f'unknown objective.reduce: {how!r} (best | mean_last_n)')


def train_one(hyp, data, run_dir, train_cfg, opt, device):
    """One model.train(). Returns (score, curve, best_pt).

    Halves the batch and retries on CUDA OOM, the outer of the two layers
    train.py:292-310 describes: Ultralytics halves inside _do_train but only on
    the first epoch and only three times.
    """
    objective = opt.get('objective', {}) or {}
    batch = int(train_cfg.get('batch', 16))
    min_batch = int(train_cfg.get('min_batch', 4))
    # Ours and Ultralytics' respectively -- min_batch would raise if forwarded.
    kwargs = {k: v for k, v in train_cfg.items()
              if k not in ('model', 'data', 'batch', 'min_batch', 'device')}

    while True:
        curve, stamps = [], []
        t_start = time.time()
        try:
            model = YOLO(train_cfg.get('model', 'yolo11s.pt'))
            _quiet_integrations(model)
            model.add_callback('on_pretrain_routine_start', _purge_trainer)
            model.add_callback('on_fit_epoch_end', _epoch_recorder(curve, stamps))
            # Merged into ONE dict rather than passed as **kwargs, **hyp. tune.yaml's
            # train block carries seed values for Tuner's first iteration (lr0,
            # mosaic) whose names are also in the space, and Python raises
            # TypeError on a duplicate key across two double-splats instead of
            # letting the later one win. Merging first gives hyp precedence, which
            # is what a searched value has to have over a seed.
            model.train(data=str(data), project=str(run_dir.parent),
                        name=run_dir.name, exist_ok=True,
                        device=device, batch=batch, **{**kwargs, **hyp})
            best_pt = getattr(model.trainer, 'best', None)
            score = score_curve(curve, objective)
            # Marginal seconds per epoch from the gaps BETWEEN epoch-end stamps,
            # so fixed startup is excluded; median rather than mean because the
            # first gap still carries warmup. TIMING[-1] is read by --smoke.
            gaps = [b_ - a_ for a_, b_ in zip(stamps, stamps[1:])]
            TIMING.append({'total_s': time.time() - t_start, 'epochs': len(curve),
                           's_per_epoch': statistics.median(gaps) if gaps else None,
                           'startup_s': (stamps[0] - t_start) if stamps else None})
            del model
            _release()
            return score, curve, best_pt
        except Exception as e:
            _release()
            if not _is_oom(e) or batch <= min_batch:
                raise
            batch //= 2
            LOGGER.warning(f'[optuna] CUDA OOM at batch {batch * 2}, retrying at {batch}')


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

def make_objective(opt, train_cfg, space, device, worker, sdir):
    objective = opt.get('objective', {}) or {}
    mode = objective.get('mode', 'single')
    epochs = int(train_cfg.get('epochs', 100))

    if mode == 'folds':
        folds_dir = objective.get('folds_dir', 'data/folds')
        folds_dir = folds_dir if os.path.isabs(folds_dir) else (CODEBASE / folds_dir)
        datasets = discover_folds(folds_dir)
        wanted = set(objective.get('folds') or ())
        if wanted:
            datasets = [(i, y) for i, y in datasets if i in wanted]
    elif mode == 'single':
        datasets = [(None, train_cfg['data'])]
    else:
        raise SystemExit(f'unknown objective.mode: {mode!r} (single | folds)')

    def _objective(trial):
        hyp = suggest(trial, space, epochs)
        trial_dir = sdir / 'trials' / f'trial_{trial.number:04d}'
        run = wandb_init(opt, trial, hyp, worker,
                         extra={'objective_mode': mode,
                                'reduce': objective.get('reduce'),
                                'n_folds': len(datasets)})
        scores, curves, weights = [], {}, []
        started_at = time.time()
        try:
            for k, (fold, data) in enumerate(datasets):
                tag = 'single' if fold is None else f'fold_{fold}'
                s, curve, best_pt = train_one(hyp, data, trial_dir / tag,
                                              train_cfg, opt, device)
                if not math.isfinite(s):
                    # A diverged run is not information about the configuration's
                    # merit; recording it as a very low value would teach the
                    # sampler a shape that is not there.
                    trial.set_user_attr('nan', True)
                    raise optuna.TrialPruned()
                scores.append(s)
                curves[tag] = curve
                if best_pt:
                    weights.append(Path(best_pt))
                wb_log(run, {'fold_index': k, 'fold': fold if fold is not None else -1,
                             'fold/score': s, 'running_mean': statistics.fmean(scores)})

                # Fold-granular pruning. Cutting a config after 2 of 5 COMPLETE
                # folds is defensible in a way cutting it at epoch 10 is not
                # (tuning.md §3). Steps stay monotone: fold index only, never
                # mixed with epoch numbers.
                trial.report(statistics.fmean(scores), step=k)

                # Never on the LAST fold. The work is already bought by then, so
                # a cut there saves nothing and costs a full measurement: the
                # trial is recorded PRUNED, its value discarded, and it stops
                # counting toward the pruner's own reference distribution and the
                # importance analysis. Observed in the calibration run -- one
                # trial ran all 5 folds and was still thrown away.
                if k < len(datasets) - 1 and trial.should_prune():
                    raise optuna.TrialPruned()

            value = statistics.fmean(scores)
            trial.set_user_attr('fold_scores', scores)
            trial.set_user_attr('fold_std',
                                float(statistics.stdev(scores)) if len(scores) > 1 else 0.0)
            trial.set_user_attr('weights', [str(w) for w in weights])
            if run is not None:
                try:
                    run.summary.update({'objective': value, 'n_folds': len(scores)})
                except Exception:                   # noqa: BLE001
                    pass
            return value
        finally:
            # Curves to disk, never into set_user_attr: every process start
            # replays the whole journal, and 100 trials x 5 folds x 100 epochs of
            # floats in there would make that replay the slowest thing in the job.
            try:
                trial_dir.mkdir(parents=True, exist_ok=True)
                (trial_dir / 'curves.json').write_text(json.dumps({
                    'trial': trial.number,
                    'worker': worker,
                    # State as seen from INSIDE the objective: Optuna has not
                    # recorded the outcome yet at `finally` time, so infer it
                    # from how many folds actually ran.
                    'n_folds_run': len(scores),
                    'n_folds_total': len(datasets),
                    'pruned': len(scores) < len(datasets),
                    'started': started_at,
                    'duration_s': round(time.time() - started_at, 1),
                    'fold_timings': list(TIMING[-len(scores):]) if scores else [],
                    'hyp': hyp, 'scores': scores, 'curves': curves},
                    indent=2), encoding='utf-8')
            except Exception as e:                  # noqa: BLE001
                LOGGER.warning(f'[optuna] could not write curves.json: {e}')
            wb_finish(run)

    return _objective


def export_trials(study, sdir):
    """Flatten the study to trials.csv + trials.json for offline analysis.

    The journal is the source of truth but is append-only and awkward to query,
    and the per-trial curves.json files are one-per-directory. Neither is a thing
    you can hand to pandas. This writes both a flat table (one row per trial, one
    column per hyperparameter) and the same content as JSON.

    PRUNED trials are included, with the fold count they reached. Excluding them
    would bias any analysis of the search: they are ~70% of the trials under fold
    pruning and they are exactly the low scores.
    """
    import csv as _csv

    rows, params = [], set()
    for t in study.trials:
        params.update(t.params)
    params = sorted(params)

    for t in study.trials:
        fs = t.user_attrs.get('fold_scores') or []
        if not fs and t.intermediate_values:
            # PRUNED trials never reach the set_user_attr on the completion path,
            # but the per-fold scores are recoverable exactly from the running
            # means the pruner was fed: fold_k = (k+1)*m_k - k*m_(k-1).
            # Without this every pruned row -- ~70% of a pruned search, and
            # precisely the low end of the distribution -- would read as empty.
            ms = [t.intermediate_values[k] for k in sorted(t.intermediate_values)]
            fs = [round((i + 1) * m - i * ms[i - 1], 6) if i else round(m, 6)
                  for i, m in enumerate(ms)]
        dur = None
        if t.datetime_start and t.datetime_complete:
            dur = round((t.datetime_complete - t.datetime_start).total_seconds(), 1)
        row = {
            'number': t.number,
            'state': t.state.name,
            'value': t.value,
            'n_folds_run': len(t.intermediate_values),
            'fold_scores': json.dumps(fs),
            'fold_std': t.user_attrs.get('fold_std'),
            'nan': bool(t.user_attrs.get('nan', False)),
            'duration_s': dur,
            'start': t.datetime_start.isoformat() if t.datetime_start else None,
            # running fold mean at each step -- the series the pruner acted on
            'intermediate': json.dumps({int(k): v for k, v
                                        in t.intermediate_values.items()}),
        }
        row.update({p: t.params.get(p) for p in params})
        rows.append(row)

    cols = ['number', 'state', 'value', 'n_folds_run', 'fold_scores', 'fold_std',
            'nan', 'duration_s', 'start', 'intermediate'] + params
    with open(sdir / 'trials.csv', 'w', newline='', encoding='utf-8') as fh:
        w = _csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    (sdir / 'trials.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')

    done = sum(r['state'] == 'COMPLETE' for r in rows)
    pruned = sum(r['state'] == 'PRUNED' for r in rows)
    folds = sum(r['n_folds_run'] for r in rows)
    return {'trials': len(rows), 'complete': done, 'pruned': pruned,
            'fold_trains': folds,
            'fold_trains_if_unpruned': len(rows) * 5,
            'gpu_hours_est': None}


def cleanup_weights(study, opt, sdir):
    """Delete checkpoints outside the top-k by objective value.

    tuner.cleanup: false is right for Tuner, which writes one checkpoint per
    trial. Here it is trials x folds: 100 x 5 x ~38 MB is ~19 GB, and 300 x 5 is
    ~57 GB, on a 250 GB quota shared with everything else.
    """
    if not opt.get('cleanup', True):
        return 0
    keep = int(opt.get('keep_top_k', 5))
    done = [t for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
            if t.value is not None]
    survivors = {t.number for t in sorted(done, key=lambda t: t.value, reverse=True)[:keep]}
    freed = 0
    for t in done:
        if t.number in survivors:
            continue
        d = sdir / 'trials' / f'trial_{t.number:04d}'
        for w in d.glob('*/weights'):
            if w.is_dir():
                freed += sum(f.stat().st_size for f in w.rglob('*') if f.is_file())
                shutil.rmtree(w, ignore_errors=True)
    return freed


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def untuned_reference(model_name):
    """{mAP50, mAP50-95} for this model's untuned model-zoo entry on test.

    Copied from tune.py:130-138, NOT imported: tune.py has no main() -- its lines
    60-108 execute at import and would launch a 300-trial genetic search. Read
    rather than hardcoded so it cannot go stale when train.model changes.
    """
    p = CODEBASE / 'run/recipe' / Path(model_name).stem / 'eval.json'
    if not p.exists():
        return None
    doc = json.loads(p.read_text(encoding='utf-8'))
    block = doc['splits']['test']
    block = block.get('metrics', block)          # two eval.json layouts ship
    row = block.get(doc.get('primary_head')) or next(iter(block.values()))
    return {'mAP50': row['mAP50'], 'mAP50-95': row['mAP50-95']}


def describe(study, opt):
    """Counts by state, for --create-only and end-of-worker logging."""
    ts = study.get_trials(deepcopy=False)
    n = {s.name.lower(): sum(1 for t in ts if t.state == s) for s in TrialState}
    return f'{len(ts)} trials (' + ' '.join(f'{k}={v}' for k, v in n.items() if v) + ')'


def finalize(opt, train_cfg, args):
    """Study-level summary: importances, best config, the honest caveat.

    A separate invocation rather than something array task 0 does at the end --
    task 0 cannot know whether the other N-1 workers have finished, and if it dies
    the summary dies with it.
    """
    storage = make_storage(opt)
    study = get_study(opt, storage)
    sdir = study_dir(opt)

    stale = fail_stale_running(study)
    if stale:
        print(f'marked {stale} stale RUNNING trial(s) FAILED')

    done = [t for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
            if t.value is not None]
    if not done:
        raise SystemExit(f'{describe(study, opt)} -- no completed trial to summarise')

    freed = cleanup_weights(study, opt, sdir)
    if freed:
        print(f'cleanup freed {freed / 2**30:.1f} GiB of checkpoints')

    best = study.best_trial
    values = sorted(t.value for t in done)
    median = statistics.median(values)

    # fANOVA is the default; PedANOVA is a second opinion with different
    # assumptions. Agreement between them is worth more than either alone, and
    # this is tuning.md §2.3's one-off gene-effect check made standing.
    importances = {}
    for label, evaluator in (('fanova', None),
                             ('pedanova', optuna.importance.PedAnovaImportanceEvaluator())):
        try:
            importances[label] = {
                k: float(v) for k, v in optuna.importance.get_param_importances(
                    study, evaluator=evaluator).items()}
        except Exception as e:                      # noqa: BLE001
            LOGGER.warning(f'[optuna] {label} importances unavailable: {e}')

    objective = opt.get('objective', {}) or {}
    n_folds = len(best.user_attrs.get('fold_scores') or [1])
    # The threshold the result has to clear to mean anything. A K-fold mean has
    # noise FOLD_STD/sqrt(K); a single split falls back to the sweep's own floor.
    floor = FOLD_STD / math.sqrt(n_folds) if objective.get('mode') == 'folds' else NOISE_FLOOR

    print(f'\n=== {opt["study"]} ===')
    print(f'{describe(study, opt)}')
    print(f'best trial {best.number}: {best.value:.5f}  (median {median:.5f})')
    for k, v in sorted(best.params.items()):
        print(f'   {k:<16} {v!r}')
    if best.user_attrs.get('fold_scores'):
        fs = best.user_attrs['fold_scores']
        print(f'   folds: ' + ' '.join(f'{s:.4f}' for s in fs)
              + f'   std {best.user_attrs.get("fold_std", 0.0):.4f}')

    spread = best.value - median
    if spread < floor:
        print(f'\nNOTE: best - median = {spread:.4f}, inside the {floor:.4f} noise floor '
              f'for this objective. tuning.md §2.2 measured the previous search at '
              f'best-of-N indistinguishable from random; treat a gap this size as '
              f'unproven and confirm with kfold/kfold_tuning_paired.py.')

    if importances:
        print('\nparameter importance (fanova):')
        for k, v in list(importances.get('fanova', {}).items())[:10]:
            print(f'   {k:<16} {v:.3f}')

    # best_hyperparameters.yaml under the name Tuner writes, so kfold.yaml's
    # provenance check and anything else downstream reads it unchanged.
    (sdir / 'best_hyperparameters.yaml').write_text(
        yaml.safe_dump(best.params, sort_keys=True), encoding='utf-8')
    summary = {
        'study': opt['study'],
        'model': train_cfg.get('model'),
        'objective': {**objective, 'n_folds': n_folds},
        'n_trials': {s.name.lower(): sum(1 for t in study.get_trials(deepcopy=False)
                                         if t.state == s) for s in TrialState},
        'best': {'trial': best.number, 'value': best.value, 'params': best.params,
                 'fold_scores': best.user_attrs.get('fold_scores'),
                 'fold_std': best.user_attrs.get('fold_std')},
        'median': median, 'noise_floor': floor,
        'clears_noise_floor': bool(spread >= floor),
        'importances': importances,
        'untuned_reference': untuned_reference(train_cfg.get('model', 'yolo11s.pt')),
    }
    stats = export_trials(study, sdir)
    print(f"  trials.csv / trials.json: {stats['trials']} rows "
          f"({stats['complete']} complete, {stats['pruned']} pruned), "
          f"{stats['fold_trains']} fold-trains run vs "
          f"{stats['fold_trains_if_unpruned']} unpruned")

    (sdir / 'study_summary.json').write_text(json.dumps(summary, indent=2),
                                             encoding='utf-8')
    print(f'\nwritten: {sdir / "best_hyperparameters.yaml"}')
    print(f'         {sdir / "study_summary.json"}')

    if (opt.get('wandb') or {}).get('summary_run', True) and not args.no_wandb:
        log_summary_run(opt, summary, sdir)


def log_summary_run(opt, summary, sdir):
    """One study-level W&B run, the kfold_train.py:577-606 pattern."""
    wb = opt.get('wandb') or {}
    try:
        with wandb.init(project=wb.get('project', 'RoadSight-optuna'),
                        name=f'{opt["study"]}-summary', group=opt['study'],
                        job_type='optuna-summary', tags=['optuna', 'summary'],
                        mode=wb.get('mode', 'offline'), reinit=True) as run:
            run.summary.update({
                'best/value': summary['best']['value'],
                'best/trial': summary['best']['trial'],
                'median': summary['median'],
                'noise_floor': summary['noise_floor'],
                'clears_noise_floor': summary['clears_noise_floor'],
                **{f'best/param/{k}': v for k, v in summary['best']['params'].items()},
            })
            for label, imp in (summary.get('importances') or {}).items():
                if imp:
                    run.log({f'importance/{label}': wandb.Table(
                        columns=['parameter', 'importance'],
                        data=[[k, v] for k, v in imp.items()])})
            art = wandb.Artifact(f'{opt["study"]}-study', type='optuna-study')
            for name in ('study_summary.json', 'best_hyperparameters.yaml', 'journal.log'):
                p = sdir / name
                if p.exists():
                    art.add_file(str(p))
            run.log_artifact(art)
    except Exception as e:                          # noqa: BLE001
        LOGGER.warning(f'[wandb] summary run failed: {e}')


def verify(opt, train_cfg, args):
    """Retrain the winning config on the full train split, then score val and test.

    tune.py:141-178 re-scores the tuner's OWN best.pt, which does not transfer
    here: a fold-averaged winner has K checkpoints and none of them trained on the
    full training split. The configuration is the result of this search, not any
    one checkpoint, so the honest verification retrains it once.

    Test is used ONLY here, once, after the search has fully finished -- never as
    an optimisation target.
    """
    storage = make_storage(opt)
    study = get_study(opt, storage)
    sdir = study_dir(opt)
    device = resolve_device()

    best = study.best_trial
    print(f'retraining trial {best.number} ({best.value:.5f}) on the full train split')
    out = sdir / 'verify'
    score, curve, best_pt = train_one(best.params, train_cfg['data'], out / 'train',
                                      train_cfg, opt, device)
    if not best_pt or not Path(best_pt).exists():
        raise SystemExit('retrain produced no checkpoint')

    print(f"\n{'split':<6}{'mAP50':>9}{'mAP50-95':>10}{'P':>8}{'R':>8}")
    result = {}
    for split in ('val', 'test'):
        m = YOLO(str(best_pt))
        _quiet_integrations(m)
        r = m.val(data=train_cfg['data'], split=split, device=device, plots=False,
                  verbose=False, project=str(out), name=f'verify-{split}', exist_ok=True)
        result[split] = {'mAP50': float(r.box.map50), 'mAP50-95': float(r.box.map),
                         'precision': float(r.box.mp), 'recall': float(r.box.mr)}
        print(f'{split:<6}{r.box.map50:>9.4f}{r.box.map:>10.4f}'
              f'{r.box.mp:>8.3f}{r.box.mr:>8.3f}')
        del m
        _release()

    baseline = untuned_reference(train_cfg.get('model', 'yolo11s.pt'))
    if baseline is None:
        print('\nWARNING: no untuned reference under run/recipe -- run the model-zoo '
              'recipe for this model first.')
    else:
        d50 = result['test']['mAP50'] - baseline['mAP50']
        d = result['test']['mAP50-95'] - baseline['mAP50-95']
        print(f'\nvs untuned (test): mAP50 {baseline["mAP50"]:.4f} -> '
              f'{result["test"]["mAP50"]:.4f} ({d50:+.4f}) | mAP50-95 '
              f'{baseline["mAP50-95"]:.4f} -> {result["test"]["mAP50-95"]:.4f} ({d:+.4f})')
        if max(abs(d50), abs(d)) < NOISE_FLOOR:
            print(f'NOTE: |delta| is inside the {NOISE_FLOOR} split-to-split standard '
                  'deviation. Treat a gain this size as unproven without repeated '
                  'seeds or k-fold.')
        result['delta_vs_untuned'] = {'mAP50': d50, 'mAP50-95': d}

    result['trial'] = best.number
    result['params'] = best.params
    (sdir / 'verify.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'\nwritten to {sdir / "verify.json"}')


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', default=None, help='path to tune.yaml')
    ap.add_argument('--worker', type=int, default=None,
                    help='worker id (default: $SLURM_ARRAY_TASK_ID, else 0)')
    ap.add_argument('--n-trials', type=int, default=None,
                    help='trials this PROCESS runs before exiting')
    ap.add_argument('--mode', choices=('single', 'folds'), default=None,
                    help='override objective.mode')
    ap.add_argument('--epochs', type=int, default=None, help='override train.epochs')
    ap.add_argument('--create-only', action='store_true',
                    help='create or load the study, print its state, exit (pre-flight)')
    ap.add_argument('--export', action='store_true',
                    help='write trials.csv/trials.json and exit; read-only, '
                         'safe to run while the search is still going')
    ap.add_argument('--finalize', action='store_true',
                    help='importances, summary and cleanup; run once after the array')
    ap.add_argument('--verify', action='store_true',
                    help='retrain the best config and score it on val and test')
    ap.add_argument('--safety-margin-min', type=float, default=None,
                    help='override optuna.worker.safety_margin_min (minutes of '
                         'walltime to leave unused); capped at half the allocation')
    ap.add_argument('--study', default=None,
                    help='override optuna.study (a different name = a separate search)')
    ap.add_argument('--smoke', action='store_true',
                    help='calibration run: few epochs, into a separate -smoke study, '
                         'reports measured s/epoch')
    ap.add_argument('--no-wandb', action='store_true', help='disable W&B entirely')
    args = ap.parse_args()

    cfg, opt, train_cfg, space = load_config(args.config)

    if args.mode:
        opt.setdefault('objective', {})['mode'] = args.mode
    if args.epochs:
        train_cfg['epochs'] = args.epochs
    if args.no_wandb:
        opt.setdefault('wandb', {})['mode'] = 'disabled'
    if args.study:
        opt['study'] = args.study
    if args.smoke:
        # Cheap end-to-end proof, sized for the 15-minute gputest partition.
        train_cfg['epochs'] = args.epochs or 10
        opt.setdefault('objective', {})['mode'] = args.mode or 'single'
        opt['cleanup'] = True
        # A SEPARATE study, and this is not cosmetic. Smoke trials run at a
        # fraction of the real epoch budget, so their objective values are not
        # comparable to a real trial's. Writing them into the real study would
        # seed TPE with a dozen fake observations and bias the whole search --
        # silently, because the numbers look perfectly plausible.
        if not args.study:
            opt['study'] = f'{opt["study"]}-smoke'

    if args.create_only:
        storage = make_storage(opt)
        study = get_study(opt, storage)
        print(f'study {opt["study"]!r} at {study_dir(opt)}')
        print(f'  {describe(study, opt)}')
        if study.trials and any(t.state == TrialState.COMPLETE for t in study.trials):
            print(f'  best so far: {study.best_value:.5f} (trial {study.best_trial.number})')
        return

    if args.export:
        # Deliberately read-only and safe to run WHILE the search is live: it
        # replays the journal and writes two files, touching no study state.
        # --finalize is not safe that way (it fails stale RUNNING trials and
        # deletes checkpoints), so mid-search analysis goes through here.
        storage = make_storage(opt)
        study = get_study(opt, storage)
        sdir = study_dir(opt)
        stats = export_trials(study, sdir)
        print(f'{sdir}/trials.csv')
        print(f'{sdir}/trials.json')
        print(f"  {stats['trials']} trials: {stats['complete']} complete, "
              f"{stats['pruned']} pruned")
        print(f"  {stats['fold_trains']} fold-trains run "
              f"(unpruned would be {stats['fold_trains_if_unpruned']})")
        return

    if args.finalize:
        return finalize(opt, train_cfg, args)
    if args.verify:
        return verify(opt, train_cfg, args)

    # --- search worker ------------------------------------------------------
    worker = resolve_worker(args)
    device = resolve_device()
    LOGGER.info(f'[optuna] worker {worker} on cuda:{device} '
                f'({torch.cuda.get_device_name(device)}) '
                f'CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)")}')

    storage = make_storage(opt)
    study = get_study(opt, storage, worker, n_folds=n_folds_for(opt))
    sdir = study_dir(opt)
    objective = make_objective(opt, train_cfg, space, device, worker, sdir)

    # --smoke defaults to one trial per worker; the array width sets the total.
    default_trials = 1 if args.smoke else int(
        opt.get('worker', {}).get('trials_per_process', 25))
    n_trials = args.n_trials or default_trials
    total = int(opt.get('trials', 100))
    started = time.time()

    # The sbatch loop respawns this process every trials_per_process trials to bound
    # Ultralytics' module-level state growth, so it needs to tell "recycled, run
    # again" from "stop". EXIT_DONE is the second; see roihu/tune_optuna.sbatch.
    left = remaining_seconds(opt, args.safety_margin_min)
    if left is not None and left <= 0:
        print(f'worker {worker}: inside the walltime safety margin, not starting a trial')
        sys.exit(EXIT_DONE)

    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=left,
        # One OOM or one broken config fails its own trial; it must not take the
        # worker down and leave a GPU idle for the rest of the allocation.
        catch=(Exception,),
        gc_after_trial=True,
        # Counting completions alone silently overruns the budget once pruning
        # is on: a pruned trial still burned a fold-train but would not count, so
        # `trials: 100` would keep starting trials until 100 SURVIVED -- roughly
        # 330 starts at the measured completion rate, i.e. 3x the money.
        callbacks=[optuna.study.MaxTrialsCallback(total, states=BUDGET_STATES)],
    )

    elapsed = time.time() - started
    print(f'worker {worker} done in {elapsed / 60:.1f} min -- {describe(study, opt)}')

    if args.smoke:
        # The numbers every budget estimate in roihu/optuna_search.md hangs off.
        # Reported from the marginal per-epoch rate plus fixed startup, because
        # wall/epochs conflates the two and overstates a 100-epoch train badly:
        # at 10 smoke epochs the ~30 s of startup is a third of the measurement.
        rates = [t['s_per_epoch'] for t in TIMING if t.get('s_per_epoch')]
        starts = [t['startup_s'] for t in TIMING if t.get('startup_s')]
        if not rates:
            print('\nCALIBRATION: no completed epochs to measure')
        else:
            sec = statistics.median(rates)
            start = statistics.median(starts) if starts else 0.0
            folds = len(TIMING)
            target = int((cfg.get('train') or {}).get('epochs', 100))
            per_train = start + sec * target
            print(f'\nCALIBRATION on {torch.cuda.get_device_name(device)} '
                  f'({folds} fold-trains, {elapsed:.0f}s wall)')
            print(f'  marginal      {sec:.2f} s/epoch')
            print(f'  fixed startup {start:.0f} s per fold-train')
            print(f'  => a {target}-epoch fold-train is ~{per_train / 60:.1f} min '
                  f'= {per_train / 3600 * 200:.0f} BU')
            for k in (2, 5):
                trial = per_train * k
                print(f'  => {k}-fold trial ~{trial / 60:.0f} min; 100 trials = '
                      f'{trial * 100 / 3600:.0f} GPU-h = '
                      f'{trial * 100 / 3600 * 200:,.0f} BU')
            print('  (Roihu bills 200 BU/GPU-h; check `csc-projects` for the balance)')

    trials = study.get_trials(deepcopy=False)
    failed = sum(1 for t in trials if t.state == TrialState.FAIL)
    if failed and failed / max(len(trials), 1) > 0.1:
        # FAILed trials are invisible to TPE, so a systematically-failing region
        # gets resampled forever rather than avoided.
        LOGGER.warning(f'[optuna] {failed} FAILED trials (>10%). TPE cannot see '
                       f'failures, so it will keep proposing that region -- check '
                       f'the logs before spending more of the allocation.')

    # BUDGET_STATES, the same set MaxTrialsCallback used above -- see its
    # definition for what happens when these two disagree.
    counted = sum(1 for t in trials if t.state in BUDGET_STATES)
    if args.smoke or counted >= total:
        print(f'global budget met ({counted}/{total} started; '
              f'{sum(1 for t in trials if t.state == TrialState.COMPLETE)} complete)'
              if not args.smoke else 'smoke run complete')
        sys.exit(EXIT_DONE)
    # Fall off the end with status 0: recycled, the sbatch loop starts a fresh one.


if __name__ == '__main__':
    main()
