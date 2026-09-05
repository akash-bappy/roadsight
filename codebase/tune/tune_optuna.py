"""RoadSight hyperparameter search. Config lives in tune.yaml.

One driver, one config, three stages -- and every step below is a separate
invocation that can be run on its own, resumed, or skipped. Nothing is implicit:
no step runs another. tune/todo.md is the plan these implement.

  STAGE 1 -- Plackett-Burman screening: which of the 25 factors matter at all?
    python tune/tune_optuna.py --pb-design      # build the design, write it, exit (CPU)
    python tune/tune_optuna.py --pb-screen      # train this process rows (GPU)
    python tune/tune_optuna.py --pb-analyse     # effects, Lenth PSE, include: (CPU)

  STAGE 2 -- TPE over the factors stage 1 kept:
    python tune/tune_optuna.py --create-only    # pre-flight: seed the study (CPU)
    python tune/tune_optuna.py --worker 0       # one search worker (GPU)
    python tune/tune_optuna.py --export         # trials.csv/json, safe mid-search (CPU)
    python tune/tune_optuna.py --finalize       # importances + summary, after (CPU)

  STAGE 3 -- replication, selection, and the one test-split evaluation:
    python tune/tune_optuna.py --replicate      # top-k at a second seed (GPU)
    python tune/tune_optuna.py --replication-table   # rebuild the table (CPU)
    python tune/tune_optuna.py --verify --params <selected.yaml>   # val+test (GPU)

  Any stage, calibrated cheaply first:
    python tune/tune_optuna.py --smoke [--pb-screen]   # few epochs, separate study

The stages share this file because they share the measurement: train_one() and
score_curve() define J(theta), and a screened effect, a TPE trial value and a
replication run are the same number computed the same way. What they do NOT
share is the machinery around it -- a fixed design has no sampler, no pruner and
no journal -- which is why they are separate steps rather than one command.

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
import traceback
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


def fold_datasets(objective, train_cfg):
    """[(fold_or_None, data.yaml)] one configuration is scored over.

    The single place `objective.mode` is turned into an actual list of datasets,
    so the TPE objective and the PB screen cannot end up measuring J over
    different data while claiming to compute the same number.
    """
    mode = (objective or {}).get('mode', 'single')
    if mode == 'folds':
        folds_dir = objective.get('folds_dir', 'data/folds')
        folds_dir = folds_dir if os.path.isabs(folds_dir) else (CODEBASE / folds_dir)
        datasets = discover_folds(folds_dir)
        wanted = set(objective.get('folds') or ())
        if wanted:
            datasets = [(i, y) for i, y in datasets if i in wanted]
        return datasets
    if mode == 'single':
        return [(None, train_cfg['data'])]
    raise SystemExit(f'unknown objective.mode: {mode!r} (single | folds)')


def array_size(default=1):
    """How many array tasks share this job, for round-robin work splitting.

    The PB screen needs it and the search does not: a study hands out work
    through the shared journal, while a fixed design has to be divided up
    arithmetically because there is nothing to coordinate through.
    """
    n = os.environ.get('SLURM_ARRAY_TASK_COUNT')
    if n:
        return int(n)
    lo, hi = os.environ.get('SLURM_ARRAY_TASK_MIN'), os.environ.get('SLURM_ARRAY_TASK_MAX')
    if lo is not None and hi is not None:
        return int(hi) - int(lo) + 1
    return int(default)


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

def wandb_init(opt, name, hyp, worker, group=None, job_type=None, tags=(), extra=None):
    """One run per unit of work, grouped so a study or a screen reads as one view.

    Returns a run object or None -- W&B never gets to fail a trial. Note the run
    OBJECT is what callers must log through: a fold trial runs K trains, and any
    stray finish() sets the wandb.run global to None while this handle stays
    valid. train.py:224-226 records what that cost the first time.
    """
    wb = (opt.get('wandb') or {})
    try:
        run = wandb.init(
            project=wb.get('project', 'RoadSight-optuna'),
            name=name,
            group=group or opt['study'],
            job_type=job_type or wb.get('job_type', 'optuna-trial'),
            tags=list(tags) or ['optuna',
                                str(opt.get('objective', {}).get('mode', 'single')),
                                f'worker{worker}'],
            config={**hyp, 'worker': worker,
                    'slurm_job': os.environ.get('SLURM_JOB_ID'),
                    **(extra or {})},
            mode=wb.get('mode', 'offline'),
            reinit=True)
        run.define_metric('epoch')
        return run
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


def wb_summary(run, payload):
    if run is None:
        return
    try:
        run.summary.update(payload)
    except Exception as e:                          # noqa: BLE001
        LOGGER.warning(f'[wandb] summary update failed: {e}')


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


def _epoch_recorder(curve, stamps=None, wb_run=None, wb_metric=None):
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
            epoch = int(trainer.epoch) + 1
            value = float(v)
            curve.append((epoch, value))
            if wb_run is not None and wb_metric:
                wb_log(wb_run, {'epoch': epoch, wb_metric: value})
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


def train_one(hyp, data, run_dir, train_cfg, opt, device,
              wb_run=None, wb_metric=None):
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
            model.add_callback('on_fit_epoch_end',
                               _epoch_recorder(curve, stamps, wb_run, wb_metric))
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


def calibration_report(device_name, elapsed, target_epochs, unit_folds=(2, 5)):
    """The numbers every budget estimate in roihu/optuna_search.md hangs off.

    Reported from the marginal per-epoch rate PLUS fixed startup, because
    wall/epochs conflates the two and overstates a 100-epoch train badly: at 10
    smoke epochs the ~30 s of startup is a third of the measurement.
    """
    rates = [t['s_per_epoch'] for t in TIMING if t.get('s_per_epoch')]
    starts = [t['startup_s'] for t in TIMING if t.get('startup_s')]
    if not rates:
        print('\nCALIBRATION: no completed epochs to measure')
        return None
    sec = statistics.median(rates)
    start = statistics.median(starts) if starts else 0.0
    per_train = start + sec * target_epochs
    print(f'\nCALIBRATION on {device_name} '
          f'({len(TIMING)} fold-trains, {elapsed:.0f}s wall)')
    print(f'  marginal      {sec:.2f} s/epoch')
    print(f'  fixed startup {start:.0f} s per fold-train')
    print(f'  => a {target_epochs}-epoch fold-train is ~{per_train / 60:.1f} min '
          f'= {per_train / 3600 * 200:.0f} BU')
    for k in unit_folds:
        unit = per_train * k
        print(f'  => {k}-fold unit ~{unit / 60:.0f} min; 100 of them = '
              f'{unit * 100 / 3600:.0f} GPU-h = {unit * 100 / 3600 * 200:,.0f} BU')
    print(f'  => the 160 fold-trains of a 32-row PB screen = '
          f'{per_train * 160 / 3600:.0f} GPU-h = {per_train * 160 / 3600 * 200:,.0f} BU')
    print('  (Roihu bills 200 BU/GPU-h; check `csc-projects` for the balance)')
    return {'s_per_epoch': sec, 'startup_s': start, 'fold_train_s': per_train}


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

def make_objective(opt, train_cfg, space, device, worker, sdir):
    objective = opt.get('objective', {}) or {}
    mode = objective.get('mode', 'single')
    epochs = int(train_cfg.get('epochs', 100))

    datasets = fold_datasets(objective, train_cfg)

    def _objective(trial):
        hyp = suggest(trial, space, epochs)
        trial_dir = sdir / 'trials' / f'trial_{trial.number:04d}'
        run = wandb_init(opt, f'trial-{trial.number:04d}', hyp, worker,
                         extra={'trial': trial.number, 'objective_mode': mode,
                                'reduce': objective.get('reduce'),
                                'n_folds': len(datasets)})
        scores, curves, weights = [], {}, []
        started_at = time.time()
        try:
            for k, (fold, data) in enumerate(datasets):
                tag = 'single' if fold is None else f'fold_{fold}'
                try:
                    s, curve, best_pt = train_one(hyp, data, trial_dir / tag,
                                                  train_cfg, opt, device)
                except Exception as e:               # noqa: BLE001
                    # Ultralytics' own NaN-recovery (engine/trainer.py) already
                    # gave this fold three checkpoint-reload attempts before
                    # raising. Left uncaught, study.optimize()'s catch=(Exception,)
                    # still protects the worker, but marks the WHOLE trial FAILED
                    # rather than PRUNED -- FAILed trials are invisible to TPE
                    # (see the >10%-FAILED warning after study.optimize below), so
                    # a genuinely unstable region of the space gets resampled
                    # forever instead of learned. Pruning it explicitly, the same
                    # way an in-band NaN score already is below, keeps the
                    # information without teaching the sampler a fake value.
                    LOGGER.warning(f'[optuna] trial {trial.number} {tag} did not train: {e}')
                    trial.set_user_attr('nan', True)
                    raise optuna.TrialPruned()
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
# Stage 1: Plackett-Burman screening   (--pb-design / --pb-screen / --pb-analyse)
# ---------------------------------------------------------------------------
#
# WHY A SEPARATE STAGE, IN THE SAME FILE
# --------------------------------------
# TPE over 25 factors at 100 trials is under-determined -- tuning.md §5 lever 2.
# The screen answers the prior question ("which of the 25 move the objective at
# all?") with a fixed, balanced, 32-run design, and emits the `optuna.include`
# list stage 2 then searches. It reuses train_one() and score_curve() verbatim,
# so a screened effect and a TPE trial value are the same measurement J(theta);
# it does not reuse the study, the sampler or the pruner, because a fixed design
# has none of those.
#
# The three steps run independently and in this order:
#
#   --pb-design    CPU. Build the design, write design.json/design.csv, exit.
#   --pb-screen    GPU. Train the rows this process owns. Resumable, shardable.
#   --pb-analyse   CPU. Contrasts, Lenth PSE, half-normal plot, include: list.
#
# PRUNING IS NOT AVAILABLE HERE AND THAT IS DELIBERATE. Every effect estimate is
# a contrast over ALL N rows; dropping a row destroys the balance that makes the
# other 24 estimates unbiased. A screen either completes or is not analysed.


def pb_settings(cfg, opt, args=None):
    """The `pb:` block, defaulted off the `optuna:` block it shares a file with."""
    # None-valued keys dropped so `name: null` in tune.yaml means "take the
    # default", the same convention load_config() applies to train_overrides.
    pb = {k: v for k, v in (cfg.get('pb') or {}).items() if v is not None}
    pb.setdefault('name', f'{opt["study"]}-pb')
    pb.setdefault('dir', opt.get('dir', 'run/tune-optuna'))
    pb.setdefault('centre_points', 4)
    pb.setdefault('keep_weights', False)
    # A smoke screen is kept in its OWN directory, and that is not cosmetic: a
    # 10-epoch row is not comparable to a 100-epoch one, so mixing the two into
    # one design would estimate the effect of the epoch budget rather than of
    # the factors. The default name follows `optuna.study`, which --smoke has
    # already renamed; the suffix here is what covers an explicit `pb.name`.
    if args is not None:
        if getattr(args, 'pb_name', None):
            pb['name'] = args.pb_name
        elif getattr(args, 'smoke', False) and '-smoke' not in pb['name']:
            pb['name'] = f'{pb["name"]}-smoke'
    return pb


def pb_dir(pb):
    d = pb['dir']
    root = Path(d) if os.path.isabs(d) else (CODEBASE / d)
    return root / pb['name']


def screening_space(cfg, opt, pb):
    """{name: (low, high, kind)} over the factors the screen varies.

    `optuna.include` is deliberately NOT consulted. The screen exists to decide
    what that list should contain, so reading it would make the answer a
    function of the guess it is meant to replace. `pb.factors` overrides only
    for a deliberately reduced screen (a rerun, a smoke test).
    """
    names = list(pb.get('factors') or cfg['space'])
    view = {'include': names, 'log': opt.get('log') or [], 'int': opt.get('int') or []}
    return build_space(cfg['space'], view)


def factor_levels(space, epochs):
    """{name: (low, centre, high)} -- the three points a design row can sit at.

    Endpoints are the `space` bounds, per todo.md: a screen asks whether a factor
    matters ANYWHERE in its declared range, so narrowing the range for comfort
    only narrows the effect it is trying to detect.

    The centre of a LOG-scaled factor is its geometric mean. lr0 spans 1e-5..1e-2
    and the arithmetic midpoint 5.0e-3 sits in the top half-decade -- it is not a
    centre of the searched space in any useful sense, while sqrt(1e-5*1e-2) =
    3.2e-4 is. Centre points test for curvature, and curvature is a property of
    the scale the factor is actually searched on.
    """
    levels = {}
    for name, (low, high, kind) in space.items():
        if kind == 'int':
            hi, lo = min(int(high), epochs - 1), int(low)
            levels[name] = (lo, int(round((lo + hi) / 2)), hi)
        elif kind == 'log':
            levels[name] = (low, float((low * high) ** 0.5), high)
        else:
            levels[name] = (low, float((low + high) / 2), high)
    return levels


def hyp_from_row(levels, names, row):
    """model.train() kwargs from one coded design row of -1 / 0 / +1."""
    return {n: {-1: levels[n][0], 0: levels[n][1], 1: levels[n][2]}[int(c)]
            for n, c in zip(names, row)}


# --- the design itself -----------------------------------------------------
#
# A Plackett-Burman design of N runs is a normalised Hadamard matrix of order N
# with its constant column removed. Constructing it rather than transcribing a
# published generator row is the point: N=28 is the one PB size with no cyclic
# generator (Plackett & Burman 1946 give it as a 3x3 arrangement of 9x9 blocks),
# and a mistyped generator produces a matrix that still LOOKS like a design while
# being non-orthogonal -- which biases every effect estimate silently. Every
# constructed matrix is checked against H H^T = N I before it is used.

def _prime_power(q):
    """(p, m) with q == p**m, or None."""
    for p in range(2, q + 1):
        if q % p:
            continue
        m, r = 0, q
        while r % p == 0:
            r //= p
            m += 1
        return (p, m) if r == 1 else None
    return None


def _poly_rem(a, b, p):
    """a mod b over GF(p); both coefficient lists, low degree first, b monic."""
    a = list(a)
    db = len(b) - 1
    for i in range(len(a) - 1, db - 1, -1):
        c = a[i] % p
        if c:
            for j in range(db + 1):
                a[i - db + j] = (a[i - db + j] - c * b[j]) % p
    return [x % p for x in a[:db]] + [0] * max(0, db - len(a))


def _irreducible(p, m):
    """A monic degree-m polynomial over GF(p) with no factor of degree <= m/2."""
    from itertools import product
    for tail in product(range(p), repeat=m):
        poly = list(tail) + [1]
        divisible = False
        for d in range(1, m // 2 + 1):
            for dt in product(range(p), repeat=d):
                div = list(dt) + [1]
                if not any(_poly_rem(poly, div, p)):
                    divisible = True
                    break
            if divisible:
                break
        if not divisible:
            return poly
    raise SystemExit(f'no irreducible polynomial of degree {m} over GF({p})')


def _gf_tables(q):
    """(subtraction table, set of nonzero squares) for GF(q), q a prime power.

    Elements are indexed 0..q-1; for q = p**m the index is the base-p encoding of
    the polynomial's coefficients, so index 0 is always the additive identity.
    """
    p, m = _prime_power(q)
    if m == 1:
        sub = [[(i - j) % p for j in range(q)] for i in range(q)]
        squares = {(i * i) % p for i in range(1, q)}
        return sub, squares

    irr = _irreducible(p, m)

    def dec(i):
        c = []
        for _ in range(m):
            c.append(i % p)
            i //= p
        return c

    def enc(c):
        return sum(int(x) * p ** k for k, x in enumerate(c))

    def mul(i, j):
        a, b = dec(i), dec(j)
        prod = [0] * (2 * m - 1)
        for x, av in enumerate(a):
            for y, bv in enumerate(b):
                prod[x + y] = (prod[x + y] + av * bv) % p
        return enc(_poly_rem(prod, irr, p))

    sub = [[enc([(x - y) % p for x, y in zip(dec(i), dec(j))]) for j in range(q)]
           for i in range(q)]
    return sub, {mul(i, i) for i in range(1, q)}


def _hadamard(n):
    """Hadamard matrix of order n, by Paley I where possible, else Sylvester."""
    import numpy as np

    if n == 1:
        return np.array([[1]], dtype=int)
    if n == 2:
        return np.array([[1, 1], [1, -1]], dtype=int)

    q = n - 1
    pp = _prime_power(q)
    if pp and q % 4 == 3:
        # Paley construction I. Q_ij = chi(a_i - a_j) is skew for q = 3 mod 4,
        # which is exactly the condition that makes I + S orthogonal.
        sub, squares = _gf_tables(q)
        chi = [0] + [1 if i in squares else -1 for i in range(1, q)]
        H = np.eye(n, dtype=int)
        S = np.zeros((n, n), dtype=int)
        S[0, 1:] = 1
        S[1:, 0] = -1
        S[1:, 1:] = [[chi[sub[i][j]] for j in range(q)] for i in range(q)]
        return H + S
    if n % 2 == 0 and n % 4 == 0:
        return np.kron(np.array([[1, 1], [1, -1]], dtype=int), _hadamard(n // 2))
    raise SystemExit(f'no Hadamard construction implemented for order {n}')


def pb_matrix(k, n_runs=None, seed=0):
    """(X, n_runs) -- the coded +-1 factorial block for k factors.

    X is (N, N-1): one row per run, one column per contrast. The first k columns
    carry the factors; the remaining N-1-k are DUMMY contrasts. Those are not
    spare capacity, they are the estimate of pure noise that Lenth's PSE leans on,
    which is why the design is not shrunk to exactly k columns.
    """
    import numpy as np

    minimum = 4 * ((k + 1 + 3) // 4)
    N = minimum if n_runs is None else int(n_runs)
    if N < minimum or N % 4:
        raise SystemExit(f'PB factorial runs must be a multiple of 4 and at least '
                         f'{minimum} for {k} factors, got {N}')
    H = _hadamard(N)
    if not np.array_equal(H @ H.T, N * np.eye(N, dtype=int)):
        raise SystemExit(f'constructed order-{N} matrix is not Hadamard -- refusing '
                         f'to screen against a non-orthogonal design')
    # Normalise: first column all +1 (by row sign), then first row all +1 (by
    # column sign). Column 0 is then constant and is dropped -- it estimates the
    # grand mean, not a factor.
    H = H * np.where(H[:, [0]] < 0, -1, 1)
    H = H * np.where(H[[0], :] < 0, -1, 1)
    X = H[:, 1:]
    if X.sum(axis=0).any() or not np.array_equal(X.T @ X, N * np.eye(N - 1, dtype=int)):
        raise SystemExit('design columns are not balanced and orthogonal')
    # For N = 64 the construction is kron(H2, _hadamard(32)) -- 63 is not a prime
    # power, so Paley I does not apply at this order and the Kronecker branch
    # runs, though _hadamard(32) below it IS Paley I (31 is prime, 31 = 3 mod 4).
    # That mix is why this is NOT a natural-order Walsh-Hadamard matrix and why
    # H[i, j] = (-1)**popcount(i & j) does NOT hold here (an earlier version of
    # this comment asserted it; `test_matrix_itself_is_untouched` and the Paley
    # check in test_pb_design.py are what keep the claim honest now).
    # The consequence that matters survives the correction, because it comes from
    # the Kronecker step alone: kron(H2, B)[i, j] = H2[i // 32, j // 32] * B[...],
    # and H2[b, 0] = 1 for both b, so every column j < 32 depends only on i mod 32
    # and cannot tell row i from row i+32 apart -- ANY k <= 31
    # factor columns taken as the first k columns in this order are blind to
    # that bit, so rows i and i+32 train byte-identical hyperparameters for
    # every i in [0, N/2). Caught after a full screen: 31 of 32 such pairs
    # came back with bit-for-bit identical J (deterministic training), and the
    # duplication starved Lenth's PSE of real dummy-contrast noise (half of
    # them also landed on the blind side and came out exactly 0), which
    # flagged every factor as ACTIVE regardless of its actual size.
    # A fixed permutation of the 63 non-constant columns breaks the
    # correlation between column index and row-index bit: permuting columns of
    # an orthogonal matrix leaves it orthogonal (dot products between any two
    # columns are unaffected by reordering), and a fixed seed keeps the design
    # reproducible across `--pb-design` invocations.
    perm = np.random.RandomState(seed).permutation(N - 1)
    X = X[:, perm]
    if len({tuple(r) for r in X[:, :k].tolist()}) != N:
        raise SystemExit(f'{N}-run design still has duplicate rows across the {k} '
                         f'factor columns after permutation (seed={seed}) -- try a '
                         f'different seed rather than screening a degenerate design')
    return X, N


def prefix_resolution(X, order, n_factorial, ks=(8, 12, 16, 24, 32)):
    """How much of the design the prefixes of `order` can actually separate.

    Restricted to the k rows run so far, two contrast columns that reduce to the
    same +-1 pattern (up to sign) are ALIASED -- their contrasts are the same
    number and no arithmetic separates them -- and a column that reduces to a
    constant is UNESTIMABLE, since it has no low level to difference against.
    So the count of distinct non-constant directions is the resolution of the
    partial design, out of len(X[0]).

    Returns (mean deficit, mean imbalance) over the sampled prefix lengths, both
    to be minimised: deficit is the fraction of contrasts not separated, and
    imbalance is max_j |sum_i X[i][j]| / k, which breaks ties toward prefixes
    that are also close to balanced rather than merely full-rank.
    """
    seq = [i for i in order if i < n_factorial]
    n_cols = len(X[0])
    deficits, imbalances = [], []
    for k in ks:
        if k > len(seq):
            continue
        pre = seq[:k]
        seen = set()
        for j in range(n_cols):
            v = tuple(X[i][j] for i in pre)
            lead = next((x for x in v if x), 1)
            seen.add(v if lead > 0 else tuple(-x for x in v))
        distinct = len([d for d in seen if len(set(d)) > 1])
        deficits.append((n_cols - distinct) / n_cols)
        imbalances.append(max(abs(sum(X[i][j] for i in pre))
                              for j in range(n_cols)) / k)
    if not deficits:
        return 1.0, 1.0
    return sum(deficits) / len(deficits), sum(imbalances) / len(imbalances)


def run_order(contrasts, n_factorial, n_runs, seed=0, n_seeds=200):
    """A fixed execution order whose PREFIXES separate as much of the design as possible.

    Rows are trained incrementally, workers get truncated by walltime, and
    --pb-allow-missing exists to look at a screen in progress, so a partial
    screen is the normal state of this experiment rather than an accident. That
    makes the order rows are VISITED in part of the design, not a scheduling
    detail: it decides what an interrupted screen can estimate.

    Ascending index order is a bad choice for it, and measurably so on this
    design (N=64, 24 factors, 63 contrast columns; numbers from
    test_pb_design.py):

        rows run    distinct contrasts, index order    ... random order
             8                 32                              54
            16                 32                              63
            32                 32                              63

    Index order saturates at 32 of 63 and never improves: `_hadamard(64)` is
    kron(H2, _hadamard(32)), so for every column in the first half H2[b, 0] = 1
    and the column depends only on i mod 32 -- rows i and i+32 are identical
    there. A prefix that has not yet crossed row 32 therefore sees each of those
    columns once, and a contiguous block or an `i % n_tasks` shard with n_tasks a
    multiple of 8 holds the same structure fixed. A randomised order reaches full
    separation by 16 rows.

    NOT what this fixes, stated because the first diagnosis got it backwards: the
    four rows completed on 2026-09-05 (0, 1, 34, 35) are NOT an unusually bad
    subset. Four rows span at most 2**3 = 8 sign-normalised directions no matter
    which four they are, so ~7 of the 63 columns are pinned and the rest fall
    into 8 alias groups for ANY choice -- random fours average 8.0 distinct
    directions, exactly what those rows give. `box`, `degrees`, `scale` and
    `hsv_v` looking constant there is arithmetic, not bad luck and not signal.
    The dispatch order is worth fixing because of what it costs at 8-32 rows,
    not because of what happened at 4.

    `contrasts` is the FULL (n_factorial x n_contrast) coded matrix -- factor
    columns and dummy columns together -- because balancing only the factor
    columns would leave the dummy contrasts that Lenth's PSE reads as noise
    aliased. The permutation is chosen by a deterministic search over `n_seeds`
    candidate shuffles, keeping the one whose prefixes separate the most
    contrasts (see `prefix_resolution`). Centre points are spread through the order rather than
    left to the end, so an interrupted screen still has the replicates its
    pure-error and curvature estimates need. This is a pure reordering: the
    design matrix is untouched, so a COMPLETE screen is bit-identical to what the
    old code produced.
    """
    import random as _random

    if len(contrasts) < n_factorial:
        raise SystemExit(f'run_order needs all {n_factorial} factorial rows of the '
                         f'contrast matrix, got {len(contrasts)}')
    fact = list(range(n_factorial))
    centre = list(range(n_factorial, n_runs))
    best, best_score = None, None
    for s in range(int(seed), int(seed) + int(n_seeds)):
        cand = fact[:]
        _random.Random(s).shuffle(cand)
        score = prefix_resolution(contrasts, cand, n_factorial)
        if best_score is None or score < best_score:
            best, best_score = cand, score
    # Interleave the centre replicates evenly through the factorial rows.
    out, step = [], max(len(best) // (len(centre) + 1), 1)
    ci = 0
    for pos, i in enumerate(best):
        out.append(i)
        if ci < len(centre) and (pos + 1) % step == 0:
            out.append(centre[ci])
            ci += 1
    out += centre[ci:]
    # Not an assert: this guards the identity between design rows and trained
    # rows, and must hold under `python -O` too.
    if sorted(out) != list(range(n_runs)):
        raise SystemExit('run_order lost or duplicated a row -- refusing to '
                         'dispatch against a corrupt order')
    return out


def build_design(cfg, opt, train_cfg, pb):
    """The full design as a plain dict: coded rows, factor->column map, levels."""
    epochs = int(train_cfg.get('epochs', 100))
    space = screening_space(cfg, opt, pb)
    names = list(space)
    levels = factor_levels(space, epochs)
    X, N = pb_matrix(len(names), pb.get('factorial_runs'))
    n_centre = int(pb.get('centre_points', 4))

    rows = [[int(v) for v in r[:len(names)]] for r in X]
    dummies = [[int(v) for v in r[len(names):]] for r in X]
    # Centre points last, and REPLICATED: their spread is the only estimate of
    # pure experimental error this design has, and their mean against the
    # factorial mean is the only curvature check.
    rows += [[0] * len(names) for _ in range(n_centre)]
    dummies += [[0] * (N - 1 - len(names)) for _ in range(n_centre)]

    # The order rows are VISITED in, chosen so that prefixes separate as much of
    # the design as possible. See run_order: ascending index order saturates at
    # 31 of 63 contrasts however many rows it runs, because of the Kronecker
    # split, so a truncated screen loses half its resolution for nothing.
    full = [[int(v) for v in r] for r in X]
    order = run_order(full, N, len(rows), seed=0)

    return {
        'name': pb['name'],
        'factors': names,
        'levels': {n: {'low': levels[n][0], 'centre': levels[n][1],
                       'high': levels[n][2], 'kind': space[n][2]} for n in names},
        'n_runs': len(rows),
        'n_factorial': N,
        'n_centre': n_centre,
        'n_dummy_columns': N - 1 - len(names),
        'coded': rows,
        'dummy_coded': dummies,
        'run_order': order,
        'objective': dict(opt.get('objective', {}) or {}),
        'epochs': epochs,
        'model': train_cfg.get('model'),
        'seed': train_cfg.get('seed'),
    }


def design_path(sdir):
    return sdir / 'design.json'


def load_design(cfg, opt, train_cfg, pb, write=True):
    """Read the design from disk, or construct and write it.

    Read-if-present matters under an array job: the construction is fully
    deterministic, so 32 tasks would each build the identical matrix anyway, but
    pinning it to one file makes the design an artifact that can be diffed
    against the results rather than something re-derived at analysis time.
    """
    sdir = pb_dir(pb)
    p = design_path(sdir)
    if p.exists():
        design = json.loads(p.read_text(encoding='utf-8'))
        fresh = build_design(cfg, opt, train_cfg, pb)
        if design['factors'] != fresh['factors'] or design['coded'] != fresh['coded']:
            LOGGER.warning('[pb] design.json differs from what tune.yaml would build '
                           'now -- using the file on disk. Results already recorded '
                           'belong to THAT design; start a new pb.name for a new one.')
        # LEVELS are checked separately and fatally. `coded` is only the +-1
        # pattern, so editing a range in `space:` leaves it byte-identical and
        # changes nothing this function used to compare -- the screen would go on
        # training the OLD bounds out of design.json, silently, and the rows would
        # look valid. That is the one way to corrupt a screen without any signal
        # at all, and narrowing a range after a first screen is exactly when it
        # would happen (2026-09-05: raising lr0's floor is precisely this edit).
        drift = {n: (design['levels'].get(n), fresh['levels'][n])
                 for n in fresh['levels']
                 if design['levels'].get(n) != fresh['levels'][n]}
        if drift:
            lines = '\n'.join(
                f"    {n}: on disk [{o['low']:g}, {o['high']:g}] "
                f"vs tune.yaml [{f['low']:g}, {f['high']:g}]"
                for n, (o, f) in sorted(drift.items()) if o)
            raise SystemExit(
                f"[pb] {pb['name']}: tune.yaml's ranges no longer match this "
                f"screen's design.json.\n{lines}\n"
                f"  The +-1 matrix is unchanged, so the rows on disk LOOK valid but "
                f"were trained at the old bounds.\n"
                f"  A screen is specific to the ranges it measured. Set a new "
                f"pb.name for the new ranges rather than\n  mixing two sets of "
                f"levels under one design.json.")
        return design
    design = build_design(cfg, opt, train_cfg, pb)
    if write:
        sdir.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(design, indent=2), encoding='utf-8')
        write_design_csv(design, sdir / 'design.csv')
    return design


def write_design_csv(design, path):
    """The design as a table of ACTUAL hyperparameter values, not codes."""
    import csv as _csv

    names = design['factors']
    levels = {n: (design['levels'][n]['low'], design['levels'][n]['centre'],
                  design['levels'][n]['high']) for n in names}
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = _csv.writer(fh)
        w.writerow(['run', 'type'] + [f'{n}_code' for n in names] + names)
        for i, row in enumerate(design['coded']):
            kind = 'centre' if all(c == 0 for c in row) else 'factorial'
            hyp = hyp_from_row(levels, names, row)
            w.writerow([i, kind] + list(row) + [hyp[n] for n in names])


# --- running the design ----------------------------------------------------

def design_run_order(design):
    """The design's execution order, recomputed if the file predates it.

    Screens written before run_order existed have no such key; their rows are
    still the same rows, so the order is derived from the stored matrix rather
    than forcing the screen to be rebuilt under a new pb.name.
    """
    order = design.get('run_order')
    if order and sorted(order) == list(range(design['n_runs'])):
        return list(order)
    n_fact = design['n_factorial']
    full = [design['coded'][i] + design['dummy_coded'][i] for i in range(n_fact)]
    return run_order(full, n_fact, design['n_runs'], seed=0)


def parse_runs(spec, n_runs, worker, n_tasks, order=None):
    """Which design rows THIS process trains, and in what sequence.

    Rows are always dealt and executed along the design's `run_order`, never in
    ascending index order -- see run_order for why index order is not a neutral
    choice here. Two consequences:

      * the default shard deals ORDER positions round-robin, so task w takes
        order[w], order[w+A], order[w+2A]... Each task's share is then a scattered
        subset of the design instead of every A-th row, which for a power-of-two
        array is a subset with a bit held fixed.
      * an explicit --run keeps exactly the rows named (they are the user's
        choice and must stay reproducible) but sequences them along the order, so
        a worker killed by walltime leaves the most balanced prefix available.
    """
    order = list(order) if order else list(range(n_runs))
    rank = {row: k for k, row in enumerate(order)}
    if not spec or spec == 'shard':
        a = max(n_tasks, 1)
        return [row for k, row in enumerate(order) if k % a == worker % a]
    if spec == 'all':
        return list(order)
    out = []
    for part in str(spec).split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    bad = [i for i in out if not 0 <= i < n_runs]
    if bad:
        raise SystemExit(f'--run names rows outside the {n_runs}-row design: {bad}')
    return sorted(set(out), key=lambda i: rank[i])


def pb_run_path(sdir, i):
    return sdir / 'runs' / f'run_{i:02d}.json'


def pb_run_one(i, design, cfg, opt, train_cfg, pb, device, worker, args):
    """Train one design row over every fold and write its result JSON.

    Returns the row's objective J, or None if the row was already complete.
    Every fold is trained: there is no pruning and no early exit, because a
    partial row cannot enter a contrast.
    """
    sdir = pb_dir(pb)
    out = pb_run_path(sdir, i)
    if out.exists() and not args.force:
        doc = json.loads(out.read_text(encoding='utf-8'))
        if doc.get('complete'):
            print(f'run {i:02d}: already complete, J={doc["J"]:.5f}')
            return None

    names = design['factors']
    levels = {n: (design['levels'][n]['low'], design['levels'][n]['centre'],
                  design['levels'][n]['high']) for n in names}
    row = design['coded'][i]
    kind = 'centre' if all(c == 0 for c in row) else 'factorial'
    hyp = hyp_from_row(levels, names, row)

    # Centre points are the design's ONLY replicated point, and its only source
    # of a pure-error / curvature estimate -- todo.md Stage 2a: "vary the seed
    # across centre-point replicates... identical seeds on deterministic
    # training give a spread of exactly zero, an undefined curvature test, and
    # a false sense of replication." That is precisely what happened last round
    # (centre 0.4245 vs factorial 0.1653, curvature undefined). Each centre
    # replicate gets its own seed, offset past the base so it never collides
    # with a factorial row's seed either. Factorial rows keep the base seed:
    # each already varies by hyperparameters and is not a replicate, so nothing
    # here needs it to move.
    row_train_cfg = train_cfg
    if kind == 'centre':
        centre_index = i - design['n_factorial']
        base_seed = int(train_cfg.get('seed', 0))
        row_train_cfg = {**train_cfg, 'seed': base_seed + 1 + centre_index}

    objective = opt.get('objective', {}) or {}
    datasets = fold_datasets(objective, row_train_cfg)
    coded = dict(zip(names, row))
    run = wandb_init(opt, f'pb-run-{i:02d}', hyp, worker,
                     group=pb['name'], job_type='pb-screen',
                     tags=['pb', kind, f'worker{worker}'],
                     extra={'run': i, 'row_type': kind, 'n_folds': len(datasets),
                            'coded': coded})

    scores, curves = {}, {}
    started = time.time()
    n_timing = len(TIMING)
    try:
        for k, (fold, data) in enumerate(datasets):
            tag = 'single' if fold is None else f'fold_{fold}'
            if run is not None:
                run.define_metric(f'{tag}/mAP50-95', step_metric='epoch')
            try:
                s, curve, best_pt = train_one(hyp, data, sdir / 'runs' / f'run_{i:02d}' / tag,
                                              row_train_cfg, opt, device,
                                              wb_run=run,
                                              wb_metric=f'{tag}/mAP50-95')
            except Exception as e:                      # noqa: BLE001
                # A screening row has no replacement fold to fall back to, and
                # Ultralytics' own NaN-recovery (engine/trainer.py, up to 3
                # checkpoint reloads) already gave this one every chance before
                # raising. Recording it as diverged and moving on keeps the
                # row's OTHER folds -- and every later row this worker owns --
                # instead of losing the whole row to one unstable corner of the
                # design (a partial row is exactly as unusable as a missing one
                # to pb_analyse, but at least this one doesn't cost a rerun).
                LOGGER.warning(f'[pb] run {i:02d} {tag} did not train: {e}')
                s, curve, best_pt = float('nan'), [], None
            scores[tag] = s
            curves[tag] = curve
            if best_pt and not pb.get('keep_weights'):
                # 32 rows x 5 folds x ~38 MB is ~6 GB and nothing downstream reads
                # a screening checkpoint -- the deliverable is a contrast, and
                # stage 3 retrains the winner from the pretrained weights anyway.
                shutil.rmtree(Path(best_pt).parent, ignore_errors=True)
            wb_log(run, {'fold_index': k, 'fold/score': s,
                         'running_mean': statistics.fmean(scores.values())})
        J = statistics.fmean(scores.values())
        complete = all(math.isfinite(v) for v in scores.values())
        # statistics.stdev() over an inf raises AttributeError instead of
        # returning inf (CPython #140938, _float_sqrt_of_frac gets a bare
        # float where it expects a Fraction) -- and a diverged row's spread
        # across folds is meaningless anyway, so skip it rather than fix
        # what the stdlib itself gets wrong.
        if not complete:
            fold_std = float('nan')
        else:
            fold_std = statistics.stdev(scores.values()) if len(scores) > 1 else 0.0
        # Through wb_summary, not run.summary.update() directly: every other
        # W&B call in this file is allowed to fail without losing a trained
        # row (wandb_init's docstring -- "W&B never gets to fail a trial"),
        # and this call was the one exception until it took down two fully-
        # trained 5-fold rows with an AttributeError from inside the SDK.
        wb_summary(run, {
            'J': J,
            'fold_std': fold_std,
            'complete': complete,
            **{f'{tag}_score': score for tag, score in scores.items()},
        })
    finally:
        wb_finish(run)

    doc = {'run': i, 'row_type': kind, 'coded': row, 'hyp': hyp,
           'fold_scores': scores, 'J': J if scores else float('nan'),
           'fold_std': fold_std,
           'complete': bool(scores) and complete,
           'n_folds': len(datasets), 'worker': worker,
           'started': started, 'duration_s': round(time.time() - started, 1),
           'fold_timings': list(TIMING[n_timing:]),
           'epochs': int(train_cfg.get('epochs', 100)),
           # The seed ACTUALLY used, not train_cfg's base value: centre points
           # each get their own (see row_train_cfg above), and a reader checking
           # whether the pure-error estimate is real has to be able to see that
           # from the row record without cross-referencing code.
           'seed': row_train_cfg.get('seed'), 'curves': curves}
    out.parent.mkdir(parents=True, exist_ok=True)
    # Atomic: an array task killed mid-write must not leave a half-written row
    # that --pb-analyse would then read as a measurement.
    tmp = out.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(doc, indent=2), encoding='utf-8')
    os.replace(tmp, out)
    print(f'run {i:02d} ({kind}): J={doc["J"]:.5f}  folds ' +
          ' '.join(f'{v:.4f}' for v in scores.values()) +
          f'  {doc["duration_s"] / 60:.1f} min')
    return doc['J']


def pb_screen(cfg, opt, train_cfg, args):
    """--pb-screen: train this process's share of the design. Needs a GPU."""
    pb = pb_settings(cfg, opt, args)
    sdir = pb_dir(pb)
    design = load_design(cfg, opt, train_cfg, pb)
    worker = resolve_worker(args)
    n_tasks = array_size(default=1)
    device = resolve_device()

    todo = parse_runs(args.run, design['n_runs'], worker, n_tasks,
                      order=design_run_order(design))
    if args.smoke and not args.run:
        # Cheapest end-to-end proof that still exercises both row types: one
        # corner and one centre point. --run overrides it.
        todo = [i for i in (0, design['n_factorial']) if i < design['n_runs']]
    if not todo:
        print(f'worker {worker}: no design rows assigned of {design["n_runs"]}')
        sys.exit(EXIT_DONE)

    print(f'[pb] {pb["name"]}: {design["n_runs"]} rows '
          f'({design["n_factorial"]} factorial + {design["n_centre"]} centre), '
          f'{len(design["factors"])} factors, {design["n_dummy_columns"]} dummy columns')
    print(f'[pb] worker {worker}/{n_tasks} on cuda:{device} takes rows {todo}')

    margin = args.safety_margin_min
    failed, ran = [], 0
    started = time.time()
    for i in todo:
        left = remaining_seconds(opt, margin)
        if left is not None and left <= 0:
            print(f'[pb] inside the walltime safety margin with rows {todo[todo.index(i):]} '
                  f'unrun -- resubmit, they will be picked up')
            break
        try:
            if pb_run_one(i, design, cfg, opt, train_cfg, pb, device, worker, args) is not None:
                ran += 1
        except Exception as e:                      # noqa: BLE001
            # Loud and non-fatal: the row is missing, the design is incomplete,
            # and --pb-analyse will refuse to run until it is filled in. Carrying
            # on lets the rest of this task's share finish rather than wasting
            # the allocation.
            failed.append(i)
            LOGGER.warning(f'[pb] run {i} FAILED: {e}\n{traceback.format_exc()}')
            _release()

    done = sum(1 for i in range(design['n_runs']) if pb_run_path(sdir, i).exists())
    print(f'\n[pb] worker {worker}: {ran} row(s) trained in '
          f'{(time.time() - started) / 60:.1f} min; {done}/{design["n_runs"]} rows on disk')

    if args.smoke:
        calibration_report(torch.cuda.get_device_name(device), time.time() - started,
                           int((cfg.get('train') or {}).get('epochs', 100)))
    if failed:
        raise SystemExit(f'[pb] rows {failed} failed -- the design is incomplete and '
                         f'CANNOT be analysed until they are rerun '
                         f'(`--pb-screen --run {",".join(map(str, failed))}`)')
    if done >= design['n_runs']:
        print('[pb] design complete -- run `--pb-analyse`')
        sys.exit(EXIT_DONE)


# --- analysing the design --------------------------------------------------

def _t_quantile(p, df):
    """Student-t inverse CDF, Cornish-Fisher expansion off the normal quantile.

    Accurate to ~1e-4 at the df >= 8 this is used at (Lenth's df = m/3 = 9 for a
    27-contrast design), which is far below the resolution of the effects being
    tested. Written out rather than imported so the analysis has no SciPy
    dependency and can run wherever the JSON files are.
    """
    z = statistics.NormalDist().inv_cdf(p)
    z3, z5, z7 = z ** 3, z ** 5, z ** 7
    return (z + (z3 + z) / (4 * df)
            + (5 * z5 + 16 * z3 + 3 * z) / (96 * df ** 2)
            + (3 * z7 + 19 * z5 + 17 * z3 - 15 * z) / (384 * df ** 3))


def alias_groups(design, fact):
    """Group the design's contrast columns by how they act on the rows ACTUALLY run.

    On the complete design every column is orthogonal to every other, so each
    lands in a group of its own and this is a no-op. On a PARTIAL screen it is
    not: restricted to k completed rows the 63 columns collapse onto at most
    2**(k-1) distinct directions, and columns sharing a direction are aliased --
    their contrasts are numerically identical and no arithmetic can separate them.

    Returns (groups, direction_of) where groups maps a sign-normalised direction
    to the column names sharing it. A direction that is all +1 is constant on the
    completed rows: those columns have no low level and are UNESTIMABLE, not
    small. Reporting them as small was the concrete defect this function exists
    to prevent -- the 4-row screen printed `box`, `degrees`, `scale` and `hsv_v`
    as 'below resolution' when nothing about them had been measured at all.
    """
    names = design['factors']
    cols = {}
    for j, name in enumerate(names):
        cols[name] = tuple(design['coded'][i][j] for i in fact)
    for j in range(design['n_dummy_columns']):
        cols[f'dummy_{j}'] = tuple(design['dummy_coded'][i][j] for i in fact)
    groups, direction_of = {}, {}
    for name, v in cols.items():
        lead = next((x for x in v if x), 1)
        key = v if lead > 0 else tuple(-x for x in v)
        groups.setdefault(key, []).append(name)
        direction_of[name] = key
    return groups, direction_of


def lenth(effects, alpha=0.05):
    """Lenth's pseudo standard error and its two margins.

    An unreplicated design has no error term, so significance comes from the
    effects themselves under the assumption that most factors are inert:

        s0  = 1.5 * median|e|
        PSE = 1.5 * median{ |e| : |e| < 2.5 * s0 }      -- the trimmed re-estimate

    ME is the individual margin (each effect judged on its own) and SME the
    simultaneous one (Bonferroni-style over all m contrasts). Reporting both is
    the honest form: ME alone over 27 contrasts expects ~1.4 false positives.
    """
    m = len(effects)
    if m == 0:
        raise SystemExit('no effects to analyse')
    a = sorted(abs(float(e)) for e in effects)
    s0 = 1.5 * statistics.median(a)
    trimmed = [x for x in a if x < 2.5 * s0] or a
    pse = 1.5 * statistics.median(trimmed)
    df = max(m // 3, 1)
    me = _t_quantile(1 - alpha / 2, df) * pse
    gamma = (1 + (1 - alpha) ** (1 / m)) / 2
    sme = _t_quantile(gamma, df) * pse
    return {'pse': pse, 'df': df, 'ME': me, 'SME': sme, 'alpha': alpha, 'm': m}


from plot_pb_effects import half_normal_plot  # noqa: E402  -- see that file's docstring


def pb_analyse(cfg, opt, train_cfg, args):
    """--pb-analyse: contrasts, Lenth PSE, half-normal plot, `include:` list.

    CPU only and read-only over the run JSONs, so it is safe to run against a
    partially complete screen with --pb-allow-missing to see where it is going --
    but the emitted active set is only valid on a COMPLETE design, and the file
    it writes records which it was.
    """
    import csv as _csv

    pb = pb_settings(cfg, opt, args)
    sdir = pb_dir(pb)
    design = load_design(cfg, opt, train_cfg, pb, write=False)
    names = design['factors']

    y, seeds, missing = {}, {}, []
    for i in range(design['n_runs']):
        p = pb_run_path(sdir, i)
        if not p.exists():
            missing.append(i)
            continue
        doc = json.loads(p.read_text(encoding='utf-8'))
        if not doc.get('complete') or not math.isfinite(doc.get('J', float('nan'))):
            missing.append(i)
            continue
        y[i] = float(doc['J'])
        seeds[i] = doc.get('seed')

    if missing:
        msg = (f'{len(missing)} of {design["n_runs"]} rows missing or incomplete: '
               f'{missing}\n  A PB contrast is a difference of means over ALL rows at '
               f'a level. Dropping rows destroys the balance and biases every effect '
               f'estimate, including the ones whose rows are present.')
        if not args.pb_allow_missing:
            raise SystemExit(msg + '\n  Rerun them, or pass --pb-allow-missing to '
                             'produce a clearly-labelled provisional analysis.')
        LOGGER.warning('[pb] ' + msg)

    n_fact = design['n_factorial']
    fact = [i for i in range(n_fact) if i in y]
    centre = [i for i in range(n_fact, design['n_runs']) if i in y]
    if len(fact) < 2:
        raise SystemExit('not enough factorial rows to estimate any effect')

    # What the completed rows can actually separate. On a complete design every
    # group is a singleton and none of this changes a number; on a partial one it
    # is the difference between an estimate and a coincidence.
    groups, direction_of = alias_groups(design, fact)
    pinned = {n for key, g in groups.items() if len(set(key)) == 1 for n in g}
    n_distinct = len([k for k in groups if len(set(k)) > 1])
    rank_deficient = any(len(g) > 1 for g in groups.values()) or bool(pinned)

    # Main effects. The contrast is a difference of means, so it is on the scale
    # of the response: an effect of 0.012 means "moving this factor from its low
    # to its high bound moves J by 0.012 mAP50-95", averaged over everything else.
    rows = []
    for j, name in enumerate(names):
        plus = [y[i] for i in fact if design['coded'][i][j] > 0]
        minus = [y[i] for i in fact if design['coded'][i][j] < 0]
        eff = (statistics.fmean(plus) - statistics.fmean(minus)) if plus and minus else float('nan')
        rows.append({'name': name, 'factor': name, 'effect': eff,
                     'n_plus': len(plus), 'n_minus': len(minus),
                     'low': design['levels'][name]['low'],
                     'high': design['levels'][name]['high']})
    for j in range(design['n_dummy_columns']):
        plus = [y[i] for i in fact if design['dummy_coded'][i][j] > 0]
        minus = [y[i] for i in fact if design['dummy_coded'][i][j] < 0]
        eff = (statistics.fmean(plus) - statistics.fmean(minus)) if plus and minus else float('nan')
        rows.append({'name': f'dummy_{j}', 'factor': None, 'effect': eff,
                     'n_plus': len(plus), 'n_minus': len(minus),
                     'low': None, 'high': None})

    # Alias bookkeeping per contrast, before any margin is computed.
    for r in rows:
        key = direction_of[r['name']]
        r['estimable'] = r['name'] not in pinned and math.isfinite(r['effect'])
        r['aliased_with'] = sorted(n for n in groups[key] if n != r['name'])
        # An effect is attributable to a FACTOR only if no other column produces
        # the same contrast on these rows. Otherwise the number is real but it
        # measures a direction, not that factor.
        r['attributable'] = bool(r['estimable'] and not r['aliased_with'])

    usable = [r for r in rows if r['estimable']]
    # Lenth's PSE is a median over contrasts assumed INDEPENDENT. Feeding it
    # aliased duplicates (on the 4-row screen: 7 distinct values each repeated 8
    # times) does not add information, it just inflates m and the fabricated
    # df = m // 3, reporting precision the data does not contain. One
    # representative per distinct direction is the honest input.
    reps, seen = [], set()
    for r in sorted(usable, key=lambda r: r['name']):
        key = direction_of[r['name']]
        if key not in seen:
            seen.add(key)
            reps.append(r)
    stats = lenth([r['effect'] for r in reps])
    stats['n_contrasts_reported'] = len(usable)
    stats['n_contrasts_independent'] = len(reps)
    for r in rows:
        r['abs_effect'] = abs(r['effect']) if math.isfinite(r['effect']) else float('nan')
        # `attributable` is what promotes an effect to a claim about a factor.
        # On a complete design it is true for every estimable factor column, so
        # this reduces exactly to the previous rule.
        r['active'] = bool(r['attributable'] and abs(r['effect']) >= stats['ME']
                           and r['factor'])
        r['simultaneous'] = bool(r['attributable'] and abs(r['effect']) >= stats['SME']
                                 and r['factor'])
    rows.sort(key=lambda r: (0 if math.isfinite(r['abs_effect']) else 1,
                            -r['abs_effect'] if math.isfinite(r['abs_effect']) else 0,
                            r['name']))

    # Curvature. Centre points cannot say WHICH interaction or quadratic term is
    # responsible -- PB main effects alias two-factor interactions -- only that
    # the response is not a plane over this region.
    curvature = None
    if len(centre) >= 2 and fact:
        yc = [y[i] for i in centre]
        yf = [y[i] for i in fact]
        centre_seeds = [seeds.get(i) for i in centre]
        # todo.md Stage 2a: identical seeds on deterministic training give a
        # centre-point spread of exactly zero, which is what made last round's
        # curvature test undefined (centre 0.4245 vs factorial 0.1653, sc=0).
        # pb_run_one now varies the seed per centre replicate; this is the check
        # that catches a regression of that fix rather than silently reporting a
        # zero-width pure-error estimate as if it meant something.
        if len(set(centre_seeds)) < len(centre_seeds):
            raise SystemExit(
                f'centre points do not all have distinct seeds ({centre_seeds}) -- '
                f'pb_run_one\'s per-replicate seed offset is not taking effect, '
                f'which reproduces the exact bug (zero pure-error spread, undefined '
                f'curvature test) that caused the previous screen to be discarded. '
                f'Fix pb_run_one before trusting this analysis.')
        sc = statistics.stdev(yc)
        diff = statistics.fmean(yc) - statistics.fmean(yf)
        se = sc * math.sqrt(1 / len(yc) + 1 / len(yf)) if sc > 0 else float('nan')
        curvature = {
            'centre_mean': statistics.fmean(yc), 'factorial_mean': statistics.fmean(yf),
            'difference': diff, 'centre_sd': sc, 'n_centre': len(yc), 'se': se,
            't': (diff / se) if se and math.isfinite(se) and se > 0 else None,
            't_crit_0.05': _t_quantile(0.975, len(yc) - 1),
            # The replicated centre points are also the design's only direct
            # measurement of run-to-run noise -- worth reporting on its own, it is
            # the empirical resolution limit of everything above.
            'pure_error_sd': sc,
            'centre_seeds': centre_seeds,
        }

    active = [r['name'] for r in rows if r['active']]
    simultaneous = [r['name'] for r in rows if r['simultaneous']]
    summary = {
        'screen': pb['name'],
        'complete': not missing,
        'missing_runs': missing,
        'n_factors': len(names),
        'n_runs_used': len(y),
        'n_factorial_used': len(fact),
        'n_centre_used': len(centre),
        'objective': design['objective'],
        'epochs': design['epochs'],
        'model': design['model'],
        'seed': design['seed'],
        'lenth': stats,
        # The alias structure of the rows ACTUALLY run. On a complete design
        # every group is a singleton and `rank_deficient` is False; on a partial
        # one this is the record of what could and could not be separated, and
        # it belongs in the artifact rather than only in the console.
        'rank_deficient': rank_deficient,
        'n_contrasts_independent': stats['n_contrasts_independent'],
        'unestimable': sorted(pinned),
        'alias_groups': [sorted(g) for g in groups.values() if len(g) > 1],
        'grand_mean': statistics.fmean(y.values()) if y else None,
        'best_run': max(y, key=y.get) if y else None,
        'best_J': max(y.values()) if y else None,
        'curvature': curvature,
        'effects': rows,
        'active_factors': active,
        'active_factors_simultaneous': simultaneous,
        # The design's own resolution: an effect smaller than ME is not
        # distinguishable from noise HERE. It is not evidence of no effect.
        'resolution_ME': stats['ME'],
    }
    (sdir / 'effects.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with open(sdir / 'effects.csv', 'w', newline='', encoding='utf-8') as fh:
        w = _csv.DictWriter(fh, fieldnames=['name', 'factor', 'effect', 'abs_effect',
                                            'estimable', 'attributable', 'active',
                                            'simultaneous', 'aliased_with', 'n_plus',
                                            'n_minus', 'low', 'high'])
        w.writeheader()
        w.writerows([{**{k: r[k] for k in w.fieldnames if k != 'aliased_with'},
                      'aliased_with': ';'.join(r['aliased_with'])} for r in rows])
    plot = half_normal_plot(usable, stats, sdir / 'effects_halfnormal.png')

    # The stage-2 handoff, in the exact shape tune.yaml's `optuna.include` takes.
    # A rank-deficient screen has no active set to hand over: `active` is False
    # for every factor because none is attributable, and an empty include list
    # must not be mistakable for "the screen ran and found nothing".
    deficient_banner = ''
    if rank_deficient:
        deficient_banner = (
            f'#\n# !! PROVISIONAL -- DO NOT USE AS A STAGE-2 HANDOFF !!\n'
            f'# {len(fact)} of {design["n_factorial"]} factorial rows are complete. They separate\n'
            f'# only {stats["n_contrasts_independent"]} of '
            f'{len(names) + design["n_dummy_columns"]} contrasts, so no effect is attributable\n'
            f'# to any single factor and the list below is EMPTY BY CONSTRUCTION, not\n'
            f'# because the factors were screened and found inert.\n'
            f'# unestimable on these rows: {sorted(pinned)}\n#\n')
    (sdir / 'active_factors.yaml').write_text(
        '# Emitted by tune_optuna.py --pb-analyse. Paste under `optuna:` in\n'
        '# tune.yaml, and give stage 2 a NEW study name -- a study cannot be\n'
        '# resumed across a change of search space.\n'
        f'# screen: {pb["name"]}   complete: {not missing}\n'
        + deficient_banner +
        f'# rule: |effect| >= Lenth ME {stats["ME"]:.5f} (PSE {stats["pse"]:.5f}, '
        f'df {stats["df"]})\n'
        f'# The stricter simultaneous margin SME {stats["SME"]:.5f} would keep\n'
        f'#   include: {simultaneous}\n'
        f'# ME controls the error rate per factor and expects ~{stats["m"] * 0.05:.1f} '
        f'false positives\n# over {stats["m"]} contrasts; SME controls it across all of '
        f'them and will miss weak\n# real effects. Choosing between them is a recorded '
        f'decision, not a default.\n'
        + yaml.safe_dump({'include': active}, sort_keys=False, default_flow_style=None),
        encoding='utf-8')

    if not args.no_wandb:
        analysis_run = wandb_init(
            opt, f'pb-analysis-{pb["name"]}', {}, resolve_worker(args),
            group=pb['name'], job_type='pb-analysis', tags=['pb', 'analysis'],
            extra={'complete': not missing, 'n_runs_used': len(y),
                   'n_factors': len(names)})
        try:
            if analysis_run is not None:
                analysis_run.summary.update({
                    'complete': not missing,
                    'grand_mean': summary['grand_mean'],
                    'best_J': summary['best_J'],
                    'resolution_ME': summary['resolution_ME'],
                    'active_factors': ','.join(active),
                    'active_factors_simultaneous': ','.join(simultaneous),
                })
                columns = ['name', 'effect', 'abs_effect', 'active',
                           'simultaneous', 'low', 'high']
                analysis_run.log({'effects': wandb.Table(
                    columns=columns,
                    data=[[row.get(column) for column in columns] for row in rows])})
                if plot:
                    analysis_run.log({'effects_halfnormal': wandb.Image(str(plot))})
                artifact = wandb.Artifact(f'{pb["name"]}-analysis', type='pb-analysis')
                for path in ('design.json', 'design.csv', 'effects.json', 'effects.csv',
                             'active_factors.yaml'):
                    artifact.add_file(str(sdir / path))
                if plot:
                    artifact.add_file(str(plot))
                analysis_run.log_artifact(artifact)
        finally:
            wb_finish(analysis_run)

    print(f'\n=== {pb["name"]} ===')
    print(f'{len(y)}/{design["n_runs"]} rows  |  grand mean '
          f'{summary["grand_mean"]:.5f}  |  best row {summary["best_run"]} '
          f'J={summary["best_J"]:.5f}')
    print(f"Lenth PSE {stats['pse']:.5f} (df {stats['df']}, over "
          f"{stats['n_contrasts_independent']} independent contrasts)   "
          f"ME {stats['ME']:.5f}   SME {stats['SME']:.5f}")
    if rank_deficient:
        print(f"\n!! PARTIAL DESIGN -- NOT INTERPRETABLE AS A SCREEN !!\n"
              f"   {len(fact)} factorial rows separate only "
              f"{stats['n_contrasts_independent']} of the design's "
              f"{len(names) + design['n_dummy_columns']} contrasts.\n"
              f"   {len(pinned)} column(s) have no low level and are unestimable; the "
              f"rest fall into\n   alias groups whose members share one number. No "
              f"factor can be attributed until\n   the design is complete. Finish the "
              f"screen before quoting any effect below.")
    print(f"\n{'factor':<16}{'effect':>10}{'|effect|':>10}  verdict")
    for r in rows:
        # 'below resolution' is a claim that the effect was measured and is
        # small. It must never be printed for a contrast that was not measured
        # (pinned) or cannot be attributed (aliased) -- those are different
        # states and conflating them is how the 4-row screen reported
        # box/degrees/scale/hsv_v as small when they had no low level at all.
        if not r['estimable']:
            verdict = 'UNESTIMABLE -- no low level in the rows run'
        elif not r['attributable']:
            verdict = f"aliased with {len(r['aliased_with'])} other contrasts"
        elif r['simultaneous']:
            verdict = 'ACTIVE (simultaneous)'
        elif r['active']:
            verdict = 'active'
        else:
            verdict = 'below resolution' if r['factor'] else 'dummy contrast'
        eff = f"{r['effect']:>10.5f}" if math.isfinite(r['effect']) else f"{'--':>10}"
        aeff = f"{r['abs_effect']:>10.5f}" if math.isfinite(r['abs_effect']) else f"{'--':>10}"
        print(f"{r['name']:<16}{eff}{aeff}  {verdict}")
    if curvature and curvature['t'] is not None:
        sig = abs(curvature['t']) > curvature['t_crit_0.05']
        print(f"\ncurvature: centre {curvature['centre_mean']:.5f} vs factorial "
              f"{curvature['factorial_mean']:.5f}  (diff {curvature['difference']:+.5f}, "
              f"t={curvature['t']:.2f}, {'significant' if sig else 'not significant'})")
        print(f"pure error sd from {curvature['n_centre']} centre replicates: "
              f"{curvature['pure_error_sd']:.5f}")
    print(f"\nactive set ({len(active)}): {active}")
    print(f"\nNOTE: 'below resolution' means |effect| < ME = {stats['ME']:.5f} on THIS "
          f"design, not zero effect.\n      'UNESTIMABLE' and 'aliased' are NOT that: those "
          f"contrasts were not measured, or\n      were measured but cannot be assigned to "
          f"one factor. Do not read them as small.\n      PB main effects are aliased with "
          f"two-factor interactions; centre points detect\n      curvature but cannot "
          f"identify which interaction produced it.")
    if len(active) > 8:
        print(f"\nNOTE: {len(active)} active factors is more than the eight todo.md sizes "
              f"stage 2 for.\n      Decide BEFORE starting TPE whether to cut trials or "
              f"trim the weakest retained\n      factors, and record the choice.")
    print(f'\nwritten: {sdir / "effects.json"}')
    print(f'         {sdir / "effects.csv"}')
    print(f'         {sdir / "active_factors.yaml"}')
    if plot:
        print(f'         {plot}')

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


def selected_params(study, args):
    """(label, params, trial_or_None) for the configuration --verify should retrain.

    Defaults to the study's best trial, which is right while stage 2 is the last
    word. After stage 3 it is NOT: --replicate selects on the two-seed mean, and
    that can disagree with the single-seed maximum. Passing the file it wrote
    (`--params .../selected.yaml`) is how the verified configuration is made to
    match the selected one rather than merely usually matching it.
    """
    if getattr(args, 'params', None):
        path = Path(args.params)
        if not path.exists():
            raise SystemExit(f'--params file not found: {path}')
        doc = (json.loads(path.read_text(encoding='utf-8')) if path.suffix == '.json'
               else yaml.safe_load(path.read_text(encoding='utf-8')))
        doc = doc.get('params', doc) if isinstance(doc, dict) else doc
        return f'params file {path}', dict(doc), None
    if getattr(args, 'trial', None) is not None:
        for t in study.get_trials(deepcopy=False):
            if t.number == int(args.trial):
                return f'trial {t.number} ({t.value})', dict(t.params), t.number
        raise SystemExit(f'no trial {args.trial} in study {study.study_name!r}')
    best = study.best_trial
    return f'best trial {best.number} ({best.value:.5f})', dict(best.params), best.number


def verify(opt, train_cfg, args):
    """Retrain the selected config on the full train split, then score val and test.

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

    label, params, trial_no = selected_params(study, args)
    if args.seed is not None:
        train_cfg = {**train_cfg, 'seed': int(args.seed)}
    print(f'retraining {label} on the full train split (seed {train_cfg.get("seed")})')
    out = sdir / 'verify'
    # A run of our own around the retrain, and it is load-bearing beyond logging.
    # _purge_trainer() REBINDS the callback list that on_pretrain_routine_start is
    # already iterating, so Ultralytics' own wb callback still fires that one
    # time. In the search path that is harmless -- it finds our trial run open and
    # reuses it -- but verify had no run to reuse, so it inited its own and left a
    # project named `-media-ubuntu-...-verify` behind, --no-wandb included. An
    # open run (mode `disabled` under --no-wandb) is what makes it a no-op.
    run = wandb_init(opt, f'{opt["study"]}-verify', params, resolve_worker(args),
                     group=opt['study'], job_type='verify',
                     tags=['optuna', 'verify'],
                     extra={'selected': label, 'seed': train_cfg.get('seed')})
    try:
        score, curve, best_pt = train_one(params, train_cfg['data'], out / 'train',
                                          train_cfg, opt, device)
    except Exception:
        wb_finish(run)
        raise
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

    result['selected'] = label
    result['trial'] = trial_no
    result['params'] = params
    result['seed'] = train_cfg.get('seed')
    result['train_score'] = score
    if run is not None:
        try:
            run.summary.update({f'{split}/{k}': v for split in ('val', 'test')
                                for k, v in result[split].items()})
        except Exception:                           # noqa: BLE001
            pass
    wb_finish(run)
    (sdir / 'verify.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'\nwritten to {sdir / "verify.json"}')


# ---------------------------------------------------------------------------
# Stage 3: seed replication and selection   (--replicate)
# ---------------------------------------------------------------------------

def _finalists(study, top_k, max_trial=None):
    """The top-k COMPLETE trials by objective value, best first.

    `max_trial` restricts the pool to trials NUMBERED BELOW it, which exists for
    one reason: the finalists must come from the same trials the write-up
    reports. This study was searched to 265 trials but is reported at the first
    100 (the extension found nothing better -- see result/tpe-screened/README.md),
    and the two cuts disagree on four of five finalists: the full study gives
    [88, 225, 106, 164, 65], the first 100 gives [88, 65, 93, 85, 99].
    Replicating the former while reporting the latter would put configurations in
    stage 3 that the paper never mentions.

    Pruned trials are excluded here but NOT from the exported tables: a pruned
    trial is a real measurement of the search distribution, it is simply not a
    candidate for selection because it never ran every fold.
    """
    done = [t for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
            if t.value is not None]
    if max_trial is not None:
        done = [t for t in done if t.number < int(max_trial)]
    if not done:
        raise SystemExit('no completed trial to replicate'
                         + (f' below trial {max_trial}' if max_trial else ''))
    return sorted(done, key=lambda t: t.value, reverse=True)[:int(top_k)]


def replicate(cfg, opt, train_cfg, args):
    """Re-run the leading configurations over every fold at an INDEPENDENT seed.

    The point is not to find a better configuration -- it is to find out whether
    the leader is a configuration or a seed. TPE selects the maximum of ~100
    noisy values, so its top few are separated by less than the fold-to-fold
    spread most of the time; a second seed is the cheapest measurement that can
    tell those apart.

    SELECTION RULE, declared here rather than chosen after seeing the table: rank
    by the mean over BOTH seeds (2 x K fold-trains per configuration), and break
    ties toward the smaller pooled standard deviation. Selecting the best single
    run of the ten would reintroduce exactly the max-of-noisy-values bias this
    stage exists to remove.
    """
    storage = make_storage(opt)
    study = get_study(opt, storage)
    sdir = study_dir(opt)
    device = resolve_device()
    worker = resolve_worker(args)
    n_tasks = array_size(default=1)

    rep_cfg = {k: v for k, v in (cfg.get('replicate') or {}).items() if v is not None}
    top_k = int(args.top_k or rep_cfg.get('top_k', 5))
    base_seed = int(train_cfg.get('seed', 0))
    seed = int(args.seed if args.seed is not None else rep_cfg.get('seed', base_seed + 1))
    if seed == base_seed:
        raise SystemExit(f'replication seed {seed} equals the search seed -- that '
                         f'repeats the measurement rather than replicating it')

    out = sdir / 'replication'
    out.mkdir(parents=True, exist_ok=True)
    objective = opt.get('objective', {}) or {}
    datasets = fold_datasets(objective, train_cfg)
    max_trial = args.max_trial if args.max_trial is not None else rep_cfg.get('max_trial')
    finalists = _finalists(study, top_k, max_trial)
    mine = [t for i, t in enumerate(finalists) if i % max(n_tasks, 1) == worker % max(n_tasks, 1)]

    print(f'[replicate] {len(finalists)} finalist(s) x {len(datasets)} folds at seed '
          f'{seed} (search ran at {base_seed}); worker {worker}/{n_tasks} takes '
          f'{[t.number for t in mine]}')

    cfg_train = {**train_cfg, 'seed': seed}
    for t in mine:
        path = out / f'trial_{t.number:04d}.json'
        if path.exists() and not args.force:
            print(f'trial {t.number}: already replicated')
            continue
        run = wandb_init(opt, f'replicate-{t.number:04d}', t.params, worker,
                         group=f'{opt["study"]}-replication', job_type='replication',
                         tags=['optuna', 'replication', f'seed{seed}'],
                         extra={'trial': t.number, 'seed': seed,
                                'search_value': t.value})
        scores = {}
        started = time.time()
        try:
            for fold, data in datasets:
                tag = 'single' if fold is None else f'fold_{fold}'
                try:
                    s, _curve, best_pt = train_one(t.params, data,
                                                   out / f'trial_{t.number:04d}' / tag,
                                                   cfg_train, opt, device)
                except Exception as e:                # noqa: BLE001
                    # A top-k finalist has no substitute fold to fall back to,
                    # and this is a fixed, small (top_k x K-fold) budget -- letting
                    # one unstable fold take the whole replication run down loses
                    # every OTHER finalist this worker still owns. Recording it
                    # as diverged mirrors pb_run_one's fix (tune_optuna.py, PB
                    # screen) for the same underlying failure.
                    LOGGER.warning(f'[replicate] trial {t.number} {tag} did not train: {e}')
                    s, best_pt = float('nan'), None
                scores[tag] = s
                if best_pt and not opt.get('keep_replication_weights'):
                    shutil.rmtree(Path(best_pt).parent, ignore_errors=True)
                wb_log(run, {'fold/score': s, 'running_mean': statistics.fmean(scores.values())})
        finally:
            wb_finish(run)
        complete = all(math.isfinite(v) for v in scores.values())
        doc = {'trial': t.number, 'params': t.params, 'seed': seed,
               'search_seed': base_seed, 'search_value': t.value,
               'search_fold_scores': t.user_attrs.get('fold_scores'),
               'replicate_fold_scores': scores,
               'replicate_J': statistics.fmean(scores.values()),
               'complete': complete,
               'duration_s': round(time.time() - started, 1)}
        path.write_text(json.dumps(doc, indent=2), encoding='utf-8')
        print(f"trial {t.number}: search {t.value:.5f} -> replicate "
              f"{doc['replicate_J']:.5f}")

    replication_table(opt, study, sdir, top_k, max_trial)


def replication_table(opt, study, sdir, top_k, max_trial=None):
    """Assemble whatever replication runs exist into the selection table.

    Split out from replicate() so the table can be rebuilt on the login node
    after an array finishes, without a GPU and without retraining anything.
    """
    import csv as _csv

    out = sdir / 'replication'
    rows = []
    for t in _finalists(study, top_k, max_trial):
        p = out / f'trial_{t.number:04d}.json'
        if not p.exists():
            rows.append({'trial': t.number, 'search_J': t.value, 'replicate_J': None,
                         'mean_J': None, 'pooled_sd': None, 'params': t.params})
            continue
        doc = json.loads(p.read_text(encoding='utf-8'))
        a = list((t.user_attrs.get('fold_scores') or []))
        b = list(doc['replicate_fold_scores'].values())
        both = a + b
        # statistics.stdev() raises AttributeError instead of returning inf on
        # an inf input (CPython #140938) -- a's search-phase scores are always
        # finite (make_objective prunes on the first non-finite fold), but a
        # diverged replicate() fold can leave a non-finite value in b.
        pooled_sd = (float(statistics.stdev(both))
                     if len(both) > 1 and all(math.isfinite(v) for v in both) else float('nan'))
        rows.append({'trial': t.number, 'search_J': t.value,
                     'replicate_J': doc['replicate_J'],
                     'mean_J': statistics.fmean([t.value, doc['replicate_J']]),
                     'pooled_sd': pooled_sd,
                     'params': doc['params']})

    scored = [r for r in rows if r['mean_J'] is not None]
    # The predeclared rule: mean over both seeds, ties to the smaller spread.
    scored.sort(key=lambda r: (-r['mean_J'], r['pooled_sd']))

    print(f"\n{'trial':>6}{'search':>10}{'replicate':>11}{'mean':>9}{'sd':>9}  delta")
    for r in rows:
        if r['mean_J'] is None:
            print(f"{r['trial']:>6}{r['search_J']:>10.5f}{'--':>11}{'--':>9}{'--':>9}  "
                  f"not replicated yet")
            continue
        print(f"{r['trial']:>6}{r['search_J']:>10.5f}{r['replicate_J']:>11.5f}"
              f"{r['mean_J']:>9.5f}{r['pooled_sd']:>9.5f}  "
              f"{r['replicate_J'] - r['search_J']:+.5f}")

    doc = {'study': opt['study'], 'rule': 'mean over both seeds; ties to smaller '
                                          'pooled sd over all fold-trains',
           'rows': rows, 'ranked': [r['trial'] for r in scored],
           'selected': scored[0]['trial'] if scored else None,
           'complete': len(scored) == len(rows)}
    (sdir / 'replication.json').write_text(json.dumps(doc, indent=2), encoding='utf-8')
    with open(sdir / 'replication.csv', 'w', newline='', encoding='utf-8') as fh:
        w = _csv.DictWriter(fh, fieldnames=['trial', 'search_J', 'replicate_J',
                                            'mean_J', 'pooled_sd'])
        w.writeheader()
        w.writerows([{k: r[k] for k in w.fieldnames} for r in rows])

    if scored:
        sel = scored[0]
        (sdir / 'selected.yaml').write_text(
            f'# Selected by --replicate from {len(scored)} replicated finalist(s).\n'
            f'# Rule: {doc["rule"]}.\n'
            f'# trial {sel["trial"]}: search {sel["search_J"]:.5f}, replicate '
            f'{sel["replicate_J"]:.5f}, mean {sel["mean_J"]:.5f}\n'
            + yaml.safe_dump(sel['params'], sort_keys=True), encoding='utf-8')
        print(f"\nselected trial {sel['trial']} -> {sdir / 'selected.yaml'}")
        print(f"next: python tune/tune_optuna.py --verify --params "
              f"{sdir / 'selected.yaml'}")
        if len(scored) > 1:
            gap = sel['mean_J'] - scored[1]['mean_J']
            if gap < sel['pooled_sd']:
                print(f"NOTE: the gap to trial {scored[1]['trial']} is {gap:.5f}, inside "
                      f"the {sel['pooled_sd']:.5f} spread of the runs themselves. The "
                      f"top group is a group; report it as one.")
    if not doc['complete']:
        print(f"\n{len(rows) - len(scored)} finalist(s) not replicated yet -- the table "
              f"above is provisional.")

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
                    help='stage 3: retrain the selected config, score val and test')

    # --- stage 1: Plackett-Burman screening --------------------------------
    pbg = ap.add_argument_group(
        'stage 1: Plackett-Burman screening',
        'Three independent steps, in order. --pb-design and --pb-analyse are CPU '
        'only; --pb-screen needs a GPU. See tune/todo.md §1.')
    pbg.add_argument('--pb-design', action='store_true',
                     help='build/print the design, write design.json + design.csv, exit')
    pbg.add_argument('--pb-screen', action='store_true',
                     help='train this process share of the design (resumable)')
    pbg.add_argument('--pb-analyse', action='store_true',
                     help='contrasts, Lenth PSE, half-normal plot, emitted include: list')
    pbg.add_argument('--run', default=None,
                     help='which design rows to train: "all", "0-7", "3,5", or the '
                          'default round-robin over the SLURM array')
    pbg.add_argument('--pb-name', default=None,
                     help='override pb.name (a different name = a separate screen)')
    pbg.add_argument('--force', action='store_true',
                     help='retrain work that already has a result on disk (PB rows, '
                          'replication runs); the default is to skip it, which is what '
                          'makes both resumable')
    pbg.add_argument('--pb-allow-missing', action='store_true',
                     help='analyse an INCOMPLETE design; the result is provisional and '
                          'its contrasts are unbalanced')

    # --- stage 3: replication and selection ---------------------------------
    fg = ap.add_argument_group('stage 3: replication and final evaluation',
                               'See tune/todo.md §3.')
    fg.add_argument('--replicate', action='store_true',
                    help='rerun the top-k configs over the folds at a second seed')
    fg.add_argument('--replication-table', action='store_true',
                    help='rebuild the selection table from existing replication runs; '
                         'read-only, no GPU')
    fg.add_argument('--top-k', type=int, default=None,
                    help='how many finalists to replicate (default 5)')
    fg.add_argument('--max-trial', type=int, default=None,
                    help='pick finalists only from trials NUMBERED BELOW this, so '
                         'the replicated set matches the trial range being reported '
                         '(default replicate.max_trial in tune.yaml)')
    fg.add_argument('--seed', type=int, default=None,
                    help='seed for --replicate / --verify (default train.seed + 1 for '
                         'replication)')
    fg.add_argument('--params', default=None,
                    help='--verify this configuration instead of the study best: a '
                         'YAML/JSON file such as replication/../selected.yaml')
    fg.add_argument('--trial', type=int, default=None,
                    help='--verify this trial number instead of the study best')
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

    # Stage 1 first: none of it touches the study, the sampler or the journal.
    if args.pb_design:
        pb = pb_settings(cfg, opt, args)
        design = load_design(cfg, opt, train_cfg, pb)
        print(f'{pb["name"]}: {design["n_runs"]} runs '
              f'({design["n_factorial"]} factorial + {design["n_centre"]} centre), '
              f'{len(design["factors"])} factors, '
              f'{design["n_dummy_columns"]} dummy contrasts')
        print(f'  factors: {design["factors"]}')
        K = n_folds_for(opt)
        print(f'  {design["n_runs"]} rows x {K} fold(s) = {design["n_runs"] * K} '
              f'fold-trains at {design["epochs"]} epochs')
        print(f'  {design_path(pb_dir(pb))}')
        print(f'  {pb_dir(pb) / "design.csv"}')
        return
    if args.pb_screen:
        return pb_screen(cfg, opt, train_cfg, args)
    if args.pb_analyse:
        return pb_analyse(cfg, opt, train_cfg, args)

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
    if args.replicate:
        return replicate(cfg, opt, train_cfg, args)
    if args.replication_table:
        storage = make_storage(opt)
        study = get_study(opt, storage)
        rep = cfg.get('replicate') or {}
        return replication_table(opt, study, study_dir(opt),
                                 args.top_k or rep.get('top_k', 5),
                                 args.max_trial if args.max_trial is not None
                                 else rep.get('max_trial'))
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
        calibration_report(torch.cuda.get_device_name(device), elapsed,
                           int((cfg.get('train') or {}).get('epochs', 100)))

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
