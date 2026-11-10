"""R1.5 training controls that exist in no result file or document (batch 2).

  adamw   YOLO26 s/m/l/x with AdamW at the settings `auto` gave the other families, seed 0.
          The MuSGD partner is the paper's Table 3 run (result/baseline/baseline_results.json),
          so it is not retrained; n has 2 seeds of both arms in optim_control.py.
  mosaic  YOLO26n with mosaic 0 (the RT-DETR setting), seeds 0 and 1; partners are
          run/rebuttal-optim/yolo26n-musgd-s{0,1} (mosaic 0.5).

Not retrained on purpose: the 17-configuration zoo. Its checkpoints are lost (see
RoadSight--CVC27/todo_results/task2/README.md), its scores are on record, and the located-only
shift is estimated on the k-fold checkpoints instead (rebuttal.tex F.1).

Idempotent: a job whose eval.json exists is skipped. min_batch = batch, so an OOM fails the job
instead of silently halving the batch; run_train.sh retries failures alone.

    YOLO_CONFIG_DIR=... WANDB_MODE=disabled python rebuttal/control_train.py --stream big|small|all [--list]
"""
import argparse
import copy
import fcntl
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CB = HERE.parent
sys.path.insert(0, str(CB / 'train'))
import train as T  # noqa: E402

ADAMW = {'optimizer': 'AdamW', 'lr0': 0.001429, 'momentum': 0.9, 'warmup_bias_lr': 0.0}
# (project, family, variant, arm, overrides)
BIG = [('rebuttal-optim', 'yolo26', v, 'adamw-s0', {'seed': 0, **ADAMW}) for v in ('x', 'l')]
SMALL = [('rebuttal-mosaic', 'yolo26', 'n', f'mosaic0-s{s}', {'seed': s, 'mosaic': 0.0}) for s in (0, 1)] + \
        [('rebuttal-optim', 'yolo26', v, 'adamw-s0', {'seed': 0, **ADAMW}) for v in ('s', 'm')]
# batch 3 (option 2, 2026-11-09): the 8 Table 3 configurations on either Pareto front, retrained
# with the paper's protocol (seed 0) for a located-only column. rtdetr-x: AdamW lr 1e-4, as the
# reported run. Runs on the RTX 6000 Ada that trained Table 3 (run_rtx6000.sh): reruns on the
# RTX 4500 did not reproduce Table 3 (discarded_rtx4500/), so cross-machine numbers are not used.
Z = 'rebuttal-front'
FRONT_BIG = [(Z, 'rtdetr', 'x', '', {'optimizer': 'AdamW', 'lr0': 1e-4}), (Z, 'rtdetr', 'l', '', {}),
             (Z, 'yolo26', 'x', '', {})]
FRONT_SMALL = [(Z, 'yolov8', 'n', '', {}), (Z, 'yolo11', 'n', '', {}), (Z, 'yolo11', 's', '', {}),
               (Z, 'yolo26', 'n', '', {}), (Z, 'yolo26', 's', '', {})]
# YOLO26 s-x AdamW are compared with Table 3 MuSGD, so they are also re-run on the RTX 6000
ADAMW_SX = [('rebuttal-optim', 'yolo26', v, 'adamw-s0', {'seed': 0, **ADAMW}) for v in ('s', 'm', 'l', 'x')]
# batch 4 (2026-11-09): Table 3 was trained with cache=false (train.yaml moved to cache=ram on
# 2026-09-18, b1e901c, which changes mosaic sampling). The original Table 3 checkpoints are in
# run/recipe/, so the R1.5 s-x partners are those runs; the AdamW arms must share cache=false.
# yolov8n with cache=false checks that this machine reproduces a Table 3 run.
C0 = {'cache': False}
ADAMW_SX_C0 = [('rebuttal-optim-c0', 'yolo26', v, 'adamw-s0', {'seed': 0, **ADAMW, **C0})
               for v in ('x', 'l', 'm', 's')]
REPRO = [('rebuttal-repro', 'yolov8', 'n', '', dict(C0))]
STREAMS = {'big': BIG, 'small': SMALL, 'all': BIG + SMALL,
           'front_big': FRONT_BIG, 'front_small': FRONT_SMALL, 'front': FRONT_BIG + FRONT_SMALL,
           'adamw_sx': ADAMW_SX, 'rtx6000': FRONT_SMALL + FRONT_BIG + ADAMW_SX,
           'table3cfg': ADAMW_SX_C0 + REPRO}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stream', choices=STREAMS, default='all')
    ap.add_argument('--list', action='store_true', help='print job status and exit')
    ap.add_argument('--reverse', action='store_true',
                    help='walk the job list from the end (second GPU worker; jobs are claimed by flock)')
    a = ap.parse_args()
    base = T.load_config()
    base['common']['min_batch'] = base['common']['batch']
    base['wandb'] = {'project': 'RoadSight-rebuttal', 'job_type': 'rebuttal'}
    failed = []
    locks = HERE / '.locks'
    locks.mkdir(exist_ok=True)
    jobs = STREAMS[a.stream][::-1] if a.reverse else STREAMS[a.stream]
    for project, family, variant, arm, ov in jobs:
        cfg = copy.deepcopy(base)
        cfg['common']['project'] = str(CB / 'run' / project)
        n = cfg['families'][family]['stem'].format(v=variant) + (f'-{arm}' if arm else '')
        done = (CB / 'run' / project / n / 'eval.json').exists()
        if a.list:
            print(f'{"done" if done else "todo"}  {project}/{n}')
            continue
        if done:
            continue
        # two workers (one per GPU) share the list: a job held by the other worker is skipped;
        # flock is released by the kernel if a worker dies, so a crash leaves no stale claim
        lk = open(locks / f'{project}__{n}.lock', 'w')
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lk.close()
            continue
        try:
            if (CB / 'run' / project / n / 'eval.json').exists():   # finished while we waited
                continue
            T.train(family, variant, cfg, arm, ov)
        except Exception as e:
            T.LOGGER.error(f'{project}/{n} failed: {e}')
            failed.append(n)
        finally:
            T._release()
            lk.close()
    if failed:
        print('FAILED:', ' '.join(failed))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
