"""R1.5 optimiser control: YOLO26n on the official split with MuSGD (as Table 3) and with
AdamW (the settings `auto` resolved to for the other families, Appendix), seeds 0 and 1.
Uses train.py's own train() so the recipe is identical; only `optimizer` and its lr differ.

    WANDB_MODE=disabled python optim_control.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'train'))
import train as T  # noqa: E402

ADAMW = {'optimizer': 'AdamW', 'lr0': 0.001429, 'momentum': 0.9, 'warmup_bias_lr': 0.0}
ARMS = {f'musgd-s{s}': {'seed': s} for s in (0, 1)}
ARMS.update({f'adamw-s{s}': {'seed': s, **ADAMW} for s in (0, 1)})

cfg = T.load_config()
cfg['common']['project'] = str(HERE.parent / 'run' / 'rebuttal-optim')
cfg['wandb'] = {'project': 'RoadSight-rebuttal-optim', 'job_type': 'rebuttal'}
failed = []
for arm, ov in ARMS.items():
    try:
        T.train('yolo26', 'n', cfg, arm, ov)
    except Exception as e:
        T.LOGGER.error(f'{arm} failed: {e}')
        failed.append(arm)
    finally:
        T._release()
sys.exit(1 if failed else 0)
