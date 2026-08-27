"""Marginal s/epoch across batch size and determinism. Costs ~50 BU, may save thousands.

WHY THIS IS A FREE LUNCH, AND WHY IT IS NOT A HYPERPARAMETER CHANGE
------------------------------------------------------------------
tune.yaml pins `nbs: 64`, so Ultralytics sets accumulate = round(nbs/batch) and
the OPTIMIZER sees an effective batch of 64 whatever `batch` is. Raising batch
16 -> 64 therefore changes:

    - the number of forward/backward passes per optimizer step  (4 -> 1)
    - BatchNorm statistic quality                               (better)

and NOT the update rule, the learning rate, or the loss normalisation. tune.yaml
records the fitness consequence as already measured on the 100-trial yolo26n
search: corr(batch, fitness) = -0.09, per-batch mean fitness spanning 0.0074
against a trial std of 0.0112 -- no signal.

So this is a throughput knob wearing a hyperparameter's clothes, and yolo11s was
measured at ~4.2 GB of a 120 GB GH200. `deterministic` is included because
tune.yaml calls it "somewhat faster" when off without quantifying it: it disables
cudnn.benchmark autotuning, and the cost of that is worth a number.

    python3 tune/bench_throughput.py --batches 16,32,64,128 --epochs 6
"""
import argparse, os, statistics, sys, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
import torch, yaml
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
CODEBASE = HERE.parent


_NOISY = ('ultralytics.utils.callbacks.wb', 'ultralytics.utils.callbacks.mlflow',
          'ultralytics.utils.callbacks.clearml', 'ultralytics.utils.callbacks.comet',
          'ultralytics.utils.callbacks.dvc')


def _purge(holder):
    """Drop tracker callbacks from a model or trainer. Rebinds rather than
    mutates: run_callbacks() may be iterating one of these lists."""
    for ev, fns in holder.callbacks.items():
        holder.callbacks[ev] = [
            f for f in fns
            if not getattr(f, '__module__', '').startswith(_NOISY)]


def marginal(model_name, data, batch, epochs, det, imgsz, workers, out):
    """s/epoch from gaps BETWEEN epoch-end stamps, so startup is excluded."""
    stamps = []
    m = YOLO(model_name)
    _purge(m)
    # The model-level purge alone is NOT enough: BaseTrainer.__init__ calls
    # add_integration_callbacks(self) and puts every tracker back on the trainer,
    # immediately before on_pretrain_routine_start fires. Same trap, and the same
    # fix, as tune_optuna.py's _purge_trainer -- here it also keeps MLflow's
    # per-epoch file writes out of the thing being timed.
    m.add_callback('on_pretrain_routine_start', _purge)
    m.add_callback('on_fit_epoch_end', lambda t: stamps.append(time.time()))
    t0 = time.time()
    m.train(model=model_name, data=data, epochs=epochs, batch=batch, imgsz=imgsz,
            nbs=64, optimizer='AdamW', lr0=0.001429, seed=0, deterministic=det,
            cache='ram', workers=workers, val=True, plots=False, save=False,
            project=str(out), name=f'b{batch}_det{int(det)}', exist_ok=True,
            verbose=False, device=0)
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    peak = torch.cuda.max_memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()
    del m; torch.cuda.empty_cache()
    return (statistics.median(gaps) if gaps else float('nan'),
            (stamps[0] - t0) if stamps else float('nan'), peak)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batches', default='16,32,64,128')
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--deterministic', default='1,0')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default='/scratch/project_2020497/tune-optuna/bench')
    a = ap.parse_args()

    cfg = yaml.safe_load((HERE / 'tune.yaml').read_text())['train']
    data = str(CODEBASE / cfg['data'])
    model, imgsz = cfg['model'], cfg['imgsz']
    print(f'{torch.cuda.get_device_name(0)}  {model} imgsz={imgsz} nbs=64 '
          f'epochs={a.epochs}\n')
    print(f"{'batch':>6}{'det':>5}{'s/epoch':>10}{'startup':>9}{'peak GB':>9}"
          f"{'vs b16':>9}{'BU/100ep':>10}")
    base = None
    for det in [bool(int(d)) for d in a.deterministic.split(',')]:
        for b in [int(x) for x in a.batches.split(',')]:
            try:
                s, st, pk = marginal(model, data, b, a.epochs, det, imgsz,
                                     a.workers, Path(a.out))
            except Exception as e:                          # noqa: BLE001
                print(f'{b:>6}{int(det):>5}   FAILED: {str(e)[:44]}')
                continue
            bu = (st + s * 100) / 3600 * 200
            if base is None:
                base = s
            print(f'{b:>6}{int(det):>5}{s:>10.2f}{st:>9.0f}{pk:>9.1f}'
                  f'{base / s:>8.2f}x{bu:>10.0f}')
    print('\nBU/100ep = one 100-epoch fold-train. Multiply by folds x trials.')


if __name__ == '__main__':
    main()
