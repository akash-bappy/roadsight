# Re-run of the RT-DETR-l k-fold arm at batch 16

Retrains the RT-DETR-l arm of the site-grouped five-fold cross-validation on a GPU that
fits batch 16 (an RTX 4500 Ada, 24 GB), so that the arm matches the configuration of
`kfold/result/rtdetr-l/`. The checkpoints are then used for the site-level bootstrap of the
YOLO26n against RT-DETR-l difference.

An earlier re-run on an 11 GB card ran out of memory at batch 16 and fell back to batch 8.
Its fold means differed from `kfold/result/rtdetr-l/` by up to 0.031 mAP50-95, and it cannot
separate the batch change from seed variation.

## 1. Environment

```bash
git clone -b anonymization <repo-url> roadsight && cd roadsight/codebase
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt     # torch 2.13.0+cu130, ultralytics 8.4.131, thop 2.2.1
python -c "import torch, ultralytics; print(torch.__version__, ultralytics.__version__, torch.cuda.get_device_name(0))"
```

The lock file needs an NVIDIA driver that supports CUDA 13.0. Ultralytics 8.4.131 and
ultralytics-thop 2.2.1 are required: older Ultralytics lacks the per-image statistics the
bootstrap uses, and thop 2.0.x breaks RT-DETR. `rtdetr-l.pt` is downloaded on first use.

## 2. Folds

`data/folds/` is not tracked. Rebuild it and check that it matches the folds of the paper:

```bash
python kfold/kfold_split.py -k 5 --seed 42 --weight 0.5
for f in 0 1 2 3 4; do for s in train val; do
  echo "fold_$f $s $(ls data/folds/fold_$f/$s/images | wc -l) $(ls data/folds/fold_$f/$s/images | sort | md5sum | cut -c1-12)"
done; done
```

Expected output:

```text
fold_0 train 943 a7c00be0320f
fold_0 val 244 c52ad43d8cca
fold_1 train 947 37dfe20e329e
fold_1 val 240 e7ec6416be56
fold_2 train 944 085ba049bbd2
fold_2 val 243 0263339e7b37
fold_3 train 963 6d125add13f7
fold_3 val 224 877b75ef9520
fold_4 train 951 0042d05cd307
fold_4 val 236 6e6b69acb3b9
```

Stop if any line differs. The split also writes `../paper-cvc/fig/dataset/`, which can be
ignored.

## 3. Configuration

A copy of `kfold.yaml` with three runtime changes: results go to `kfold/result-rtx4500/`
so that the tracked `kfold/result/rtdetr-l/` is not overwritten, `min_batch: 16` makes an
out-of-memory error abort instead of halving the batch, and the W&B summary run is off.

```bash
sed -e 's#^  result_dir: kfold/result #  result_dir: kfold/result-rtx4500 #' \
    -e 's#^  min_batch: 4 #  min_batch: 16#' \
    -e 's#^  summary_run: true #  summary_run: false#' \
    kfold/kfold.yaml > kfold/kfold_rtx4500.yaml
diff kfold/kfold.yaml kfold/kfold_rtx4500.yaml    # exactly these three lines
```

The training recipe itself is read from `train/train.yaml` and is unchanged: 100 epochs,
batch 16, AdamW, `mosaic: 0.0`, `cache: ram`.

## 4. Training

```bash
export WANDB_MODE=disabled
python kfold/kfold_train.py --config kfold/kfold_rtx4500.yaml --dry-run \
  --family rtdetr --variant l --project run/kfold-rtdetr-l-rtx4500 --seeds 0   # prints "batch": 16
nohup python kfold/kfold_train.py --config kfold/kfold_rtx4500.yaml \
  --family rtdetr --variant l --project run/kfold-rtdetr-l-rtx4500 --seeds 0 \
  > rtdetr-l-rtx4500.log 2>&1 &
```

Five runs of 100 epochs. The 11 GB card took 5.3 h at batch 8. A killed sweep resumes with
`--folds 2,3,4` (the folds still missing).

## 5. Checks

```bash
grep -h batch_actual run/kfold-rtdetr-l-rtx4500/fold_*-seed_0/verify.json   # 16 in all five
cat kfold/result-rtx4500/rtdetr-l/kfold_results.md
```

Reference values from `kfold/result/rtdetr-l/` (test mAP50-95, seed 0):

| Fold | 1 | 2 | 3 | 4 | 5 | Mean |
|---|---|---|---|---|---|---|
| `kfold/result/rtdetr-l/` | 0.473 | 0.456 | 0.402 | 0.471 | 0.449 | 0.450 |
| batch 8 re-run | 0.456 | 0.480 | 0.433 | 0.474 | 0.464 | 0.462 |

A bitwise match is not expected on a different GPU, but the mean should be close to 0.450.

## 6. Files to return

Only `best.pt` is needed for the bootstrap. From `codebase/`:

```bash
tar -czf rtdetr-l-rtx4500.tgz --exclude='last.pt' \
  run/kfold-rtdetr-l-rtx4500 kfold/result-rtx4500 kfold/kfold_rtx4500.yaml rtdetr-l-rtx4500.log
```

About 330 MB. Unpack it in `codebase/` on the analysis machine. The paired comparison and
the site bootstrap are then run there against the YOLO26n fold checkpoints. Do not commit
the run directory, the result directory or the config copy.
