# Reproducing RoadSight

Code for every result in the paper. Methods and their rationale are in the paper; this
file says how to regenerate each result and where it lands. Run everything from
`codebase/`. Every script resolves its paths from its own location.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # direct dependencies, exact versions
# or: pip install -r requirements-lock.txt   (the full tested environment, 92 packages)
wandb login                              # optional, run logging only
```

Both files pin torch 2.13.0 (CUDA 13.0 build) and Ultralytics 8.4.131, the versions of the
model-zoo sweep, which ran on RTX 6000 Ada (48 GB). Training needs
an NVIDIA GPU with a driver that supports CUDA 13.0 (R580 or newer).

A fresh Python 3.12 venv built from these pins was smoke-tested on 2026-09-29 (RTX 2080
Ti): every module imports; the dataset counts match; `kfold_split.py --dry-run` builds
a site-disjoint 5-fold partition and `loso_split.py --dry-run` rebuilds the published LOSO
partitions exactly; the recipe resolves; the committed checkpoint re-scores on test; and
one epoch of `train.yaml` training runs.

The dataset is in [`data/`](data/README.md) as released. Do not run
`dataset_prepare.py` to reproduce results: it re-splits the dataset.

## Results and how to regenerate them

| Result | Commands | Output (committed) |
|---|---|---|
| Dataset statistics | `python dataset_analysis.py` | figures and tables in `../paper-cvc/fig/dataset/` (created if missing) |
| Model zoo, 17 configs | `python train/train.py`<br>`python result/baseline/baseline_report.py` | [`result/baseline/baseline_report.md`](result/baseline/baseline_report.md) |
| K-fold, `yolo26n` | `python kfold/kfold_split.py`<br>`python kfold/kfold_train.py --seeds 0,1`<br>`python kfold/kfold_analysis.py` | [`kfold/result/kfold_results.md`](kfold/result/kfold_results.md) |
| K-fold, `rtdetr-l` and the paired comparison | `python kfold/kfold_train.py --family rtdetr --variant l --project run/kfold-rtdetr-l`<br>`python kfold/kfold_analysis.py --project run/kfold-rtdetr-l`<br>`python kfold/kfold_analysis.py --compare run/kfold-baseline run/kfold-rtdetr-l --names yolo26n rtdetr-l --heads one2many default` | [`kfold/result/rtdetr-l/`](kfold/result/rtdetr-l/kfold_results.md), [`kfold/result/paired_yolo26n_vs_rtdetr-l.md`](kfold/result/paired_yolo26n_vs_rtdetr-l.md) |
| Leave-one-season-out | `cd loso && python loso_split.py && python loso_train.py` | [`loso/result_loso/table_loso_results.md`](loso/result_loso/table_loso_results.md) |
| Edge benchmark (Table 8) | on each board: `cd bench && python bench.py --model yolo26n-zoo.pt --int8-sigmoids --out result/zoo` | [`bench/result/zoo/<board>.md`](bench/result/zoo/) and `.json` |

Order matters in two places. `loso_train.py` re-scores the pooled `yolo26n` from the model
zoo (`run/recipe/yolo26n/yolo26n/weights/best.pt`) as its control, so run
`train/train.py` first. `kfold_train.py` reads the folds that `kfold_split.py` writes to
`data/folds/`.

Headline numbers to compare against (test split):

- Model zoo: `yolo26n` mAP50-95 .433; `rtdetr-x` .488 is the most accurate.
- K-fold `yolo26n` (5 folds × 2 seeds): mAP50-95 .449 ± .016 (sd), corrected 95% CI [.419, .478].
- LOSO, LOSO minus pooled control on identical images: autumn −.081, summer −.282,
  winter −.318 mAP50-95.
- Edge: TensorRT FP16 end to end 10.17 ms on Orin NX and 11.55 ms on Orin Nano; NCNN FP16
  63.1 ms on Raspberry Pi 5.

## Training recipe

One recipe, `train/train.yaml`, for every result: COCO-pretrained weights, 100 epochs,
batch 16, image size 640, mosaic 0.5, `close_mosaic` 0, patience 100 (no early stop),
`best.pt` selected on `valid`, reported on `test`. Per family: YOLO26 uses the `MuSGD`
optimizer; the other families use Ultralytics' `auto` (AdamW); RT-DETR uses mosaic 0,
because at the default it trains at 1280 px. YOLO26 is scored through both heads and
reported through `one2many` (NMS). No hyperparameter search.

## Edge benchmark

`bench/` is self-contained: copy it and `data/` to the board. Before running:

- **Jetson:** install torch, torchvision and TensorRT from the board's JetPack, then set
  the power mode with `sudo nvpmodel -m 0` (both Jetsons ran MAXN SUPER).
- **Raspberry Pi 5:** `pip install ultralytics` plus the runtimes to test; fit active
  cooling.
- **Both:** stop the desktop session and anything polling the board.

`bench.py` pins the clocks itself (sudo), refuses to start on a busy board, exports every
format at FP32/FP16/INT8, runs each pair in its own process, and times 3 passes of 64
frames after 50 warmup frames. Each report states its board state, software versions and
dataset fingerprint. Two things to know when comparing:

- `precision_applied` is confirmed only for TensorRT; on CPU formats the precision is the
  export precision.
- NCNN and ExecuTorch cannot export the in-graph NMS, so their mAP is not comparable with
  the other rows.

## Reproducibility notes

- **`cache` differs between results.** The model zoo (Table 3, `run/recipe`) was
  trained before `train.yaml` set `cache: ram`, so at Ultralytics' default
  `cache=false`. K-fold and LOSO ran at `cache=true` (= `ram`). This is not a runtime
  knob: at `ram`, mosaic draws its companion images from the whole dataset, otherwise
  from a 64-image recency buffer, so training follows a different path. To regenerate
  the model zoo, run `train/train.py` with `cache=false` and the per-model args in
  [`result/baseline/args/`](result/baseline/args/). The LOSO pooled control is the
  `cache=false` zoo `yolo26n`; against a `cache=ram` pooled `yolo26n`, the
  LOSO-minus-pooled gaps move by at most .023 (`rebuttal/loso_pooled_cache.py`).
- **Determinism.** Each configuration is one training run. With the same configuration
  on the same machine, a re-run is bit-exact: `yolov8n` at `cache=false` on the RTX 6000
  Ada reproduces its Table 3 run in every epoch. On another GPU, or with a different
  `cache`, expect run-to-run noise (k-fold sd ≈ .016 mAP50-95) instead.
- **`rtdetr-x`.** Its first run diverged (NaN from epoch ~27); the reported number is a
  second run (`rtdetr-x-lr1e4`): AdamW, `lr0` 1e-4, momentum 0.9, `warmup_bias_lr` 0,
  mosaic 0. Setting `optimizer=AdamW` alone leaves momentum at 0.937 and
  `warmup_bias_lr` at 0.1, so pass all four (see
  [`result/baseline/args/rtdetr-x-lr1e4.yaml`](result/baseline/args/rtdetr-x-lr1e4.yaml)).
- **Edge-benchmark checkpoint.** Table 8 uses `bench/yolo26n-zoo.pt`, the model-zoo
  `yolo26n` (Table 3), with its reports in `bench/result/zoo/`. Exports take a fixed
  640x640 input, on which the checkpoint scores mAP50-95 .439 through `one2many` and .423
  through `one2one` (.433 and .430 with the rectangular batches of Table 3). The reports
  directly in `bench/result/` are an earlier session with `bench/best.pt`, another run of
  the same recipe (.452 and .429), and are superseded.
- **Test-split fingerprint.** The committed bench reports record
  `dataset.sha256 4ae89227…`. The released images were later stripped of embedded
  metadata without changing their pixels, so a fresh run reports `77a1ac6415c4…` for
  the same split.
- **Paper copies.** `dataset_analysis.py`, the split scripts, `kfold_analysis.py` and
  `loso_train.py` also write their tables into `../paper-cvc/` (a local link to the
  manuscript, gitignored). Without it they create a plain directory there. Set
  `paper_dir: null` in `loso/loso.yaml` to skip the LOSO copy.

## License

Code: AGPL-3.0 ([../LICENSE](../LICENSE)), inherited from Ultralytics. Dataset: CC BY 4.0
([../LICENSE-DATASET](../LICENSE-DATASET)).
