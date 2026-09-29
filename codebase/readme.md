# RoadSight code

Dataset preparation, training, cross-validation, cross-season evaluation and the edge
benchmark for road intersection detection with Ultralytics YOLO. The root
[README](../README.md) is the overview; this file is the manual.

Every reported number comes from **one recipe**: the baseline recipe resolved from
`train/train.yaml`. Hyperparameter search is out of scope for this study, and no
tuned checkpoint or tuned configuration is part of the results.

## What is in this folder

```
codebase/
├── dataset_prepare.py     Roboflow export -> site-grouped stratified train/valid/test in data/
├── image_metadata.py      per-image season, telemetry and site clustering -> data/metadata.json
├── dataset_analysis.py    dataset statistics report and figures
├── requirements.txt
├── .env.example           Roboflow credentials template (copy to .env)
├── data/                  the released dataset: images, YOLO labels, data.yaml,
│                          metadata.json, tags.json, SPLIT_METHODOLOGY.md
├── train/                 baseline training across model families (train.py, train.yaml)
├── kfold/                 site-grouped K-fold of the baseline recipe; see kfold/README.md
├── loso/                  per-season evaluation and leave-one-season-out validation
├── bench/                 self-contained edge benchmark; see bench/bench.md
├── result/                baseline sweep report and the model selection decision
└── roihu/                 Slurm launchers and notes for a GH200 cluster (see below)
```

Generated and gitignored, rebuilt on demand: `run/` (checkpoints and Ultralytics
output), `wandb/`, `data/folds`, `data/season`, `data/loso` (symlink trees).

## Prerequisites and setup

- Python 3.9+, an NVIDIA GPU with CUDA for practical training speed.
- A Weights & Biases account if you want run logging (`wandb login`).
- A Roboflow API key only if you rebuild `data/` from the Roboflow project; the
  released dataset is already in `data/`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env        # only needed for dataset_prepare.py
```

All scripts resolve paths from their own location (`Path(__file__)`), so they run from
any working directory.

## Dataset

`data/data.yaml` is the pooled train/valid/test dataset. `data/metadata.json` holds one
record per image: season, Roboflow tags, capture site id, altitude and gimbal telemetry.
Latitude and longitude are withheld from the manifest, and the released JPEGs carry no
EXIF/XMP: `dataset_prepare.py` strips those segments when it copies an image into
`data/` (pixels are untouched). See
[data/SPLIT_METHODOLOGY.md](data/SPLIT_METHODOLOGY.md) for how the split is built and
verified.

```bash
python dataset_prepare.py --help     # rebuild data/ from the Roboflow export
python dataset_analysis.py           # dataset statistics and figures
```

## Baseline training

```bash
python train/train.py                # every family in train.yaml
python train/train.py yolo26         # one family
python train/train.py --eval         # re-score existing checkpoints, no training
```

The recipe per model family is in `train/train.yaml`; outputs go to `run/recipe/`. The
sweep report and the model choice are in [result/](result/):
[baseline_report.md](result/baseline/baseline_report.md) and
[model_selection.md](result/model_selection.md). Both `train.py` and `kfold_train.py`
halve the batch and retry on CUDA OOM down to `min_batch`, and flag any run that fell
back.

## K-fold cross-validation

```bash
python kfold/kfold_split.py -k 5 --seed 42 --weight 0.5   # build data/folds (once)
python kfold/kfold_train.py                                # train + evaluate every fold
python kfold/kfold_analysis.py                             # statistics and tables, no GPU
```

The 229 test images are held out of every fold, so all K checkpoints are scored on the
same unseen split; that test row is the reported result. Results are written to
`kfold/result/` (JSON is the source of record). The protocol, the corrected
(Nadeau–Bengio) interval and the paired comparison against `rtdetr-l` are documented in
[kfold/README.md](kfold/README.md) and
[kfold/cv_protocol_report.md](kfold/cv_protocol_report.md).

## Cross-season evaluation and LOSO

```bash
cd loso
python season_split.py      # per-season slices of the existing valid/test -> data/season
python season_val.py        # score one pooled checkpoint per season (no training)
python loso_split.py        # regroup all images by season -> data/loso
python loso_train.py        # leave-one-season-out: trains the baseline recipe per fold
python loso_train.py --eval # re-aggregate existing runs, no training
```

- `season_val.py` answers "how does one all-season model do on each season". It moves
  no image between splits. Its `season.yaml` still names the retired tuned checkpoint
  and has not been re-run on the baseline checkpoint; it is not part of the reported
  results.
- `loso_train.py` answers the harder question, "how does a model do on a season it has
  never seen". Each fold trains on two seasons and is tested on the third; validation is
  carved from the two training seasons only, with no capture site spanning the
  train/val boundary. The pooled baseline checkpoint is re-measured on the identical
  held-out images (`matched`) as the paired control.
- Outputs: [loso/result_loso/](loso/result_loso/), headline table
  [table_loso_results.md](loso/result_loso/table_loso_results.md). Read the `caveats`
  block in `loso_summary.json` before quoting anything.

Several scripts also copy their tables into a sibling manuscript checkout
(`paper_dir:` in `loso.yaml` / `season.yaml`, `PAPER_DATASET_DIR` in the split
scripts). Set `paper_dir: null` if you do not have one.

## Edge benchmark

Runs **on the target board** (Raspberry Pi 5, Jetson Orin Nano / NX), not on the
training machine. `bench/` is self-contained — `bench.py`, the benchmarked
checkpoint `best.pt` and `result/` — so copy that folder plus `data/` to the board.

```bash
cd bench
python bench.py                          # every format x FP32/FP16/INT8, test split
python bench.py --formats engine onnx    # a subset of formats
python bench.py --precisions 32 16       # skip INT8
python bench.py --repeats 5              # more timed passes per pair (default 3)
```

`bench.py` pins clocks, refuses to start on a busy board, cools down between pairs,
runs each (format, precision) pair in its own subprocess and records board state
before and after. The procedure and the checks to make before quoting a number are in
[bench/bench.md](bench/bench.md); which reports are current, and why earlier sweeps
were withdrawn, is in [bench/result/README.md](bench/result/README.md).

`best.pt` is the one `.pt` the repo tracks: `.gitignore` excludes `*.pt` and then
re-includes `/codebase/bench/best.pt`.

## Cluster scripts (`roihu/`)

Slurm launchers and setup notes from running the hyperparameter screen on a GH200
cluster. The search itself (`tune/`) was removed from the tree when tuning was dropped
from the study, so these launchers reference code that is no longer here. They are kept
as a record, not as a runnable pipeline.

## License

The code is **AGPL-3.0** ([../LICENSE](../LICENSE)): it imports Ultralytics directly,
including internal modules, and Ultralytics is AGPL-3.0.

The dataset under [data/](data/) is **CC BY 4.0**
([../LICENSE-DATASET](../LICENSE-DATASET)). GPS coordinates are withheld by design;
only the clustered site id is released.
