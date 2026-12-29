# RoadSight

> **Anonymized for double-blind review.** Author names, affiliations, acknowledgments and
> links that would identify them are withheld until the review concludes.

**A multi-season UAV dataset for real-time road intersection detection on edge devices.**

RoadSight is drone imagery of road junctions captured across three seasons,
annotated for three intersection types, and paired with a detector small enough to run
on a Jetson Orin or a Raspberry Pi 5. This repository holds the dataset preparation,
training, cross-validation and on-device benchmarking code, plus the project page
(`index.html`).

---

## Repository layout

```
roadsight/
├── codebase/            all dataset, training, evaluation and benchmark code
├── index.html           project page (GitHub Pages)
├── static/              assets for the project page
├── .github/workflows/   Pages deployment — publishes only index.html + static/
├── graphify-out/        generated knowledge graph of the codebase
├── LICENSE              AGPL-3.0 — the code
└── LICENSE-DATASET      CC BY 4.0 — the imagery, annotations and metadata
```

Everything operational is under [codebase/](codebase/) and documented in
[codebase/readme.md](codebase/readme.md). This file is the overview; that one is the
manual.

```
codebase/
├── dataset_prepare.py       Roboflow export → site-grouped stratified train/valid/test
├── image_metadata.py        per-image season, telemetry, GPS clustering into sites
├── dataset_analysis.py      dataset statistics report and figures
├── data/                    the prepared dataset, data.yaml, metadata.json
├── train/                   baseline training across model families (train.py, train.yaml)
├── kfold/                   site-grouped K-fold with corrected confidence intervals
├── loso/                    per-season evaluation and leave-one-season-out validation
├── bench/                   on-device export + latency benchmark (copy this folder to the board)
├── roihu/                   Slurm scripts for CSC's Roihu GH200 cluster
└── result/                  baseline sweep report and the model selection decision
```

## Dataset

1416 images, exported from Roboflow, three classes: `roundabout`, `t_intersection`,
`x_intersection`. Season is an image-level attribute, never a class.

| Split | Images | | Season | Images |
|---|---|---|---|---|
| train | 977 | | autumn | 610 |
| valid | 210 | | summer | 420 |
| test | 229 | | winter | 386 |

147 of the images are background negatives with no boxes. GPS is read from the DJI XMP
packet and clustered at 75 m into **62 capture sites**; coordinates are then withheld:
the released manifest keeps only the site id, and the released JPEGs carry no EXIF/XMP
(stripped losslessly at preparation time, pixels untouched).

The split is grouped by site and stratified on season × foreground/background. This is
load-bearing rather than cosmetic: the aircraft orbits a junction and captures tens of
near-duplicate frames, so a random split scores the detector on scenes it has already
memorised. Before grouping, 17 of 20 known sites spanned more than one split.
[codebase/data/SPLIT_METHODOLOGY.md](codebase/data/SPLIT_METHODOLOGY.md) records the
method, the invariants it verifies at build time, and the literature behind it.

## Model

`yolo26n` with the one2many (NMS) head, chosen against a predeclared rule from a 17-config
Stage 0 sweep over YOLOv8, YOLO11, YOLO26 and RT-DETR
([codebase/result/model_selection.md](codebase/result/model_selection.md)). The accuracy
ceiling is `rtdetr-x` (.488 test mAP50-95); `yolo26n` reaches 89% of that (.433) at 8% of its
workstation latency and 2.5% of its GFLOPs (5.8 vs 232.3), 93% of `rtdetr-l` (.465), and it
sits ahead of every YOLOv8 and YOLO11 variant at any scale. `rtdetr-x`'s number is from a
re-run: its first run diverged under an identical effective recipe. The full comparison table is in
[codebase/result/baseline/baseline_report.md](codebase/result/baseline/baseline_report.md).

## Results

**K-fold** (K=5, 2 seeds, site-grouped folds, all checkpoints scored on one held-out test
split). Test mAP50 **0.780 ± 0.027**, mAP50-95 **0.449 ± 0.016**. Per class, mAP50-95 runs
from .684 for roundabouts down to .279 for T-intersections — the three classes are not
equally learnable here. Quote the corrected (Nadeau–Bengio) interval, not the naive one;
the folds share training images and a test set.
→ [codebase/kfold/result/kfold_results.md](codebase/kfold/result/kfold_results.md)

**Cross-season.** One pooled checkpoint scored per season shows how it does on each season.
Leave-one-season-out retrains per fold and shows how it does on a season it has never seen,
which is a different and much harsher question: against the pooled control on identical
images, LOSO loses **.081 to .318 mAP50-95** depending on the held-out season, worst on
winter. Season generalisation, not pooled accuracy, is the open problem in this dataset.
→ [codebase/loso/result_loso/table_loso_results.md](codebase/loso/result_loso/table_loso_results.md)

**Edge benchmark.** Orin Nano, Orin NX and Raspberry Pi 5 (all 2026-12-29), one checkpoint
(the `yolo26n` of the Model section, md5 `ca20e553ef1b`), 640x640, batch 1, mAP on the
held-out test split. Latency is **end to end** (preprocess + inference + NMS) over 3 timed
passes of 64 frames after 50 warmup frames, clocks pinned and board state recorded before
and after. TensorRT is the fastest format on both Jetsons, and FP16 is the recommended
precision: **10.17 ms (98 FPS) on the Orin NX** and **11.55 ms (87 FPS) on the Orin Nano**,
of which 3.5 and 4.0 ms are the network itself, at no accuracy cost (mAP50-95 .423 vs .422
at FP32 on the NX). TensorRT INT8 is only 0.3 ms (NX) and 0.5 ms (Nano) faster than FP16 and
costs .029 and .038 mAP50-95 (exported with `--int8-sigmoids`). The Pi 5 has no GPU path. Its fastest pair is **NCNN FP16 at
63.1 ms (15.8 FPS)**, but NCNN cannot export the in-graph NMS, so its mAP is not comparable
with the other rows. The fastest Pi format on the same NMS path as the Jetson rows is MNN,
at 89.9 ms (11.1 FPS) for FP16.
→ [bench/result/zoo/](../../tree/rebuttal/codebase/bench/result/zoo) on the `rebuttal` branch for the per-board tables,
[yolo26n-zoo.pt](../../blob/rebuttal/codebase/bench/yolo26n-zoo.pt) for the weights and
[codebase/bench/bench.md](codebase/bench/bench.md) for the protocol. The reports
in `codebase/bench/result/` on this branch are from an earlier run (2026-09-22/23).

Both Jetsons ran in MAXN SUPER, so the two numbers answer "what does this board
deliver", not "which silicon is faster". Accuracy is a single validation pass per pair,
and the Pi recorded a temperature limit during its sweep (`0x0` before, `0x80000` after),
outside the timed passes.

## Getting started

```bash
# download and unpack the repository from the anonymous link, then:
cd roadsight/codebase
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
wandb login
cp .env.example .env        # add your Roboflow API key
```

Requires Python 3.9+ and an NVIDIA GPU with CUDA for any training to be practical.

```bash
python dataset_prepare.py                    # build data/ from the Roboflow export
python train/train.py                        # baseline training; config in train/train.yaml
python kfold/kfold_split.py -k 5 --seed 42   # build the folds
python kfold/kfold_train.py                  # cross-validate, then aggregate
cd loso && python loso_split.py && python loso_train.py
```

Benchmarking runs **on the target board**, not the workstation, and the board has to be
locked to a known power mode first — see the benchmark section of
[codebase/readme.md](codebase/readme.md).

## Notes on reading this repository

- **Test is the reported split.** Validation mAP appears in the tables but is a selection
  statistic: `best.pt` is chosen on it. Every generated table labels it as such.
- **Generated files say so.** Tables under `result/` carry a header naming the script that
  wrote them and the JSON that is their source of record. Edit the script, not the table.
- `data/folds`, `data/season` and `data/loso` are generated symlink trees and are
  gitignored. Rebuild them; do not commit them.
- `codebase/bench/best.pt` is the one checkpoint the repo tracks, because `bench/` is
  copied to the board as a unit. All other weights are ignored.
- **No tuning.** Every reported number uses the baseline recipe from
  `codebase/train/train.yaml`; hyperparameter search is out of scope. `codebase/roihu/`
  keeps the cluster launchers from an earlier tuning phase as a record only; the search
  code they call was removed with `tune/`.

## License

This repository is **dual-licensed**, because the code and the data carry different
obligations.

| | Licence | Covers |
|---|---|---|
| **Code** | [AGPL-3.0](LICENSE) | everything under `codebase/` |
| **Dataset** | [CC BY 4.0](LICENSE-DATASET) | the imagery, annotations, season/site metadata and split definitions under `codebase/data/` |
| **Project page** | CC BY-SA 4.0 | `index.html` and `static/`, as declared on the page itself |

**Why AGPL for the code.** The training, evaluation and benchmark scripts import
[Ultralytics](https://github.com/ultralytics/ultralytics) directly — including internal
modules such as `ultralytics.engine.exporter` and `ultralytics.utils.benchmarks` — and
Ultralytics is AGPL-3.0. A combined work inherits that licence, so a permissive licence
here would not be ours to grant. If you hold an Ultralytics Enterprise licence, your
terms with them govern your use of their code; this repository's own contribution
remains AGPL-3.0.

**The dataset is not encumbered by that.** It is data, not a derivative of any AGPL
software, and is released under CC BY 4.0 so it can be used freely — including
commercially — with attribution. GPS coordinates are withheld by design; see
[LICENSE-DATASET](LICENSE-DATASET).

## Citation

If you use the dataset or the code, please cite:

```bibtex
@misc{anonymous2026roadsight,
  title        = {RoadSight: A Multi-Season UAV Dataset for Real-Time Road
                  Intersection Detection on Edge Devices},
  author       = {Anonymous},
  year         = {2026},
  note         = {Dataset and code. Under double-blind review.}
}
```

Replace this entry with the published paper once one exists.

## Acknowledgments

Omitted for double-blind review.
