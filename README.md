# RoadSight

**A multi-season UAV dataset for real-time road intersection detection on edge devices.**

RoadSight is drone imagery of road junctions captured across three seasons,
annotated for three intersection types, and paired with a detector small enough to run
on a Jetson Orin or a Raspberry Pi 5. This repository holds the dataset preparation,
training, cross-validation and on-device benchmarking code, plus the project page
published at <https://akashshingha850.github.io/roadsight/>.

The work is part of a thesis; the manuscript itself lives in a separate repository.

---

## Repository layout

```
roadsight/
├── codebase/            all dataset, training, evaluation and benchmark code
├── index.html           project page (GitHub Pages)
├── static/              assets for the project page
├── .github/workflows/   Pages deployment — publishes only index.html + static/
├── graphify-out/        generated knowledge graph of the codebase
├── todo.md              dataset restructuring log and the annotation policy
<!-- ├── publication_plan.md  target venues, their rules, and the route to submission -->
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
packet and clustered at 75 m into **62 capture sites**; coordinates are then withheld
from the released manifest, only the site id survives.

The split is grouped by site and stratified on season × foreground/background. This is
load-bearing rather than cosmetic: the aircraft orbits a junction and captures tens of
near-duplicate frames, so a random split scores the detector on scenes it has already
memorised. Before grouping, 17 of 20 known sites spanned more than one split.
[codebase/data/SPLIT_METHODOLOGY.md](codebase/data/SPLIT_METHODOLOGY.md) records the
method, the invariants it verifies at build time, and the literature behind it.

## Model

`yolo26n` with the one2many (NMS) head, chosen against a predeclared rule from a 17-config
Stage 0 sweep over YOLOv8, YOLO11, YOLO26 and RT-DETR
([codebase/result/model_selection.md](codebase/result/model_selection.md)). It reaches 93%
of `rtdetr-l`'s test mAP50-95 (.433 vs .465) at 13% of its end-to-end latency and 5% of
its GFLOPs (5.8 vs 108.0), and it sits ahead of every YOLOv8 and YOLO11 variant at any
scale. The full comparison table is in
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

**Edge benchmark.** All three boards were re-run on 2026-09-18/19 against one checkpoint
(`best.pt`, md5 `7dc03b7fa9b5`), 640x640, batch 1, scored on the held-out test split, each
board locked to a known power mode with its state recorded before and after. TensorRT on
the Orin NX reaches **3.7 ms/im (270 FPS) at FP16** with no accuracy cost (mAP50-95 .4299
vs .4297 at FP32); the Orin Nano reaches 4.69 ms (213 FPS) on the same pair. The Pi 5 has
no GPU path — its best is **NCNN FP32 at 65.6 ms (15.3 FPS)**. INT8 is not worth it here: it
saves 0.4 ms on the NX and is 0.2 ms *slower* than FP16 on the Nano, while costing
.049 and .040 mAP50-95 respectively.
→ [codebase/bench/result/](codebase/bench/result/) for the per-board tables,
[codebase/bench/bench.md](codebase/bench/bench.md) for the protocol.

Each board ran at its own maximum power mode (NX 40W, Nano 25W), so those two numbers
answer "what does this board deliver", not "which silicon is faster". Every figure is a
single export-and-validate per pair: no warmup, no repeats, so no variance. Treat the
ordering as sound and any individual millisecond as approximate.
The 2026-08-24 and 08-25/26 sweeps remain withdrawn and must not be quoted;
[codebase/bench/result/README.md](codebase/bench/result/README.md) records why.

## Getting started

```bash
git clone https://github.com/akashshingha850/roadsight.git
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
<!-- - **Where this is going.** [publication_plan.md](publication_plan.md) holds the venue
  rules (IEEE IV 2027 and T-ITS), what each one allows for supplementary material and
  code release, and the work still outstanding before either submission. -->
- `tune/` is empty in the current tree. The hyperparameter search described in
  [codebase/readme.md](codebase/readme.md) and in the Roihu Slurm scripts is not checked
  in yet.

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
@misc{bappy2026roadsight,
  title        = {RoadSight: A Multi-Season UAV Dataset for Real-Time Road
                  Intersection Detection on Edge Devices},
  author       = {Bappy, Akash Shingha and Ariram, Siva and
                  M{\"a}enp{\"a}{\"a}, Timo and R{\"o}ning, Juha},
  year         = {2026},
  howpublished = {\url{https://github.com/akashshingha850/roadsight}},
  note         = {Dataset and code. Accompanying paper in preparation.}
}
```

Replace this entry with the published paper once one exists — see
[publication_plan.md](publication_plan.md) for the target venues.

## Acknowledgments

[Ultralytics](https://github.com/ultralytics/ultralytics) for YOLO, [Weights &
Biases](https://wandb.ai/) for experiment tracking, [Roboflow](https://roboflow.com/) for
annotation hosting, and CSC — IT Center for Science, Finland for Roihu compute.

## Contact

Open an issue on this repository.
