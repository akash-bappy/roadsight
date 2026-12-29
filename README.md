# RoadSight

> **Anonymized for double-blind review.** Author names, affiliations, acknowledgments and
> links that would identify them are withheld until the review concludes.

**A multi-season UAV dataset for real-time road intersection detection on edge devices.**

1416 drone frames of road junctions over 62 capture sites in summer, winter and autumn,
annotated with 3133 boxes in three classes (`roundabout`, `t_intersection`,
`x_intersection`), with a site-grouped train/valid/test split, the code for every
experiment in the paper, and the results it produced.

## Layout

```
codebase/
├── data/          the dataset (see data/README.md)
├── train/         model-zoo training, one recipe (train.yaml)
├── kfold/         site-grouped 5-fold cross-validation
├── loso/          leave-one-season-out validation
├── bench/         on-device benchmark and the per-board reports
├── result/        model-zoo comparison table
└── readme.md      how to reproduce each result
index.html, static/   project page
```

## Results

All on the held-out test split; each links to its committed source.

- **Model zoo** (17 configs: YOLOv8, YOLO11, YOLO26, RT-DETR): `yolo26n` reaches
  mAP50-95 .433 at 5.8 GFLOPs; the most accurate model, `rtdetr-x`, reaches .488 at
  232.3 GFLOPs. → [`baseline_report.md`](codebase/result/baseline/baseline_report.md)
- **K-fold** (`yolo26n`, 5 site-grouped folds × 2 seeds): mAP50-95 .449 ± .016,
  corrected 95% CI [.419, .478]. → [`kfold_results.md`](codebase/kfold/result/kfold_results.md)
- **Leave-one-season-out:** against a pooled control on identical images, a model that
  never saw the season loses .081 (autumn), .282 (summer) and .318 (winter) mAP50-95.
  → [`table_loso_results.md`](codebase/loso/result_loso/table_loso_results.md)
- **Edge:** TensorRT FP16 end to end 10.17 ms (98 FPS) on Jetson Orin NX and 11.55 ms
  (87 FPS) on Orin Nano; NCNN FP16 63.1 ms (16 FPS) on Raspberry Pi 5.
  → [`bench/result/zoo/`](codebase/bench/result/zoo/)

To reproduce any of these, see [`codebase/readme.md`](codebase/readme.md).

## License

Code: [AGPL-3.0](LICENSE), because it imports Ultralytics, which is AGPL-3.0. Dataset
(everything under `codebase/data/`): [CC BY 4.0](LICENSE-DATASET). Project page: CC BY-SA
4.0.

## Citation

```bibtex
@misc{anonymous2026roadsight,
  title        = {RoadSight: A Multi-Season UAV Dataset for Real-Time Road
                  Intersection Detection on Edge Devices},
  author       = {Anonymous},
  year         = {2026},
  note         = {Dataset and code. Under double-blind review.}
}
```

## Acknowledgments

Omitted for double-blind review.
