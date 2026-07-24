# RoadSight — Dataset Restructuring TODO

> Work is **paused pending Roboflow annotation**. The scripted steps run when you resume.

## Status / decisions locked
- **3 detection classes:** `roundabout`, `t_intersection`, `x_intersection`. (Current data is 2 classes: `roundabout`=585, `intersection`=770 instances, 969 images.)
- **No `pedestrian_crossing` class.** Crossings occur mostly *within* X-intersections, so they're treated as an incidental feature subsumed by the `x_intersection` box — not a separate detection target.
- **Season (summer/winter) is an image-level attribute (Roboflow tag), never a class.** Used only for stratified splitting + per-season evaluation.
- **Annotation done in Roboflow**; the leakage-safe split + per-season eval are done locally afterward.

## Annotation policy (do this in Roboflow — the next step)
1. **Keep** `roundabout` boxes as-is.
2. **Re-triage every current `intersection` (class 1) box** into `t_intersection` or `x_intersection` — count the arms at the junction: **3 arms → T, 4 arms → X**.
3. **Crossing boxes:** any box currently drawn around a pedestrian crossing → **merge into the enclosing `x_intersection`** (or `t_intersection`) box if it sits at a junction; **delete** it if it's a rare standalone mid-block crossing. Do **not** create a crossing class.
4. **Tag season:** add image tag `summer` / `winter` to every image. Upload the two seasons as separate **batches** to bulk-tag quickly (the `9xxx` filename block looks like one such batch).
5. **Background negatives:** add the 60 `9xxx` unlabeled images as **null images**.
6. **Health Check:** confirm per-class counts. If `t_intersection` or `x_intersection` ends up very small (< ~75 instances), reconsider merging — but the current plan is to keep all three.
7. **Export YOLOv11** into `codebase/data/` (or a fresh `codebase/data_v2/`). This also fixes the 69 malformed `0.0` labels and drops the inert `cls: [1.32, 1.0]` key in `data.yaml` for free.

## Post-annotation TODO (scripted locally, when you resume)
- **`build_manifest.py`** — pull Roboflow tags → `codebase/data/metadata.csv` (`image_id, season, location_id`). If tags aren't in the export, pre-fill `season` from batch/filename ranges.
- **Label validator** — assert integer class ids only; every image has a label or is an intended null.
- **Stratified + grouped split** — rewrite `codebase/data/data_split.py` (currently plain `train_test_split`, lines 15-16) and `codebase/data/kfold_create.py` (plain `KFold`, line 76) to use **`StratifiedGroupKFold`** (sklearn, already in `requirements.txt`): stratify on `class-presence × season`, **group by `location_id`** to stop the same intersection appearing in both train and test across seasons. Also include the null images (currently dropped at `kfold_create.py:201`) and fix the hardcoded `/home/ubuntu/...` path (`data_split.py:6`).
- **`eval_per_season.py`** — from `metadata.csv`, build `val_summer.txt` / `val_winter.txt` and run `model.val()` on each → report **mAP(summer)** vs **mAP(winter)**.

## Leakage guard (important)
If the same intersections were shot in both seasons, a random split leaks (summer of a location in train, winter of it in test → inflated mAP). The `location_id` group + `StratifiedGroupKFold(groups=...)` prevents this; Roboflow's own random split does not. Capture `location_id` during annotation if at all possible.

## References justifying the annotation design (peer-reviewed, verified)

**Intersection-type taxonomy (roundabout / T / X):**
- Erramaline, A., Badard, T., Côté, M.-P., Duchesne, T., & Mercier, O. (2022). *Identification of Road Network Intersection Types from Vehicle Telemetry Data Using a Convolutional Neural Network.* ISPRS International Journal of Geo-Information, 11(9), 475. https://doi.org/10.3390/ijgi11090475
  — Classifies intersections into shape-based types (crossroad/X, T-junction, Y-junction) with a CNN. Direct precedent that intersection **type** is a valid, learnable annotation target.
- Eltaher, F., Miralles-Pechuán, L., Courtney, J., & McKeever, S. (2023). *Detecting Road Intersections from Satellite Images using Convolutional Neural Networks.* Proc. 38th ACM/SIGAPP Symposium on Applied Computing (SAC '23). https://doi.org/10.1145/3555776.3578728
  — CNN intersection detection from overhead imagery; supports the aerial detection setting.

**Weather/season as an image-level attribute (tag), not an object class:**
- Yu, F., Chen, H., Wang, X., Xian, W., Chen, Y., Liu, F., Madhavan, V., & Darrell, T. (2020). *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning.* CVPR 2020. https://arxiv.org/abs/1805.04687
  — Annotates weather (incl. snowy), scene, and time-of-day as **image-level attributes separate from bounding-box classes** — canonical precedent for treating season as a tag, and for reporting metrics per attribute.

**Seasonal / adverse-condition domain gap (why summer+winter, stratify, per-season eval):**
- Sakaridis, C., Dai, D., Van Gool, L., et al. (2021). *ACDC: The Adverse Conditions Dataset with Correspondences for Semantic Driving Scene Understanding.* ICCV 2021 (extended in IEEE TPAMI, 2025). — Snow/fog/rain/night degrade perception; the **snow** split is the direct winter analogue.
- Maddern, W., Pascoe, G., Linegar, C., & Newman, P. (2017). *1 year, 1000 km: The Oxford RobotCar Dataset.* Int. J. Robotics Research, 36(1). https://doi.org/10.1177/0278364916679498 — Same routes across seasons/conditions; classic evidence that seasonal appearance change degrades perception, motivating season-aware splits/eval.

**Honest framing for the write-up:** these justify the *component decisions* (type-based intersection classes; aerial CNN detection; weather-as-attribute; seasonal domain gap). The specific *combination* — aerial/UAV intersection-**type** detection across summer **and** winter — is the gap your own ROADSIGHT dataset fills, so cite these as motivation/precedent, not as prior datasets that already did it. On the crossing decision: crosswalk detection is generally treated as a **separate task** from intersection typing, so excluding it from an intersection-*type* taxonomy is a defensible scoping choice.

## Verification (after resume)
1. Export loads; no non-integer class ids: `grep -rlE '^[0-9]+\.[0-9]' codebase/data/*/labels` returns nothing.
2. `kfold_create.py` per-fold report shows each **class and each season** within a few % across folds; nulls spread across folds.
3. `metadata.csv` rows == image count; every image has a `season`.
4. Quick baseline (`train.py`, few epochs) — all 3 classes appear in the confusion matrix.
5. `eval_per_season.py` returns two mAP numbers without error.
