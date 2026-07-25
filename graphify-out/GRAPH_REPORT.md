# Graph Report - .  (2026-07-25)

## Corpus Check
- 19 files · ~82,390 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 256 nodes · 436 edges · 13 communities
- Extraction: 81% EXTRACTED · 17% INFERRED · 2% AMBIGUOUS · INFERRED: 76 edges (avg confidence: 0.76)
- Token cost: 226,745 input · 0 output

## Community Hubs (Navigation)
- Dataset Audit Pipeline
- Roboflow Dataset Preparation
- Paper and Project Page
- Publication Figure Generation
- Training and Benchmarking Docs
- Dataset Pipeline Overview Figure
- Carousel 4 Placeholder Imagery
- Carousel 2 Placeholder Imagery
- Carousel 3 Placeholder Imagery
- Carousel 1 Placeholder Imagery
- YOLO Training Entrypoint

## God Nodes (most connected - your core abstractions)
1. `build_report()` - 19 edges
2. `_save()` - 19 edges
3. `generate_figures()` - 12 edges
4. `main()` - 12 edges
5. `class_name()` - 11 edges
6. `class_color()` - 11 edges
7. `add_sample_montage()` - 11 edges
8. `_class_boxplot()` - 10 edges
9. `download_roboflow_export()` - 9 edges
10. `fig_bbox_wh_by_class()` - 9 edges

## Surprising Connections (you probably didn't know these)
- `Primary Annotation in CVAT` --semantically_similar_to--> `Roboflow Annotation Policy and Re-Triage`  [INFERRED] [semantically similar]
  static/pdfs/appendix.pdf → todo.md
- `Secondary Review and Consensus Quality Assurance` --semantically_similar_to--> `Label Validator (integer class ids, label presence)`  [INFERRED] [semantically similar]
  static/pdfs/appendix.pdf → todo.md
- `5-Fold Cross-Validation Evaluation` --semantically_similar_to--> `Stratified + Grouped Split (StratifiedGroupKFold)`  [INFERRED] [semantically similar]
  README.md → todo.md
- `Class Weight Balancing (Roundabout 1.32 / Intersection 1.0)` --semantically_similar_to--> `Loss Balancing Search Space (box, cls, dfl)`  [INFERRED] [semantically similar]
  README.md → codebase/tune.yaml
- `Appendix F: Data Folder Schema (train/val/test images and labels)` --shares_data_with--> `Dataset YAML Layout Expectations (../data, kfold splits)`  [INFERRED]
  static/pdfs/appendix.pdf → codebase/readme.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **W&B Hyperparameter Sweep Flow** — readme_hyperparameter_tuning_wandb, codebase_readme_wandb_sweep, codebase_tune_sweep_config, codebase_tune_bayes_objective, codebase_requirements_hpo_backends [EXTRACTED 1.00]
- **Annotation Design Decision Set (boundaries, taxonomy, season, crossings)** — static_pdfs_appendix_unified_boundary_definitions, static_pdfs_appendix_annotation_process, todo_three_class_taxonomy, todo_no_pedestrian_crossing_class, todo_season_as_image_attribute [INFERRED 0.85]
- **Edge Deployment Benchmark Chain** — index_benchmark_highlights, index_yolov11s_best_tradeoff, index_edge_deployment_tensorrt, index_kfold_validation_results, codebase_readme_benchmarking [INFERRED 0.85]
- **Carousel Hero Visual Composition (subject, tonal split, aspect framing)** — static_images_carousel1_dead_tree_silhouette, static_images_carousel1_dune_light_shadow_composition, static_images_carousel1_wide_cinematic_hero_aspect, static_images_carousel1_carousel_slide_asset [INFERRED 0.75]
- **Three-Band Landscape Composition (sky / dune / clay pan with tree silhouettes)** — static_images_carousel2_deep_blue_sky_gradient, static_images_carousel2_red_sand_dune_backdrop, static_images_carousel2_white_clay_pan_surface, static_images_carousel2_dead_camelthorn_trees [INFERRED 0.85]
- **Desert Scene Composition (subject, backdrop, palette)** — static_images_carousel3_dead_camelthorn_trees, static_images_carousel3_red_dune_backdrop, static_images_carousel3_high_contrast_color_palette, static_images_carousel3_deadvlei_desert_scene [INFERRED 0.85]
- **Unreplaced Academic Project-Page Template Assets** — static_images_carousel3_carousel_slide_image, static_images_carousel3_project_page_carousel, static_images_carousel3_template_placeholder_asset, static_images_carousel3_domain_mismatch_with_road_scenes [INFERRED 0.75]
- **Three-Band Layered Landscape Composition (sky / dune / pan with tree silhouette)** — static_images_carousel4_deep_blue_sky_negative_space, static_images_carousel4_red_sand_dune, static_images_carousel4_cracked_clay_pan_floor, static_images_carousel4_dead_camelthorn_tree [INFERRED 0.85]
- **Hero Banner Design Intent: wide crop, high-contrast palette, uncluttered copy space** — static_images_carousel4_widescreen_banner_crop, static_images_carousel4_complementary_color_composition, static_images_carousel4_deep_blue_sky_negative_space, static_images_carousel4_website_carousel_slide_asset [INFERRED 0.75]
- **Four-Stage ROADSIGHT Pipeline: capture, curate, dataset, benchmark** — static_images_overview_raw_aerial_images, static_images_overview_preprocessing_and_annotation, static_images_overview_proposed_dataset, static_images_overview_training_and_evaluation [EXTRACTED 1.00]
- **Edge Deployment Readiness: small input, small model, quantized runtime** — static_images_overview_resize_940x640, static_images_overview_yolov11s_best_model, static_images_overview_tensorrt_fp16_optimization, static_images_overview_accuracy_latency_tradeoff [INFERRED 0.85]
- **Dataset Integrity Controls: filtering, negatives, class balance, split design** — static_images_overview_quality_filtering, static_images_overview_background_images, static_images_overview_class_balance, static_images_overview_dataset_split_scheme [INFERRED 0.85]

## Communities (13 total, 0 thin omitted)

### Community 0 - "Dataset Audit Pipeline"
Cohesion: 0.08
Nodes (43): add_image_size_figure(), add_sample_montage(), add_validation_figure(), analyze_image_properties(), _apply_style(), _aspect_label(), build_report(), calc_stats() (+35 more)

### Community 1 - "Roboflow Dataset Preparation"
Cohesion: 0.09
Nodes (41): backfill_images(), build_image_index(), build_label_index(), build_roboflow_label_index(), copy_sample(), download_from_roboflow(), download_roboflow_export(), find_version_info() (+33 more)

### Community 2 - "Paper and Project Page"
Cohesion: 0.07
Nodes (37): scikit-learn Dependency, Academic Project Page Template, Class-Wise Bounding Box Statistics, BibTeX Entry roadsight2026 (ACM MM '26), Biomimetics and Intelligent Systems Group (BISG), University of Oulu, Nerfies Project Page, ROADSIGHT Dataset (969 images, 1355 instances, 2 classes), ROADSIGHT: A Multi-Season UAV Dataset for Real-Time Road Intersection Detection on Edge Devices (+29 more)

### Community 3 - "Publication Figure Generation"
Cohesion: 0.12
Nodes (35): class_color(), class_name(), _apply_style(), _by_class(), _class_boxplot(), _class_ticklabels(), fig_annotated_samples(), fig_annotation_coverage() (+27 more)

### Community 4 - "Training and Benchmarking Docs"
Cohesion: 0.08
Nodes (32): Baseline Training Procedure (train.py), Inference/Export Benchmark (bench.py), Common Run Artifacts (best.pt, results.csv, confusion matrices), Dataset YAML Layout Expectations (../data, kfold splits), Hardcoded Absolute Path Portability Problem, K-Fold Training Procedure (kfold_train.py), Per-Fold Metric Merging (merge_kfold_results.py), Suggested End-to-End Training Workflow (+24 more)

### Community 5 - "Dataset Pipeline Overview Figure"
Cohesion: 0.17
Nodes (20): Accuracy vs Latency Trade-off for Edge Deployment, 62 Background (Negative) Images out of 969, Bounding-Box Labels: roundabout and intersection, Class Balance: 1355 instances (43.2% roundabout / 56.8% intersection), Annotation with CVAT, Train/Val/Test Split (678/145/146 images), Detector Sweep: YOLOv8 / v11 / v12 and RT-DETR, variants n s m l x, Instance Distribution Across Dataset Splits (bar chart) (+12 more)

### Community 6 - "Carousel 4 Placeholder Imagery"
Cohesion: 0.33
Nodes (10): Arid Outdoor Scene / Harsh Environment Imagery, Complementary Blue-Orange Color Composition, Pale Clay Pan / Salt Flat Floor, Dead Camelthorn Tree (Foreground Subject), Deep Blue Gradient Sky as Negative Space, Carousel Slide 4: Desert Landscape Photograph, Generic Stock Placeholder Imagery (Non-Domain Content), Red Sand Dune Ridge (Mid-ground) (+2 more)

### Community 7 - "Carousel 2 Placeholder Imagery"
Cohesion: 0.39
Nodes (8): Project Page Carousel Slide Asset, Dead Camelthorn Trees (foreground subject), Deep Blue Sky Gradient (upper third), Deadvlei-style Desert Landscape Photograph (carousel2.jpg), High-Contrast Wide Banner Composition, Placeholder Stock Imagery (unmodified template asset), Red Sand Dune Backdrop, Cracked White Clay Pan Surface

### Community 8 - "Carousel 3 Placeholder Imagery"
Cohesion: 0.36
Nodes (8): Carousel Slide 3 Image Asset, Dead Camelthorn Trees on Cracked Clay Pan, Deadvlei-Style Desert Landscape Photograph, Subject-Matter Mismatch with RoadSight Road-Scene Domain, High-Contrast Ochre/Blue Visual Palette, Project Page Image Carousel Component, Red Sand Dune and Clear Blue Sky Backdrop, Unmodified Template Placeholder Asset

### Community 9 - "Carousel 1 Placeholder Imagery"
Cohesion: 0.53
Nodes (6): Project Page Carousel Slide Asset, Dead Tree Silhouette on Salt Pan, Desert Dune Landscape Photograph (carousel1.jpg), Diagonal Light/Shadow Dune Composition, Unreplaced Academic Project-Page Template Placeholder, Wide 16:9 Cinematic Hero Framing

### Community 11 - "YOLO Training Entrypoint"
Cohesion: 0.67
Nodes (3): clear_gpu_memory(), Clear GPU memory and cache, train_all_variants()

## Ambiguous Edges - Review These
- `Academic Project Page Template` → `Placeholder Sample PDF (template leftover)`  [AMBIGUOUS]
  static/pdfs/sample.pdf · relation: conceptually_related_to
- `Desert Dune Landscape Photograph (carousel1.jpg)` → `Unreplaced Academic Project-Page Template Placeholder`  [AMBIGUOUS]
  static/images/carousel1.jpg · relation: references
- `Deadvlei-style Desert Landscape Photograph (carousel2.jpg)` → `Placeholder Stock Imagery (unmodified template asset)`  [AMBIGUOUS]
  static/images/carousel2.jpg · relation: conceptually_related_to
- `Deadvlei-Style Desert Landscape Photograph` → `Subject-Matter Mismatch with RoadSight Road-Scene Domain`  [AMBIGUOUS]
  static/images/carousel3.jpg · relation: references
- `Carousel Slide 4: Desert Landscape Photograph` → `Generic Stock Placeholder Imagery (Non-Domain Content)`  [AMBIGUOUS]
  static/images/carousel4.jpg · relation: conceptually_related_to
- `UAV Capture Conditions (5472x3648, 3:2; winter/summer/autumn; sunny/overcast)` → `YOLO Model Performance Scatter: mAP50 vs mAP50-95`  [AMBIGUOUS]
  static/images/overview.jpg · relation: conceptually_related_to
- `Quality Filtering (exclude blurry, irrelevant, badly exposed)` → `62 Background (Negative) Images out of 969`  [AMBIGUOUS]
  static/images/overview.jpg · relation: conceptually_related_to

## Knowledge Gaps
- **14 isolated node(s):** `Common Run Artifacts (best.pt, results.csv, confusion matrices)`, `HPO Backends (ray[tune], optuna, hyperopt)`, `scikit-learn Dependency`, `BibTeX Entry roadsight2026 (ACM MM '26)`, `Biomimetics and Intelligent Systems Group (BISG), University of Oulu` (+9 more)
  These have ≤1 connection - possible missing edges or undocumented components.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `Academic Project Page Template` and `Placeholder Sample PDF (template leftover)`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `Desert Dune Landscape Photograph (carousel1.jpg)` and `Unreplaced Academic Project-Page Template Placeholder`?**
  _Edge tagged AMBIGUOUS (relation: references) - confidence is low._
- **What is the exact relationship between `Deadvlei-style Desert Landscape Photograph (carousel2.jpg)` and `Placeholder Stock Imagery (unmodified template asset)`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `Deadvlei-Style Desert Landscape Photograph` and `Subject-Matter Mismatch with RoadSight Road-Scene Domain`?**
  _Edge tagged AMBIGUOUS (relation: references) - confidence is low._
- **What is the exact relationship between `Carousel Slide 4: Desert Landscape Photograph` and `Generic Stock Placeholder Imagery (Non-Domain Content)`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `UAV Capture Conditions (5472x3648, 3:2; winter/summer/autumn; sunny/overcast)` and `YOLO Model Performance Scatter: mAP50 vs mAP50-95`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `Quality Filtering (exclude blurry, irrelevant, badly exposed)` and `62 Background (Negative) Images out of 969`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._