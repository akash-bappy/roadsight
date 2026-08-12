# Graph Report - .  (2026-08-12)

## Corpus Check
- 49 files · ~288,092 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 552 nodes · 860 edges · 36 communities (34 shown, 2 thin omitted)
- Extraction: 86% EXTRACTED · 12% INFERRED · 1% AMBIGUOUS · INFERRED: 107 edges (avg confidence: 0.84)
- Token cost: 355,716 input · 62,778 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Roboflow Dataset Preparation|Roboflow Dataset Preparation]]
- [[_COMMUNITY_Box Geometry and Baseline Metrics|Box Geometry and Baseline Metrics]]
- [[_COMMUNITY_Image Telemetry and Metadata|Image Telemetry and Metadata]]
- [[_COMMUNITY_Results Summarization|Results Summarization]]
- [[_COMMUNITY_Training and HPO Guides|Training and HPO Guides]]
- [[_COMMUNITY_Per-Attribute Evaluation|Per-Attribute Evaluation]]
- [[_COMMUNITY_Image Property Statistics|Image Property Statistics]]
- [[_COMMUNITY_Class Co-occurrence Statistics|Class Co-occurrence Statistics]]
- [[_COMMUNITY_Figure Generation|Figure Generation]]
- [[_COMMUNITY_Annotated Frame Montage|Annotated Frame Montage]]
- [[_COMMUNITY_Pipeline Overview Figure|Pipeline Overview Figure]]
- [[_COMMUNITY_Report Rendering|Report Rendering]]
- [[_COMMUNITY_Season Tag Resolution|Season Tag Resolution]]
- [[_COMMUNITY_Capture Site and Season Tables|Capture Site and Season Tables]]
- [[_COMMUNITY_Model Evaluation Figures|Model Evaluation Figures]]
- [[_COMMUNITY_Montage Sample Selection|Montage Sample Selection]]
- [[_COMMUNITY_Class Taxonomy Decisions|Class Taxonomy Decisions]]
- [[_COMMUNITY_Split Strategy and Leakage Guard|Split Strategy and Leakage Guard]]
- [[_COMMUNITY_Annotation Protocol Appendices|Annotation Protocol Appendices]]
- [[_COMMUNITY_Paper Framing and Venue|Paper Framing and Venue]]
- [[_COMMUNITY_Box Size Distribution Figure|Box Size Distribution Figure]]
- [[_COMMUNITY_Project Page and Publication Metadata|Project Page and Publication Metadata]]
- [[_COMMUNITY_Hyperparameter Search Design|Hyperparameter Search Design]]
- [[_COMMUNITY_Dataset Composition Tables|Dataset Composition Tables]]
- [[_COMMUNITY_Related Aerial Datasets|Related Aerial Datasets]]
- [[_COMMUNITY_Table Rendering and LaTeX|Table Rendering and LaTeX]]
- [[_COMMUNITY_Training Run Logging|Training Run Logging]]
- [[_COMMUNITY_Dataset Analysis Report|Dataset Analysis Report]]
- [[_COMMUNITY_Spatial Distribution Heatmap|Spatial Distribution Heatmap]]
- [[_COMMUNITY_Integer-Snapping Tuner|Integer-Snapping Tuner]]
- [[_COMMUNITY_Class Abbreviation Helpers|Class Abbreviation Helpers]]
- [[_COMMUNITY_Dataset Identity Conflict|Dataset Identity Conflict]]
- [[_COMMUNITY_ACM LaTeX Class|ACM LaTeX Class]]
- [[_COMMUNITY_ACM Tagged LaTeX Class|ACM Tagged LaTeX Class]]

## God Nodes (most connected - your core abstractions)
1. `main()` - 23 edges
2. `build_report()` - 21 edges
3. `tune.yaml — YOLO26 Tuning Configuration` - 16 edges
4. `add_sample_montage()` - 13 edges
5. `generate_figures()` - 12 edges
6. `Table: Baseline detector comparison` - 12 edges
7. `add_class_season_venn()` - 11 edges
8. `download_roboflow_export()` - 11 edges
9. `Active Search Space (22 genes)` - 11 edges
10. `build_tag_stats()` - 10 edges

## Surprising Connections (you probably didn't know these)
- `Appendix D: Occlusion and Metadata Plan` --semantically_similar_to--> `build_manifest.py (Roboflow tags -> metadata.csv)`  [INFERRED] [semantically similar]
  static/pdfs/appendix.pdf → todo.md
- `Background Negatives as Null Images` --semantically_similar_to--> `UAV Data Collection Protocol`  [INFERRED] [semantically similar]
  todo.md → paper/main.pdf
- `Leakage Guard: StratifiedGroupKFold by location_id` --semantically_similar_to--> `Joint Season x Foreground/Background Stratified Split`  [INFERRED] [semantically similar]
  todo.md → paper/main.pdf
- `Appendix H: Performance Metrics Definitions` --semantically_similar_to--> `Fitness = box mAP50-95 Alone`  [INFERRED] [semantically similar]
  static/pdfs/appendix.pdf → codebase/tune.yaml
- `sample.pdf — Template Placeholder File` --conceptually_related_to--> `ROADSIGHT Project Page`  [AMBIGUOUS]
  static/pdfs/sample.pdf → index.html

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Intersection Taxonomy Evolution (2-class -> 3-class, unresolved)** — readme_two_class_taxonomy, roadsight_acm_2026_rebbutal_reply_c2_two_class_defence, todo_three_class_retriage, dataset_dataset_analysis_report_three_class_taxonomy, paper_main_taxonomy_blocking_decision [INFERRED 0.85]
- **Ultralytics Tuner Genetic Algorithm Mechanism and Its Citations** — codebase_tune_search_space, codebase_tune_eshelman1993, codebase_tune_beyer_schwefel2002, codebase_tune_beyer1995, codebase_tune_fitness_map5095, codebase_tune_int_param_snapping [EXTRACTED 1.00]
- **Season-Aware, Leakage-Safe Splitting and Evaluation Flow** — todo_season_as_image_attribute, todo_build_manifest, todo_leakage_guard_stratifiedgroupkfold, todo_eval_per_season, paper_main_stratified_split, dataset_dataset_analysis_report_capture_season [INFERRED 0.85]
- **Class-by-Season Qualitative Sampling Matrix** — dataset_sample_annotated_frames_grid_layout, dataset_sample_annotated_frames_summer_column, dataset_sample_annotated_frames_winter_column, dataset_sample_annotated_frames_autumn_column, dataset_sample_annotated_frames_all_classes_row [EXTRACTED 1.00]
- **Three-Class Road Junction Taxonomy** — dataset_sample_annotated_frames_roundabout, dataset_sample_annotated_frames_t_intersection, dataset_sample_annotated_frames_x_intersection, dataset_sample_annotated_frames_color_coded_legend [EXTRACTED 1.00]
- **Detection Difficulty Factors Illustrated** — dataset_sample_annotated_frames_snow_occlusion, dataset_sample_annotated_frames_overlapping_boxes, dataset_sample_annotated_frames_scale_variation, dataset_sample_annotated_frames_class_cooccurrence [INFERRED 0.85]
- **Road Junction Class Taxonomy Plotted in Width-Height Space** — dataset_bbox_width_height_scatter_roundabout, dataset_bbox_width_height_scatter_t_intersection, dataset_bbox_width_height_scatter_x_intersection, dataset_bbox_width_height_scatter_figure [EXTRACTED 1.00]
- **Bounding Box Geometry Characterization (Axes plus Derived Insights)** — dataset_bbox_width_height_scatter_width_px, dataset_bbox_width_height_scatter_height_px, dataset_bbox_width_height_scatter_object_scale_distribution, dataset_bbox_width_height_scatter_aspect_ratio_correlation [INFERRED 0.85]
- **Season Panels Partition the 1,186-Image Dataset** — dataset_class_season_venn_panel_all_images, dataset_class_season_venn_panel_summer, dataset_class_season_venn_panel_winter, dataset_class_season_venn_panel_autumn [EXTRACTED 1.00]
- **R/T/X Co-occurrence Structure Under the Independence Model** — dataset_class_season_venn_class_r_roundabout, dataset_class_season_venn_class_t_intersection, dataset_class_season_venn_class_x_intersection, dataset_class_season_venn_mutual_independence_test, dataset_class_season_venn_pairwise_phi [EXTRACTED 1.00]
- **Spatial Distribution Analysis of Object Centres** — dataset_object_center_heatmap, dataset_object_center_heatmap_normalized_center_coordinates, dataset_object_center_heatmap_instance_count_metric, dataset_object_center_heatmap_aspect_matched_binning, dataset_object_center_heatmap_lower_center_bias [INFERRED 0.85]
- **Three-class intersection taxonomy shared by both dataset tables** — dataset_table_dataset_composition_roundabout, dataset_table_dataset_composition_t_intersection, dataset_table_dataset_composition_x_intersection, dataset_table_dataset_composition_table, dataset_table_instance_size_categories_table [EXTRACTED 1.00]
- **Dataset characterized along split, class-frequency, and object-scale axes** — dataset_table_dataset_composition_split_protocol, dataset_table_dataset_composition_class_imbalance, dataset_table_instance_size_categories_size_thresholds, dataset_table_dataset_composition_background_images [INFERRED 0.85]
- **Three capture seasons jointly partition the dataset reported by the season table** — dataset_table_capture_season_summer, dataset_table_capture_season_winter, dataset_table_capture_season_autumn, dataset_table_capture_season_table [EXTRACTED 1.00]
- **Capture metadata stratifies the 1,186 images by season, GPS site, and split** — dataset_table_capture_season_metadata_json, dataset_table_capture_geography_gps_site_clusters, dataset_table_capture_season_split_partition, dataset_table_capture_geography_telemetry_coverage [INFERRED 0.85]
- **Nano-scale detectors form the accuracy/compute efficiency frontier** — results_table_baseline_results_yolov8n, results_table_baseline_results_yolo11n, results_table_baseline_results_yolo12n, results_table_baseline_results_capacity_saturation, results_table_baseline_results_gflops [INFERRED 0.85]
- **Per-class bounding-box geometry profile (width/height/area/aspect over three classes)** — dataset_table_class_geometry_roundabout, dataset_table_class_geometry_t_intersection, dataset_table_class_geometry_x_intersection, dataset_table_class_geometry_box_area, dataset_table_class_geometry_aspect_ratio, dataset_table_class_geometry_normalised_units [EXTRACTED 1.00]
- **RoadSight four-stage pipeline: acquisition to preprocessing/annotation to dataset to training/evaluation** — fig_overview_raw_aerial_images, fig_overview_preprocessing_and_annotation, fig_overview_proposed_dataset, fig_overview_training_and_evaluation [EXTRACTED 1.00]
- **Detector benchmark sweep evaluated on the mAP50 vs mAP50-95 scatter** — fig_overview_yolo_family, fig_overview_rt_detr, fig_overview_map50_vs_map5095_scatter, fig_overview_yolov11s_best_model, fig_overview_tensorrt_fp16_optimization [EXTRACTED 1.00]
- **Dataset composition: two classes distributed across three splits and summarized by the instance histogram** — fig_overview_class_roundabout, fig_overview_class_intersection, fig_overview_dataset_split, fig_overview_instance_distribution_chart, fig_overview_dataset_statistics [EXTRACTED 1.00]
- **Confidence-Threshold Trade-off Analysis (precision, recall, F1 sweeps)** — figures_best_model_panel_b_precision_confidence, figures_best_model_panel_c_recall_confidence, figures_best_model_panel_d_f1_confidence, figures_best_model_confidence_threshold_selection [INFERRED 0.85]
- **UAV Roundabout/Intersection Detection Pipeline: annotated data to evaluated predictions** — figures_annotation_preview_uav_imagery, figures_annotation_preview_bbox_convention, figures_annotation_preview_class_taxonomy, figures_best_model_per_class_evaluation, figures_best_model_panel_f_qualitative_detections [INFERRED 0.85]

## Communities (36 total, 2 thin omitted)

### Community 0 - "Roboflow Dataset Preparation"
Cohesion: 0.06
Nodes (60): backfill_images(), build_image_index(), build_label_index(), build_roboflow_label_index(), copy_sample(), download_from_roboflow(), download_roboflow_export(), fetch_project_images() (+52 more)

### Community 1 - "Box Geometry and Baseline Metrics"
Cohesion: 0.07
Nodes (39): All classes aggregate geometry (2611 instances), Metric: normalised aspect ratio (w/h), Metric: normalised box area (fraction of frame), Metric: normalised box height, Metric: normalised box width, Normalised-units convention (fraction of frame), Class: roundabout (378 instances, largest boxes), Finding: roundabouts occupy ~5x the frame area of intersections (+31 more)

### Community 2 - "Image Telemetry and Metadata"
Cohesion: 0.11
Nodes (31): alt_band(), _attr(), _cached_telemetry(), _captured_at(), cluster_locations(), haversine_m(), image_records(), image_telemetry() (+23 more)

### Community 3 - "Results Summarization"
Cohesion: 0.12
Nodes (27): baseline_table(), best_run_per_model(), collect_runs(), _current_classes(), _epoch_record(), _fitness(), load_summary(), main() (+19 more)

### Community 4 - "Training and HPO Guides"
Cohesion: 0.08
Nodes (28): Baseline Training Workflow, Dataset YAML Path Contract, Hardcoded Absolute Path Portability Issue, K-Fold Train then Merge Workflow, RoadSight Training Code Guide, tune_wandb.py Sweep Runner, ray[tune] / optuna / hyperopt HPO backends, ultralytics dependency (+20 more)

### Community 5 - "Per-Attribute Evaluation"
Cohesion: 0.13
Nodes (24): _apply_style(), load_classes_from_yaml(), Load class names from data.yaml., build_subset(), evaluate(), group_label(), group_rows(), main() (+16 more)

### Community 6 - "Image Property Statistics"
Cohesion: 0.12
Nodes (20): analyze_image_properties(), _aspect_label(), _band_share(), build_geography_stats(), build_report(), calc_stats(), list_images(), list_labels() (+12 more)

### Community 7 - "Class Co-occurrence Statistics"
Cohesion: 0.12
Nodes (21): Class-Presence Partition (Disjoint Exactly-That-Combination Regions), Class R (roundabout), n = 378, Class T (t_intersection), n = 752, Class X (x_intersection), n = 507, Combination-by-Season Dependence (chi2 = 202.4, dof = 14, Cramer's V = 0.292), Rationale: Equal Fixed Circles, Area Encodes Nothing, Class Co-occurrence Venn Small Multiples by Season, Mutual Independence Test [R][T][X] (chi2 = 465.2, dof = 4) (+13 more)

### Community 8 - "Figure Generation"
Cohesion: 0.13
Nodes (20): add_class_season_venn(), add_sample_montage(), class_color(), class_name(), _clear_legend(), generate_figures(), _load_display(), _prune_retired_artefacts() (+12 more)

### Community 9 - "Annotated Frame Montage"
Cohesion: 0.16
Nodes (20): Multi-Class Row, Autumn Season Column, Multi-Class Co-Occurrence Within A Frame, Colour-Coded Class Legend, Annotated Sample Frames Montage, 4x3 Class-by-Season Grid Layout, data/metadata.json Season Source, Overlapping Nested Bounding Boxes (+12 more)

### Community 10 - "Pipeline Overview Figure"
Cohesion: 0.16
Nodes (20): RoadSight Pipeline Overview Figure, Class: intersection, Class: roundabout, Annotation with CVAT (bounding-box labeling tool), Train/Val/Test Split (678/145/146 images, 3 splits), Dataset Statistics: 969 images (62 background), 1,355 instances (43.2% / 56.8%), Instance Distribution Across Dataset Splits (grouped bar chart), YOLO Model Performance Scatter: mAP50 vs mAP50-95 (+12 more)

### Community 11 - "Report Rendering"
Cohesion: 0.16
Nodes (16): _esc(), generate_html_report(), generate_markdown_report(), _img_data_uri(), main(), _md_table(), _paper_rel(), Write the full annotation-issue list as CSV.      The summary in dataset_analysi (+8 more)

### Community 12 - "Season Tag Resolution"
Cohesion: 0.15
Nodes (17): build_tag_stats(), image_tags(), stem -> [tag, ...] from data/tags.json, or {} when it has not been written., Where season/tag information came from, for report provenance., stem -> season, from the data/metadata.json manifest.      Preferred over the ra, stem -> season, from the Roboflow tags.      A stem tagged both summer and winte, stem -> capture season, from the ingest_log.csv sidecars under images/., stem -> capture season: the manifest first, then the tags, then the sidecars. (+9 more)

### Community 13 - "Capture Site and Season Tables"
Cohesion: 0.19
Nodes (16): 56 GPS capture-site clusters (loc_001-loc_056), Median relative flight altitude metric per site (21-90 m), Rationale: 0 of 56 sites appear in more than one split, giving location-disjoint splits with no geographic leakage, Table: Dataset composition by capture site, Telemetry coverage: 884 of 1,186 images carry GPS metadata, Unknown site group (302 images, 25.5%, no GPS telemetry), Autumn capture season (380 images, 32.0%, 860 instances), Rationale: near-equal season shares (35.4/32.5/32.0%) show deliberate seasonal balancing for appearance robustness (+8 more)

### Community 14 - "Model Evaluation Figures"
Cohesion: 0.19
Nodes (16): Axis-Aligned Bounding-Box Annotation Convention with Class-ID Labels, Two-Class Taxonomy: Class 0 roundabout / Class 1 intersection, Annotation Preview Figure (Aerial Road Junction Dataset Samples), Extreme Object Scale Variation Across Annotated Junctions, Seasonal and Illumination Diversity (Snow-Covered Winter vs. Autumn/Green Scenes), Nadir UAV/Drone Aerial Imagery of Road Infrastructure, Operating-Point Selection at Confidence 0.392 to Maximize F1, Best Model Evaluation Figure (Six-Panel A-F Results Composite) (+8 more)

### Community 15 - "Montage Sample Selection"
Cohesion: 0.15
Nodes (12): _exemplar_score(), Instance, _labelled_frames(), _normalise_overrides(), parse_label_file(), Every frame that carries at least one box, with its season and class mix.      R, How well one frame shows `class_id`: the area of its clearest box.      Area alo, MONTAGE_FRAMES in either shape -> [((row, col), frame_ref), ...].      Accepts t (+4 more)

### Community 16 - "Class Taxonomy Decisions"
Cohesion: 0.17
Nodes (13): roboflow dependency, Mosaic Can Synthesise Unlabelled Junctions, Inverse-Frequency Class Weights [1.32, 1.0], Two-Class Taxonomy (roundabout, intersection), C2: Coarse Two-Class Taxonomy Defence, MCOD (Li et al., ACM MM'25), Background Negatives as Null Images, RoadSight Dataset Restructuring TODO (+5 more)

### Community 17 - "Split Strategy and Leakage Guard"
Cohesion: 0.15
Nodes (13): scikit-learn dependency, Small Sparsely-Annotated Dataset Regime, Capture Season Composition (summer/winter/autumn), Class-Balanced but Not Scale-Balanced Split, Joint Season x Foreground/Background Stratified Split, Appendix E: Data Splitting Algorithm, ACDC: Adverse Conditions Dataset (Sakaridis et al., ICCV 2021), BDD100K (Yu et al., CVPR 2020) (+5 more)

### Community 18 - "Annotation Protocol Appendices"
Cohesion: 0.22
Nodes (11): Fitness = box mAP50-95 Alone, Unified Boundary Protocol, Geometry-Only Data Minimisation (GDPR), Two-Pass Annotation Review, Appendix B: Four-Step Annotation Process, Appendix C: Privacy and GDPR Anonymization Note, Appendix H: Performance Metrics Definitions, Appendix D: Occlusion and Metadata Plan (+3 more)

### Community 19 - "Paper Framing and Venue"
Cohesion: 0.22
Nodes (11): Nadir-Aerial Geometric Augmentation Bounds, Box-Centre Spatial Prior, UAV Data Collection Protocol, Novelty Framing Decision (dataset vs benchmark vs methodology), main.pdf — WACV 2027 Datasets Track Outline, main.tex (review/camera-ready toggle), WACV 2027 LaTeX Author Kit, WACV 2027 Datasets Track (+3 more)

### Community 20 - "Box Size Distribution Figure"
Cohesion: 0.25
Nodes (11): Motivation for Multi-Scale Anchors / Detector Input Resolution, Width-Height Linear Correlation (Near-Square Aspect Ratio), Roundabouts Occupy the Large-Scale Tail; Intersections Cluster Small, Bounding Box Width vs Height Scatter (Dataset Figure), Bounding Box Height (px) — Y Axis, Object Scale Distribution — Small-Object Dominance, Class: roundabout (378 annotated instances), Scatter Point Series JSON (points_by_class) (+3 more)

### Community 21 - "Project Page and Publication Metadata"
Cohesion: 0.24
Nodes (11): Academic Project Page Template (Nerfies), BibTeX roadsight2026 (ACM MM '26), Biomimetics and Intelligent Systems Group, University of Oulu, YOLO/RT-DETR Detector Benchmark Table, Jetson Orin Nano Export/Precision Benchmark, ROADSIGHT Project Page, Four Stated Contributions, sample.pdf — Template Placeholder File (+3 more)

### Community 22 - "Hyperparameter Search Design"
Cohesion: 0.22
Nodes (9): batch Gene Only Moves BatchNorm Quality, Beyer & Schwefel 2002, Evolution Strategies, tune_results.csv Schema Lock, Eshelman & Schaffer 1993, BLX-alpha Crossover, Integer Gene Snapping (batch to multiples of 8), Jocher et al. 2026, Ultralytics YOLO26, Muon Optimizer (Jordan et al. 2024 / Liu et al. 2025), Fixed MuSGD Optimizer (never 'auto') (+1 more)

### Community 23 - "Dataset Composition Tables"
Cohesion: 0.42
Nodes (9): Background (negative) images, Class imbalance across intersection types, Class: roundabout, Train/valid/test split protocol (70/15/15), Class: t_intersection, Table: Dataset composition by split, Class: x_intersection, Frame-area size thresholds (small/medium/large) (+1 more)

### Community 24 - "Related Aerial Datasets"
Cohesion: 0.28
Nodes (9): Related-Work Positioning as Complementary, C1: Dataset Scale Defence, DOTA (Xia et al., CVPR 2018), iSAID (Zamir et al., CVPRW 2019), Roundabout Aerial Images (Puertas et al., Data 2022), Spatial-Relationship-Aware Robotics Dataset (Wang et al., ACM MM'25), UAVDT (Du et al., ECCV 2018), UTUAV (Lepin et al., Drones) (+1 more)

### Community 25 - "Table Rendering and LaTeX"
Cohesion: 0.25
Nodes (8): add_table_figures(), _latex_table(), Escape a cell value for LaTeX, and map the unicode we actually emit., Write a booktabs `tabular` beside the PNG/JSON, for the paper to \\input.      O, Render a table as PNG + companion JSON + a booktabs `.tex`.      Three artefacts, Emit the tables that replaced four low-density figures.      split_distribution,, _render_table(), _tex_escape()

### Community 26 - "Training Run Logging"
Cohesion: 0.25
Nodes (6): _log_config(), _log_finals(), _log_per_class(), Log the hyperparameters Ultralytics skips because we opened the run ourselves., Log per-class metrics and validation speed, at the step the integration is on., Log the end-of-run table and results.png before Ultralytics finishes the run.

### Community 27 - "Dataset Analysis Report"
Cohesion: 0.29
Nodes (8): Bounding-Box Geometry Statistics, Class Combinations by Capture Season (Venn), dataset_analysis.py (report generator), Zero Annotation Validation Issues, Dataset Analysis Report (1,186 images, 3 classes), COCO-Scaled Instance Size Categories, Three-Class Taxonomy (roundabout, t_intersection, x_intersection), Class Co-Occurrence Shortcut Threat

### Community 28 - "Spatial Distribution Heatmap"
Cohesion: 0.43
Nodes (7): Object Centre Spatial Heatmap (Figure), Annotation Spatial Coverage / Sanity Check, Aspect-Ratio-Matched Binning Grid (18 x-bins x 12 y-bins), Dataset Analysis Figure Pipeline (data source for the heatmap), Instance Count per Spatial Bin (colour metric, max 44), Lower-Centre Spatial Bias of Annotated Objects, Normalised Bounding-Box Centre Coordinates (x centre, y centre)

### Community 29 - "Integer-Snapping Tuner"
Cohesion: 0.33
Nodes (3): ConfigTuner, Tuner that snaps declared hyperparameters to integers.      Ultralytics' Tuner i, Tuner

### Community 31 - "Class Abbreviation Helpers"
Cohesion: 0.50
Nodes (4): class_abbrev_legend(), class_abbrev_map(), Short axis/table labels: roundabout -> R, t_intersection -> T.      Class names, `R = roundabout, T = t_intersection, X = x_intersection`.

### Community 32 - "Dataset Identity Conflict"
Cohesion: 0.67
Nodes (4): ROADSIGHT Dataset Snapshot (969 images, 2 classes), Blocking Decision: Which Dataset Is This Paper About?, YOLO-Native Dataset Layout, Appendix F: Data Folder Schema

## Ambiguous Edges - Review These
- `W&B Sweep Hyperparameter Tuning` → `tune.yaml — YOLO26 Tuning Configuration`  [AMBIGUOUS]
  codebase/tune.yaml · relation: conceptually_related_to
- `ROADSIGHT Project Page` → `sample.pdf — Template Placeholder File`  [AMBIGUOUS]
  static/pdfs/sample.pdf · relation: conceptually_related_to
- `Small Sparsely-Annotated Dataset Regime` → `UAV Data Collection Protocol`  [AMBIGUOUS]
  paper/main.pdf · relation: conceptually_related_to
- `Train/Valid/Test Split Provenance` → `Qualitative Dataset Diversity Evidence`  [AMBIGUOUS]
  paper/fig/dataset/sample_annotated_frames.png · relation: conceptually_related_to
- `Object Scale Distribution — Small-Object Dominance` → `Motivation for Multi-Scale Anchors / Detector Input Resolution`  [AMBIGUOUS]
  paper/fig/dataset/bbox_width_height_scatter.png · relation: rationale_for
- `No-Class Region (Empty Set, 118 Images / 9.9%)` → `Seasonal Class-Combination Imbalance (Sampling Bias)`  [AMBIGUOUS]
  paper/fig/dataset/class_season_venn.png · relation: conceptually_related_to
- `Table: Bounding-box geometry by class` → `Table: Baseline detector comparison`  [AMBIGUOUS]
  paper/fig/results/table_baseline_results.png · relation: shares_data_with
- `Resize to 940x640 preserving 3:2 aspect ratio` → `Stage 4: Training & Evaluation`  [AMBIGUOUS]
  paper/fig/overview.jpg · relation: conceptually_related_to
- `Class: roundabout` → `Dataset Statistics: 969 images (62 background), 1,355 instances (43.2% / 56.8%)`  [AMBIGUOUS]
  paper/fig/overview.jpg · relation: conceptually_related_to
- `Extreme Object Scale Variation Across Annotated Junctions` → `Intersection Is the Harder Class (lower AP, background confusion)`  [AMBIGUOUS]
  paper/RoadSight_ACM_2026/figures/annotation_preview.jpg · relation: conceptually_related_to

## Knowledge Gaps
- **64 isolated node(s):** `delete`, `delete`, `GPU Memory Management Between Runs`, `W&B Project Naming Scheme`, `wandb>=0.28.1 dependency` (+59 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `W&B Sweep Hyperparameter Tuning` and `tune.yaml — YOLO26 Tuning Configuration`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `ROADSIGHT Project Page` and `sample.pdf — Template Placeholder File`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `Small Sparsely-Annotated Dataset Regime` and `UAV Data Collection Protocol`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `Train/Valid/Test Split Provenance` and `Qualitative Dataset Diversity Evidence`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `Object Scale Distribution — Small-Object Dominance` and `Motivation for Multi-Scale Anchors / Detector Input Resolution`?**
  _Edge tagged AMBIGUOUS (relation: rationale_for) - confidence is low._
- **What is the exact relationship between `No-Class Region (Empty Set, 118 Images / 9.9%)` and `Seasonal Class-Combination Imbalance (Sampling Bias)`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `Table: Bounding-box geometry by class` and `Table: Baseline detector comparison`?**
  _Edge tagged AMBIGUOUS (relation: shares_data_with) - confidence is low._