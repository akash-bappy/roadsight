# Graph Report - roadsight  (2026-09-09)

## Corpus Check
- Large corpus: 572 files · ~475,144 words. Semantic extraction will be expensive (many Claude tokens). Consider running on a subfolder.

## Summary
- 1177 nodes · 2203 edges · 72 communities (58 shown, 13 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 159 edges (avg confidence: 0.85)
- Token cost: 0 input · 622,652 output

## Community Hubs (Navigation)
- lr0 Sweep Fold Configs
- K-Fold Split Builder
- Edge Benchmark Suite
- DSD Screening Pipeline
- PB Design Tests & Fixes
- Optuna Tuning Driver
- Edge Device Benchmark Reports
- Ray Tune Trials (Set A)
- Ray Tune Trials (Set B)
- Project Page & Model Zoo
- Training Script Internals
- Roboflow Dataset Prep
- LOSO Cross-Validation Trainer
- Dataset Analysis Report
- Image Metadata & Geo
- Dataset Figure Generation
- K-Fold Trainer & Config Guard
- Image Property Analysis
- PB Screen Execution
- Arm Evaluation (Paired Test)
- lr0-Upper Sweep Runs
- Frontier Model Decision Record
- Sample Montage Figures
- Roboflow Version Management
- Fold Evaluation & Provenance
- Hadamard/Paley Matrix Construction
- Trainer Callback Purging
- Tuning Objective & Budget Rationale
- Baseline Model Zoo Report
- Tuning Config Decisions
- Stage 3 Control Arm
- PB Design Space Builder
- Markdown Table Rendering
- Stage 3 Scripts Overview
- Roihu Cluster Throughput Tuning
- Ultralytics GA/Ray Tuner Driver
- Class Co-occurrence Figures
- Roboflow Tag Provenance
- Label Validation Issues
- Season-Stratified Split
- Batch Throughput Benchmark
- Roboflow Image Backfill
- Paired K-Fold Analysis
- LOSO Season Figures
- PB Half-Normal Plot
- Lenth's PSE Implementation
- YOLO Label Parsing
- Roihu Cluster Access & GA Tuner
- lr0 Sweep Fold 2 Configs
- RoadSight Project Concepts
- Roboflow Tag-Based Season Map
- YOLO26n One2One Head Rationale
- MuSGD Optimizer Selection
- lr0 Sweep Fold 1 Configs
- lr0 Sweep Fold 3 Configs
- lr0 Sweep Fold 4 Configs
- lr0 Sweep Fold 0 Configs
- Morris Elementary Effects Method
- W&B Sync Script
- PB Half-Normal Effects Images
- GA Fitness Progress Chart
- GA Scatter-Plot Matrix
- Local Search Launch Script
- Optuna Trial Suggestion
- HPO Backend Dependencies
- Roboflow Dependency
- Ultralytics Dependency
- W&B Dependency
- lr0-Cliff Fold 1 Outlier Config
- GA Multitrain-8 Run Config
- Ray Tune lr0xMomentum Sweep

## God Nodes (most connected - your core abstractions)
1. `MuSGD Optimizer` - 100 edges
2. `YOLO26n Pretrained Checkpoint` - 42 edges
3. `RoadSight detection dataset config (data.yaml)` - 39 edges
4. `Run 3 -- Ultralytics Ray Tune (ASHA + Optuna), 100 iterations, 2 GPUs (COMPLETE): best mAP50-95=0.39802 at iteration 100, trial 517f2d12, 1h19m48s wall` - 27 edges
5. `main()` - 26 edges
6. `main()` - 23 edges
7. `tune-ray-screened Ray Tune hyperparameter screening experiment` - 22 edges
8. `generate_figures()` - 20 edges
9. `Tuning Configuration (tune.yaml)` - 20 edges
10. `Roadsight Detect Dataset (data.yaml)` - 20 edges

## Surprising Connections (you probably didn't know these)
- `Primary Annotation in CVAT` --semantically_similar_to--> `Roboflow Annotation Policy and Re-Triage`  [INFERRED] [semantically similar]
  static/pdfs/appendix.pdf → todo.md
- `Secondary Review and Consensus Quality Assurance` --semantically_similar_to--> `Label Validator (integer class ids, label presence)`  [INFERRED] [semantically similar]
  static/pdfs/appendix.pdf → todo.md
- `K-Fold Cross-Validation` --semantically_similar_to--> `Stratified + Grouped Split (StratifiedGroupKFold)`  [INFERRED] [semantically similar]
  README.md → todo.md
- `ROADSIGHT Dataset` --semantically_similar_to--> `Cross-Board Comparison (Pi 5 vs Orin Nano vs Orin NX)`  [INFERRED] [semantically similar]
  index.html → codebase/bench/result/result.md
- `Appendix F: Data Folder Schema (train/val/test images and labels)` --shares_data_with--> `ROADSIGHT Dataset`  [INFERRED]
  static/pdfs/appendix.pdf → index.html

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Board-Specific Test-Split Data Configs** — codebase_bench_result_orin_nano_data_test_config, codebase_bench_result_orin_nx_data_test_config, codebase_bench_result_raspberry_pi_5_data_test_config, codebase_bench_bench_protocol [INFERRED 0.85]
- **Cross-Board Benchmark Synthesis** — codebase_bench_result_orin_nano_benchmark, codebase_bench_result_orin_nx_benchmark, codebase_bench_result_raspberry_pi_5_benchmark, codebase_bench_result_result_comparison [EXTRACTED 1.00]
- **Baseline-to-Fine-Tuning Model Selection Pipeline** — codebase_result_baseline_baseline_report_table, codebase_result_model_selection_decision, codebase_result_baseline_frontier_model_finetuning_report_decision [EXTRACTED 1.00]
- **MuSGD Optimizer Correction Rationale Carried From Diagnosis Into Config** — codebase_train_train_baseline_one2one_undersupervised, codebase_train_train_baseline_optimizer_auto_musgd, codebase_tune_tune_musgd_optimizer [INFERRED 0.85]
- **delta_recipe / delta_search Control-Arm Decomposition Method** — codebase_tune_control, codebase_tune_local_handoff_control_decomposition [EXTRACTED 1.00]
- **vendor-default arm 5-fold cross-validation group** — codebase_tune_result_arms_vendor_default_fold_0_args_config, codebase_tune_result_arms_vendor_default_fold_1_args_config, codebase_tune_result_arms_vendor_default_fold_2_args_config, codebase_tune_result_arms_vendor_default_fold_3_args_config, codebase_tune_result_arms_vendor_default_fold_4_args_config [INFERRED 0.85]
- **lr0-cliff sweep point lr0=1.00e-02 5-fold cross-validation group** — codebase_tune_result_lr0_cliff_lr0_1_00e_02_fold_0_args_config, codebase_tune_result_lr0_cliff_lr0_1_00e_02_fold_1_args_config, codebase_tune_result_lr0_cliff_lr0_1_00e_02_fold_2_args_config, codebase_tune_result_lr0_cliff_lr0_1_00e_02_fold_3_args_config, codebase_tune_result_lr0_cliff_lr0_1_00e_02_fold_4_args_config [INFERRED 0.85]
- **lr0-cliff sweep point lr0=1.00e-04 5-fold cross-validation group** — codebase_tune_result_lr0_cliff_lr0_1_00e_04_fold_0_args_config, codebase_tune_result_lr0_cliff_lr0_1_00e_04_fold_1_args_config, codebase_tune_result_lr0_cliff_lr0_1_00e_04_fold_2_args_config, codebase_tune_result_lr0_cliff_lr0_1_00e_04_fold_3_args_config, codebase_tune_result_lr0_cliff_lr0_1_00e_04_fold_4_args_config [INFERRED 0.85]
- **lr0-cliff lr0=3.16e-03 5-fold cross-validation group** — codebase_tune_result_lr0_cliff_lr0_3_16e_03_fold_0_args_config, codebase_tune_result_lr0_cliff_lr0_3_16e_03_fold_1_args_config, codebase_tune_result_lr0_cliff_lr0_3_16e_03_fold_2_args_config, codebase_tune_result_lr0_cliff_lr0_3_16e_03_fold_3_args_config, codebase_tune_result_lr0_cliff_lr0_3_16e_03_fold_4_args_config [EXTRACTED 1.00]
- **lr0-cliff lr0=3.16e-05 5-fold cross-validation group** — codebase_tune_result_lr0_cliff_lr0_3_16e_05_fold_0_args_config, codebase_tune_result_lr0_cliff_lr0_3_16e_05_fold_1_args_config, codebase_tune_result_lr0_cliff_lr0_3_16e_05_fold_2_args_config, codebase_tune_result_lr0_cliff_lr0_3_16e_05_fold_3_args_config, codebase_tune_result_lr0_cliff_lr0_3_16e_05_fold_4_args_config [EXTRACTED 1.00]
- **lr0-upper lr0=1e-01 5-fold cross-validation group** — codebase_tune_result_lr0_upper_lr0_1_00e_01_fold_0_args_config, codebase_tune_result_lr0_upper_lr0_1_00e_01_fold_1_args_config, codebase_tune_result_lr0_upper_lr0_1_00e_01_fold_2_args_config, codebase_tune_result_lr0_upper_lr0_1_00e_01_fold_3_args_config, codebase_tune_result_lr0_upper_lr0_1_00e_01_fold_4_args_config [EXTRACTED 1.00]
- **lr0-upper sweep runs sharing fold_0 data split** — codebase_tune_result_lr0_upper_lr0_1_78e_02_fold_0_args_run_config, codebase_tune_result_lr0_upper_lr0_3_16e_02_fold_0_args_run_config, codebase_tune_result_lr0_upper_lr0_5_62e_02_fold_0_args_run_config [EXTRACTED 1.00]
- **lr0-upper sweep runs sharing fold_1 data split** — codebase_tune_result_lr0_upper_lr0_1_78e_02_fold_1_args_run_config, codebase_tune_result_lr0_upper_lr0_3_16e_02_fold_1_args_run_config, codebase_tune_result_lr0_upper_lr0_5_62e_02_fold_1_args_run_config [EXTRACTED 1.00]
- **lr0-upper sweep runs sharing fold_2 data split** — codebase_tune_result_lr0_upper_lr0_1_78e_02_fold_2_args_run_config, codebase_tune_result_lr0_upper_lr0_3_16e_02_fold_2_args_run_config, codebase_tune_result_lr0_upper_lr0_5_62e_02_fold_2_args_run_config [EXTRACTED 1.00]
- **Annotation Design Decision Set (boundaries, taxonomy, season, crossings)** — static_pdfs_appendix_unified_boundary_definitions, static_pdfs_appendix_annotation_process, todo_three_class_taxonomy, todo_no_pedestrian_crossing_class, todo_season_as_image_attribute [INFERRED 0.85]
- **PB screen dispatch-order defect, its Hadamard cause, and its two-part fix** — codebase_tune_pb_screening_dispatch_order_defect, codebase_tune_pb_screening_hadamard_kronecker_construction, codebase_tune_pb_screening_run_order_fix, codebase_tune_pb_screening_alias_groups_reporting_fix [EXTRACTED 1.00]
- **Two independent screening designs (PB re-screen and DSD) agree the response surface is non-linear and bgr is the strongest factor** — codebase_tune_pb_screening_pb_screening_yolo26n_musgd_lr0fix, codebase_tune_pb_screening_dsd_screening_yolo26n_musgd, codebase_tune_pb_screening_curvature_lack_of_fit_finding [EXTRACTED 1.00]
- **Ray Tune stage-2b screened hyperparameter search trials (tune-ray-screened)** — codebase_tune_result_tune_ray_screened_ray_002b069b_args, codebase_tune_result_tune_ray_screened_ray_0201c1f9_args, codebase_tune_result_tune_ray_screened_ray_022fb3fb_args, codebase_tune_result_tune_ray_screened_ray_0307c173_args, codebase_tune_result_tune_ray_screened_ray_042b27da_args, codebase_tune_result_tune_ray_screened_ray_0513558b_args, codebase_tune_result_tune_ray_screened_ray_0854a580_args [INFERRED 0.85]
- **19 Ray Tune screened trials jointly exploring the YOLO26n MuSGD/augmentation hyperparameter space against the shared RoadSight dataset** — codebase_tune_result_tune_ray_screened_ray_0b47fb08_args, codebase_tune_result_tune_ray_screened_ray_0d42dbad_args, codebase_tune_result_tune_ray_screened_ray_0efa15d1_args, codebase_tune_result_tune_ray_screened_ray_12bc5494_args, codebase_tune_result_tune_ray_screened_ray_17f946b3_args, codebase_tune_result_tune_ray_screened_ray_181bced3_args, codebase_tune_result_tune_ray_screened_ray_1aa47dff_args, codebase_tune_result_tune_ray_screened_ray_1c265ed8_args, codebase_tune_result_tune_ray_screened_ray_1c59f4f9_args, codebase_tune_result_tune_ray_screened_ray_1ce9ef4f_args, codebase_tune_result_tune_ray_screened_ray_24d4de1a_args, codebase_tune_result_tune_ray_screened_ray_262a617c_args, codebase_tune_result_tune_ray_screened_ray_265a1939_args, codebase_tune_result_tune_ray_screened_ray_26b907ba_args, codebase_tune_result_tune_ray_screened_ray_2791699b_args, codebase_tune_result_tune_ray_screened_ray_298227a6_args, codebase_tune_result_tune_ray_screened_ray_2a55268a_args, codebase_tune_result_tune_ray_screened_ray_2cae5261_args, codebase_tune_result_tune_ray_screened_ray_343d6c3a_args, tune_ray_screened_hpo_campaign, codebase_data_data [INFERRED 0.80]
- **Ray Tune screened trial family (chunk 3 batch)** — codebase_tune_result_tune_ray_screened_ray_36f101a6_args, codebase_tune_result_tune_ray_screened_ray_37d90c09_args, codebase_tune_result_tune_ray_screened_ray_37e9299a_args, codebase_tune_result_tune_ray_screened_ray_3cd28ab8_args, codebase_tune_result_tune_ray_screened_ray_3e6e8bad_args, codebase_tune_result_tune_ray_screened_ray_47365216_args, codebase_tune_result_tune_ray_screened_ray_5141aab4_args, codebase_tune_result_tune_ray_screened_ray_517f2d12_args, codebase_tune_result_tune_ray_screened_ray_52dbf2b1_args, codebase_tune_result_tune_ray_screened_ray_543ed569_args, codebase_tune_result_tune_ray_screened_ray_5465cdda_args, codebase_tune_result_tune_ray_screened_ray_56fb8f3e_args, codebase_tune_result_tune_ray_screened_ray_5fe12267_args, codebase_tune_result_tune_ray_screened_ray_640c3182_args, codebase_tune_result_tune_ray_screened_ray_6907a746_args, codebase_tune_result_tune_ray_screened_ray_6b8eddf1_args, codebase_tune_result_tune_ray_screened_ray_6c3a843a_args, codebase_tune_result_tune_ray_screened_ray_71be334a_args, codebase_tune_result_tune_ray_screened_ray_722d10da_args, codebase_tune_result_tune_ray_screened_ray_76bb1ec9_args [INFERRED 0.85]
- **Shared training pipeline components (model, dataset, optimizer)** — yolo26n_pretrained_model, roadsight_detect_dataset, musgd_optimizer [INFERRED 0.80]
- **Chunk-4 Ray Tune trials jointly screening lr0 and momentum for MuSGD on YOLO26n** — codebase_tune_result_tune_ray_screened_ray_76e138d1_args, codebase_tune_result_tune_ray_screened_ray_778f84c9_args, codebase_tune_result_tune_ray_screened_ray_790cf1ce_args, codebase_tune_result_tune_ray_screened_ray_7bec0cd2_args, codebase_tune_result_tune_ray_screened_ray_7f9e380a_args, codebase_tune_result_tune_ray_screened_ray_811c57c2_args, codebase_tune_result_tune_ray_screened_ray_81ac33b0_args, codebase_tune_result_tune_ray_screened_ray_81efff51_args, codebase_tune_result_tune_ray_screened_ray_8361ca29_args, codebase_tune_result_tune_ray_screened_ray_838f9c11_args, codebase_tune_result_tune_ray_screened_ray_8c488b90_args, codebase_tune_result_tune_ray_screened_ray_8f077802_args, codebase_tune_result_tune_ray_screened_ray_8f7e4800_args, codebase_tune_result_tune_ray_screened_ray_917bfd35_args, codebase_tune_result_tune_ray_screened_ray_918e3906_args, codebase_tune_result_tune_ray_screened_ray_9a8e562e_args, codebase_tune_result_tune_ray_screened_ray_9dc2ba80_args, codebase_tune_result_tune_ray_screened_ray_9ff90a22_args, codebase_tune_result_tune_ray_screened_ray_a1239558_args, musgd_optimizer, codebase_data_data_dataset, yolo26n_pt_model, tune_ray_screened_experiment [INFERRED 0.85]
- **Ray Tune trials exploring the low-mosaic-augmentation region of the search space (mosaic < 0.4)** — codebase_tune_result_tune_ray_screened_ray_dcd0a884_args, codebase_tune_result_tune_ray_screened_ray_dd66b764_args, codebase_tune_result_tune_ray_screened_ray_df0b46cb_args, codebase_tune_result_tune_ray_screened_ray_e4d83d4a_args [INFERRED 0.70]
- **Ray Tune trials exploring high SGD momentum values (momentum > 0.91)** — codebase_tune_result_tune_ray_screened_ray_a620b331_args, codebase_tune_result_tune_ray_screened_ray_aa5c2206_args, codebase_tune_result_tune_ray_screened_ray_c43cf6ad_args [INFERRED 0.65]
- **Three independent stage-2b search methods (TPE, GA, Ray+ASHA) run on the same screened 7-factor space, each landing on a different 'optimal' configuration** — codebase_tune_stage2b_run1_tpe, codebase_tune_stage2b_run2_ga, codebase_tune_stage2b_run3_ray [EXTRACTED 1.00]
- **PB screen -> post-mortem analysis -> DSD re-screen: the pipeline that re-examined and confirmed the screened active-factor set** — codebase_tune_todo_pb_screening_stage2a, codebase_tune_todo_2a_post_postmortem, codebase_tune_todo_dsd_rescreen [EXTRACTED 1.00]
- **Winner's-curse control chain: TPE trial-89 selection -> independent-seed replication+test verify -> paired k-fold confirmation, progressively de-biasing the tuning gain estimate** — codebase_tune_stage2b_run1_tpe, codebase_tune_stage2b_stage3_replication_verify, codebase_tune_stage2b_stage3b_paired_kfold [EXTRACTED 1.00]

## Communities (72 total, 13 thin omitted)

### Community 0 - "lr0 Sweep Fold Configs"
Cohesion: 0.10
Nodes (69): RoadSight detection dataset (data/data.yaml), recipe-default fold_4 config (lr0=0.01), vendor-default fold_0 config (lr0=0.01), vendor-default fold_1 config (lr0=0.01), vendor-default fold_2 config (lr0=0.01), vendor-default fold_3 config (lr0=0.01), vendor-default fold_4 config (lr0=0.01), lr0-cliff sweep lr0=1.00e-02 fold_0 config (+61 more)

### Community 1 - "K-Fold Split Builder"
Cohesion: 0.06
Nodes (63): _deviation_delta(), Rise in sum((placed - wanted)^2 / wanted) from adding `profile` to a split.…, class_counts(), Counter, {class_id: n_boxes} for a YOLO label file. The per-class counterpart to…, assign_folds(), build_composition(), build_groups() (+55 more)

### Community 2 - "Edge Benchmark Suite"
Cohesion: 0.05
Nodes (61): aggregate(), _archive(), artifact_path(), backend_device(), board_slug(), _cpu_state(), data_for_split(), detect_board() (+53 more)

### Community 3 - "DSD Screening Pipeline"
Cohesion: 0.05
Nodes (56): build_design(), _build_dsd_matrix(), design_path(), dsd_analyse(), dsd_dir(), dsd_screen(), load_design(), main() (+48 more)

### Community 4 - "PB Design Tests & Fixes"
Cohesion: 0.07
Nodes (41): alias_groups reporting fix (estimable/attributable, PROVISIONAL stamp), Daniel (1959), Use of Half-Normal Plots in Interpreting Factorial Two-Level Experiments, Dispatch-order defect: index-ordered rows saturate at 31/63 contrasts, run_order dispatch fix (deterministic shuffle search, centre interleaving), build_matrix(), fake_design(), n_constant_columns(), n_distinct_directions() (+33 more)

### Community 5 - "Optuna Tuning Driver"
Cohesion: 0.08
Nodes (50): build_pruner(), build_sampler(), cleanup_weights(), describe(), design_path(), discover_folds(), export_trials(), fail_stale_running() (+42 more)

### Community 6 - "Edge Device Benchmark Reports"
Cohesion: 0.06
Nodes (49): Orin NX GPU Clock Defect Hypothesis, require-power-mode Control, Precision-Effective Filter Control, Edge Benchmark Protocol (bench.py), Per-Pair Subprocess Isolation, Ultralytics Benchmark Mode Docs, 2026-08-24 Sweep Withdrawal, Orin Nano Benchmark Report (+41 more)

### Community 7 - "Ray Tune Trials (Set A)"
Cohesion: 0.07
Nodes (48): Ray Tune trial ray_e51062f2 args (lr0=0.00892, momentum=0.9376, degrees=20.67, mosaic=0.368), Ray Tune trial ray_e551e853 args (lr0=0.00255, momentum=0.9443, degrees=4.98, mosaic=0.522), Ray Tune trial ray_e725e27c args (lr0=0.00171, momentum=0.9574, degrees=15.27, mosaic=0.963), Ray Tune trial ray_e8c491f1 args (lr0=0.00295, momentum=0.9171, degrees=44.61, mosaic=0.597), Ray Tune trial ray_ea79db0d args (lr0=0.00336, momentum=0.9457, degrees=3.26, mosaic=0.916), Ray Tune trial ray_f16625c6 args (lr0=0.00222, momentum=0.8577, degrees=9.97, mosaic=0.761), Ray Tune trial ray_f2d2930a args (lr0=0.00320, momentum=0.9130, degrees=1.45, mosaic=0.962), Ray Tune trial ray_f389af44 args (lr0=0.00990, momentum=0.7603, degrees=19.12, mosaic=0.125) (+40 more)

### Community 8 - "Ray Tune Trials (Set B)"
Cohesion: 0.16
Nodes (45): RoadSight detection dataset config (data.yaml), tune-ray-screened Ray Tune hyperparameter screening experiment, Ray Tune trial ray_0b47fb08 args (YOLO26n detect, optimizer=MuSGD, lr0=0.00159349, momentum=0.880071, degrees=4.699, translate=0.4897, flipud=0.3426, bgr=0.329, mosaic=0.8846), Ray Tune trial ray_0d42dbad args (YOLO26n detect, optimizer=MuSGD, lr0=0.00380036, momentum=0.890986, degrees=5.376, translate=0.006323, flipud=0.1801, bgr=0.4821, mosaic=0.9912), Ray Tune trial ray_0efa15d1 args (YOLO26n detect, optimizer=MuSGD, lr0=0.00453258, momentum=0.827309, degrees=3.025, translate=0.4139, flipud=0.09518, bgr=0.544, mosaic=0.9993), Ray Tune trial ray_12bc5494 args (YOLO26n detect, optimizer=MuSGD, lr0=0.00332326, momentum=0.895761, degrees=1.316, translate=0.2492, flipud=0.03384, bgr=0.4659, mosaic=0.8465), Ray Tune trial ray_17f946b3 args (YOLO26n detect, optimizer=MuSGD, lr0=0.00273368, momentum=0.810072, degrees=4.116, translate=0.4697, flipud=0.2369, bgr=0.3116, mosaic=0.8021), Ray Tune trial ray_181bced3 args (YOLO26n detect, optimizer=MuSGD, lr0=0.00108631, momentum=0.839746, degrees=13.19, translate=0.09227, flipud=0.2134, bgr=0.8011, mosaic=0.8689) (+37 more)

### Community 9 - "Project Page & Model Zoo"
Cohesion: 0.05
Nodes (41): scikit-learn dependency, Deploy GitHub Pages Workflow, Academic Project Page Template, Jetson Orin Nano (Deployment Target), Nerfies Project Page, ROADSIGHT Dataset, ROADSIGHT Paper (ACM MM 2026 Submission), RT-DETR-l Model (+33 more)

### Community 10 - "Training Script Internals"
Cohesion: 0.09
Nodes (33): close_mosaic=0 Finding for Small Dataset, _eval_checkpoint(), eval_existing(), _find_checkpoint(), _is_oom(), load_config(), _metrics(), Reduced Mosaic Strength for Small Dataset (+25 more)

### Community 11 - "Roboflow Dataset Prep"
Cohesion: 0.12
Nodes (30): build_image_index(), build_label_index(), build_roboflow_label_index(), copy_sample(), load_class_names(), load_env(), load_seasons(), load_tags() (+22 more)

### Community 12 - "LOSO Cross-Validation Trainer"
Cohesion: 0.09
Nodes (31): aggregate(), discover_folds(), _domain_confounds(), eval_fold(), fold_facts(), load_config(), _load_reports(), _log_row() (+23 more)

### Community 13 - "Dataset Analysis Report"
Cohesion: 0.09
Nodes (29): _clear_legend(), _clipped_edge_count(), _clustered_median_interval(), _ecdf(), _esc(), _exemplar_score(), generate_html_report(), generate_markdown_report() (+21 more)

### Community 14 - "Image Metadata & Geo"
Cohesion: 0.12
Nodes (29): alt_band(), _attr(), _cached_telemetry(), _captured_at(), cluster_locations(), haversine_m(), image_records(), image_telemetry() (+21 more)

### Community 15 - "Dataset Figure Generation"
Cohesion: 0.12
Nodes (28): add_altitude_scale(), add_center_prior_by_class(), add_instances_per_frame(), add_scale_by_class_season(), add_scale_ecdf(), _apply_style(), build_geography_stats(), class_color() (+20 more)

### Community 16 - "K-Fold Trainer & Config Guard"
Cohesion: 0.12
Nodes (24): aggregate(), _batch_actual(), check_provenance(), discover_folds(), load_config(), _load_reports(), log_aggregate_to_wandb(), main() (+16 more)

### Community 17 - "Image Property Analysis"
Cohesion: 0.12
Nodes (23): analyze_image_properties(), _aspect_label(), _band_share(), build_report(), build_tag_stats(), calc_stats(), _labelled_frames(), list_images() (+15 more)

### Community 18 - "PB Screen Execution"
Cohesion: 0.11
Nodes (23): array_size(), calibration_report(), hyp_from_row(), load_design(), pb_analyse(), pb_dir(), pb_run_one(), pb_run_path() (+15 more)

### Community 19 - "Arm Evaluation (Paired Test)"
Cohesion: 0.13
Nodes (19): baseline_common(), build_hyp(), main(), Score one named configuration on the SAME 5-fold J the TPE search used.…, train/train.yaml's `common` block -- the recipe the baseline was trained with., The searched-factor values for this arm. Everything else comes from train_cfg., kfold/kfold.yaml (previous round's tuned winner), lr0 lower-bound evidence table (vendor defaults, recipe, prior tuning) (+11 more)

### Community 20 - "lr0-Upper Sweep Runs"
Cohesion: 0.12
Nodes (19): lr0-upper sweep run: lr0=1.00e-02, fold_3, lr0-upper sweep run: lr0=1.00e-02, fold_4, lr0-upper sweep run: lr0=1.78e-02, fold_0, lr0-upper sweep run: lr0=1.78e-02, fold_1, lr0-upper sweep run: lr0=1.78e-02, fold_2, lr0-upper sweep run: lr0=1.78e-02, fold_3, lr0-upper sweep run: lr0=1.78e-02, fold_4, lr0-upper sweep run: lr0=3.16e-02, fold_0 (+11 more)

### Community 21 - "Frontier Model Decision Record"
Cohesion: 0.12
Nodes (18): Frontier Model Fine-Tuning Decision Source Record, Evidence Gaps and Required Follow-up, YOLO26n NMS Selection Rationale, Baseline Training Protocol and YOLO11 vs YOLO26 Diagnosis, Capacity Does Not Help Either Family, NMS-Free one2one Head Under-Supervised on Small Dataset, Two-Layer CUDA OOM Failsafe, Per-Class Structure: Junction Classes Underperform (+10 more)

### Community 22 - "Sample Montage Figures"
Cohesion: 0.14
Nodes (16): add_sample_montage(), _load_display(), _normalise_overrides(), Load an image as a 0-1 float array for display, preserving colour. RGB is kept…, Where season/tag information came from, for report provenance., stem -> season, from the data/metadata.json manifest. Preferred over the raw…, stem -> capture season, from the ingest_log.csv sidecars under images/., MONTAGE_FRAMES in either shape -> [((row, col), frame_ref), ...]. Accepts the… (+8 more)

### Community 23 - "Roboflow Version Management"
Cohesion: 0.14
Nodes (16): download_from_roboflow(), download_roboflow_export(), find_version_info(), generate_raw_version(), open_project(), Return the Roboflow project handle described by cfg., Rewrite (or append) KEY=value in the .env file, leaving the rest alone., Return the raw version dict for version_number, or None if absent. (+8 more)

### Community 24 - "Fold Evaluation & Provenance"
Cohesion: 0.16
Nodes (14): eval_fold(), Score one fold's best.pt on each configured split, through every head it…, One W&B run: train one fold at one seed, then score the checkpoint., _run(), One W&B run: train one LOSO fold at one seed, then score the checkpoint., Train one fold, halving the batch and retrying on CUDA OOM. Same two-layer…, _run(), train_fold() (+6 more)

### Community 25 - "Hadamard/Paley Matrix Construction"
Cohesion: 0.15
Nodes (14): Hadamard/Kronecker construction (Sylvester x Paley I), Hedayat & Wallis (1978), Hadamard Matrices and Their Applications, Paley (1933), On Orthogonal Matrices, Sylvester (1867), Thoughts on inverse orthogonal matrices, _gf_tables(), _hadamard(), _irreducible(), _poly_rem() (+6 more)

### Community 26 - "Trainer Callback Purging"
Cohesion: 0.15
Nodes (14): _epoch_recorder(), _is_oom(), _purge(), _purge_trainer(), _quiet_integrations(), Drop every tracker callback from a model or trainer's callback dict., on_pretrain_routine_start hook -- the SECOND, load-bearing purge. Stripping the…, Strip Ultralytics' own tracker callbacks from THIS model instance. Not… (+6 more)

### Community 27 - "Tuning Objective & Budget Rationale"
Cohesion: 0.15
Nodes (13): Hyperparameter Optimization: Foundations, Algorithms, Best Practices (Bischl et al. 2023), Accounting for Variance in Machine Learning Benchmarks (Bouthillier et al. 2021), On Over-fitting in Model Selection and Subsequent Selection Bias (Cawley & Talbot 2010), GPU Billing Units Request Email, GPU Budget Request Justification, Cross-Validated Objective Resolves Single-Split Noise, optuna.objective mode=folds, mean_last_n Reduction, Hyperparameter Search and Why It Is Not Beating Random Sampling (+5 more)

### Community 28 - "Baseline Model Zoo Report"
Cohesion: 0.27
Nodes (12): _batch_actual(), caveats(), _fmt3(), load(), load_yolo26_heads(), main(), models(), Baseline model-zoo comparison table, generated from run/recipe/*/eval.json.… (+4 more)

### Community 29 - "Tuning Config Decisions"
Cohesion: 0.18
Nodes (12): Control Arm Configuration (control.yaml), Control Arm lr0 Seed Value Note, recipe-default fold_1 args.yaml, recipe-default fold_2 args.yaml, recipe-default fold_3 args.yaml, Tuning Configuration (tune.yaml), optuna.include Decision (ME vs SME, lr0 Kept, bgr Searched), space.lr0 Range Decision [1e-3,1e-2] (+4 more)

### Community 30 - "Stage 3 Control Arm"
Cohesion: 0.24
Nodes (11): _baseline(), decompose(), main(), model_stem(), prepare(), Stage 3 control arm: run it, then decompose the tuning result. Written to run…, baseline -> control -> tuned, and the two deltas that separate them., The model --verify will train, so the baseline row matches the arm. (+3 more)

### Community 31 - "PB Design Space Builder"
Cohesion: 0.17
Nodes (12): build_design(), build_space(), factor_levels(), load_config(), pb_matrix(), {name: (low, high, kind)} over the factors the screen varies. `optuna.include`…, {name: (low, centre, high)} -- the three points a design row can sit at.…, (X, n_runs) -- the coded +-1 factorial block for k factors. X is (N, N-1): one… (+4 more)

### Community 32 - "Markdown Table Rendering"
Cohesion: 0.20
Nodes (10): add_table_figures(), _markdown_table(), _md_escape(), _md_escape_plain(), Escape a cell value for Markdown, and map the unicode we actually emit. A cell…, Neutralise the two characters that would break a pipe table., Write a pipe table beside the PNG/JSON, for the paper to be authored from. Only…, Render a table as PNG + companion JSON + a Markdown pipe table. Three… (+2 more)

### Community 33 - "Stage 3 Scripts Overview"
Cohesion: 0.22
Nodes (9): kfold_split.py (5-fold site-grouped split builder), kfold_train.py (per-fold trainer with provenance check), kfold_tuning_paired.py (paired k-fold analysis script), control_run.py (control-arm decomposition script), Finishing Stage 3 on a Local Workstation (superseded), Control-Arm Decomposition (delta_recipe / delta_search), Paired K-Fold Plan for yolo11s (not implemented), baseline-recipe fold_0 args.yaml (+1 more)

### Community 34 - "Roihu Cluster Throughput Tuning"
Cohesion: 0.25
Nodes (9): Distributed Optuna Search on Roihu, Feed the GPU Before Optimising / Batch 32 Throughput, Calibration Methodology (marginal s/epoch), Prune at Fold Granularity (MedianPruner), roihu/pb_screen.sbatch (Slurm array launcher for PB screen), roihu/tune_optuna.sbatch (Slurm array launcher for Optuna search), bench_throughput.py (batch-size throughput benchmark), train.batch=32 Fixed, Throughput-Driven (+1 more)

### Community 35 - "Ultralytics GA/Ray Tuner Driver"
Cohesion: 0.31
Nodes (8): build_ray_space(), load_space(), main(), Stage 2b via Ultralytics' own tuners, over the SCREENED factors only.…, Ray distributions. Log-scale anything tune.yaml marks as log. lr0 spans a full…, Fixed train args shared by both backends, from tune.yaml's `train` block. `val`…, (space, train_cfg, log_keys, int_keys) straight out of tune.yaml.…, train_args()

### Community 36 - "Class Co-occurrence Figures"
Cohesion: 0.29
Nodes (8): add_class_cooccurrence_by_season(), class_abbrev_legend(), class_abbrev_map(), Every number the three retired combination figures carried, unplotted. The Venn…, Plot exact frame-level class sets overall and within each season. Rows retain…, Short axis/table labels: roundabout -> R, t_intersection -> T. Class names are…, `R = roundabout, T = t_intersection, X = x_intersection`., _venn_statistics()

### Community 37 - "Roboflow Tag Provenance"
Cohesion: 0.25
Nodes (8): project_tags_by_stem(), Format a Roboflow epoch timestamp for log messages., Say why this version cannot be used as-is, or None if it is current., {stem: sorted tags} for every image in the project. Stems whose duplicate…, Write data/tags.json: the project's per-image tags, keyed by stem. This is the…, _stamp(), version_staleness(), write_tags_json()

### Community 38 - "Label Validation Issues"
Cohesion: 0.29
Nodes (4): Image filename for a label stem, so issues can be traced back to Roboflow., Full issue list, grouped by issue type then file/line for fixing., source_image_name(), Validation

### Community 39 - "Season-Stratified Split"
Cohesion: 0.33
Nodes (7): Counter, The stem's capture season, or "untagged" when no source gives exactly one. Two…, Print where each stem's season came from, and warn when any has none. Worth its…, Split on (season x foreground/background) images AND per-class instance counts,…, report_season_provenance(), stem_season(), stratified_split()

### Community 40 - "Batch Throughput Benchmark"
Cohesion: 0.38
Nodes (6): main(), marginal(), _purge(), Marginal s/epoch across batch size and determinism. Costs ~50 BU, may save…, Drop tracker callbacks from a model or trainer. Rebinds rather than mutates:…, s/epoch from gaps BETWEEN epoch-end stamps, so startup is excluded.

### Community 41 - "Roboflow Image Backfill"
Cohesion: 0.33
Nodes (6): backfill_images(), fetch_project_images(), project_image_ids(), Every image in the project, deduplicated by id. Repeats search_all() passes…, Map stem -> (image id, filename) for every image in the project., Fetch originals for stems missing from images/, return {stem: new path}. New…

### Community 42 - "Paired K-Fold Analysis"
Cohesion: 0.47
Nodes (5): main(), _metric(), Path, Paired k-fold comparison: tuned vs untuned hyperparameters on identical folds.…, render_md()

### Community 43 - "LOSO Season Figures"
Cohesion: 0.33
Nodes (6): figure_paired(), figure_variants(), Two figures: LOSO vs pooled per season, and plain vs strict vs val per season., The headline: seen-season versus unseen-season, on identical images. Paired…, Every measured set per season, so the headline is read next to its qualifiers., write_figures()

### Community 44 - "PB Half-Normal Plot"
Cohesion: 0.47
Nodes (5): _factor_style(), half_normal_plot(), _main(), Half-normal effects plot for a Plackett-Burman screen. Standalone and side-…, |effect| against its half-normal quantile; inert contrasts fall on a line.…

### Community 45 - "Lenth's PSE Implementation"
Cohesion: 0.33
Nodes (5): Why Lenth must see one representative per direction, not all columns. Feeding…, lenth(), Student-t inverse CDF, Cornish-Fisher expansion off the normal quantile.…, Lenth's pseudo standard error and its two margins. An unreplicated design has…, _t_quantile()

### Community 46 - "YOLO Label Parsing"
Cohesion: 0.40
Nodes (4): Instance, parse_label_file(), One annotated object: a YOLO bounding box in normalized coordinates., Parse one YOLO label file into instances plus any per-row issues found. Exactly…

### Community 47 - "Roihu Cluster Access & GA Tuner"
Cohesion: 0.40
Nodes (5): Running RoadSight on CSC Roihu, Roihu Slurm Partition Table, SSH Key Plus 24h Certificate Access, tune.py (Ultralytics genetic Tuner driver), Genetic Tuner No Better Than Random Sampling

### Community 48 - "lr0 Sweep Fold 2 Configs"
Cohesion: 0.40
Nodes (5): lr0-cliff lr0=1e-05 fold_2 config, lr0-cliff lr0=3.16e-03 fold_2 config, lr0-cliff lr0=3.16e-05 fold_2 config, lr0-upper lr0=1e-01 fold_2 config, lr0-upper lr0=1e-02 fold_2 config

### Community 49 - "RoadSight Project Concepts"
Cohesion: 0.40
Nodes (5): W&B Hyperparameter Tuning, K-Fold Cross-Validation, RoadSight Project, tune.py, YOLOv11 Object Detection

### Community 51 - "Roboflow Tag-Based Season Map"
Cohesion: 0.50
Nodes (4): image_tags(), stem -> [tag, ...] from data/tags.json, or {} when it has not been written.…, stem -> season, from the Roboflow tags. A stem tagged both summer and winter is…, season_map_from_tags()

### Community 52 - "YOLO26n One2One Head Rationale"
Cohesion: 0.50
Nodes (4): One2One Weak-Supervision Rationale, YOLO26n One2One (NMS-free) Head, YOLOv10 NMS-Free Docs, YOLOv10 Review Article

### Community 53 - "MuSGD Optimizer Selection"
Cohesion: 0.50
Nodes (4): optimizer=auto Cannot Select MuSGD Here, MuSGD Optimizer for YOLO26 Family, optimizer: MuSGD Decision, Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models

### Community 54 - "lr0 Sweep Fold 1 Configs"
Cohesion: 0.50
Nodes (4): lr0-cliff lr0=1e-05 fold_1 config, lr0-cliff lr0=3.16e-03 fold_1 config, lr0-upper lr0=1e-01 fold_1 config, lr0-upper lr0=1e-02 fold_1 config

### Community 55 - "lr0 Sweep Fold 3 Configs"
Cohesion: 0.50
Nodes (4): lr0-cliff lr0=1e-05 fold_3 config, lr0-cliff lr0=3.16e-03 fold_3 config, lr0-cliff lr0=3.16e-05 fold_3 config, lr0-upper lr0=1e-01 fold_3 config

### Community 56 - "lr0 Sweep Fold 4 Configs"
Cohesion: 0.50
Nodes (4): lr0-cliff lr0=1e-05 fold_4 config, lr0-cliff lr0=3.16e-03 fold_4 config, lr0-cliff lr0=3.16e-05 fold_4 config, lr0-upper lr0=1e-01 fold_4 config

### Community 57 - "lr0 Sweep Fold 0 Configs"
Cohesion: 0.50
Nodes (4): lr0-cliff lr0=3.16e-03 fold_0 config, lr0-cliff lr0=3.16e-05 fold_0 config, lr0-upper lr0=1e-01 fold_0 config, lr0-upper lr0=1e-02 fold_0 config

### Community 58 - "Morris Elementary Effects Method"
Cohesion: 0.67
Nodes (3): Morris (1991), Elementary Effects screening method, Morris / Elementary Effects screening, Raj et al. (2024), Deep learning approach to Morris sensitivity analysis, PAMM

## Ambiguous Edges - Review These
- `Academic Project Page Template` → `Placeholder Sample PDF (template leftover)`  [AMBIGUOUS]
  static/pdfs/sample.pdf · relation: conceptually_related_to

## Knowledge Gaps
- **154 isolated node(s):** `wandb_sync.sh script`, `run_search_local.sh script`, `Deploy GitHub Pages Workflow`, `tune.py`, `Precision-Effective Filter Control` (+149 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 506 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **13 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `Academic Project Page Template` and `Placeholder Sample PDF (template leftover)`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **Why does `baseline-recipe fold_0 args.yaml` connect `Stage 3 Scripts Overview` to `Training Script Internals`?**
  _High betweenness centrality (0.231) - this node is a cross-community bridge._
- **Why does `kfold_split.py (5-fold site-grouped split builder)` connect `Stage 3 Scripts Overview` to `Roihu Cluster Throughput Tuning`?**
  _High betweenness centrality (0.231) - this node is a cross-community bridge._
- **Why does `todo.md (project task/finding log)` connect `DSD Screening Pipeline` to `Stage 3 Scripts Overview`, `Roihu Cluster Throughput Tuning`?**
  _High betweenness centrality (0.231) - this node is a cross-community bridge._
- **Are the 17 inferred relationships involving `Run 3 -- Ultralytics Ray Tune (ASHA + Optuna), 100 iterations, 2 GPUs (COMPLETE): best mAP50-95=0.39802 at iteration 100, trial 517f2d12, 1h19m48s wall` (e.g. with `Ray Tune trial ray_e51062f2 args (lr0=0.00892, momentum=0.9376, degrees=20.67, mosaic=0.368)` and `Ray Tune trial ray_e551e853 args (lr0=0.00255, momentum=0.9443, degrees=4.98, mosaic=0.522)`) actually correct?**
  _`Run 3 -- Ultralytics Ray Tune (ASHA + Optuna), 100 iterations, 2 GPUs (COMPLETE): best mAP50-95=0.39802 at iteration 100, trial 517f2d12, 1h19m48s wall` has 17 INFERRED edges - model-reasoned connections that need verification._
- **What connects `wandb_sync.sh script`, `run_search_local.sh script`, `Deploy GitHub Pages Workflow` to the rest of the system?**
  _154 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `lr0 Sweep Fold Configs` be split into smaller, more focused modules?**
  _Cohesion score 0.10230179028132992 - nodes in this community are weakly interconnected._