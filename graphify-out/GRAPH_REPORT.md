# Graph Report - codebase  (2026-08-25)

## Corpus Check
- 69 files · ~122,486 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 757 nodes · 1373 edges · 45 communities (41 shown, 4 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 48 edges (avg confidence: 0.82)
- Token cost: 495,707 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Dataset Prep & Roboflow Ingest|Dataset Prep & Roboflow Ingest]]
- [[_COMMUNITY_Edge Benchmark Script (bench.py)|Edge Benchmark Script (bench.py)]]
- [[_COMMUNITY_Baseline Training Findings|Baseline Training Findings]]
- [[_COMMUNITY_Season Figure Rendering|Season Figure Rendering]]
- [[_COMMUNITY_Dataset Analysis Reporting|Dataset Analysis Reporting]]
- [[_COMMUNITY_LOSO Training Pipeline|LOSO Training Pipeline]]
- [[_COMMUNITY_Results Summary Aggregation|Results Summary Aggregation]]
- [[_COMMUNITY_Dataset Analysis Figure Builders|Dataset Analysis Figure Builders]]
- [[_COMMUNITY_K-Fold Split Composition|K-Fold Split Composition]]
- [[_COMMUNITY_Image Metadata & Telemetry|Image Metadata & Telemetry]]
- [[_COMMUNITY_LOSO Fold Splitting|LOSO Fold Splitting]]
- [[_COMMUNITY_K-Fold TrainingEval|K-Fold Training/Eval]]
- [[_COMMUNITY_Per-Fold Checkpoint Evaluation|Per-Fold Checkpoint Evaluation]]
- [[_COMMUNITY_Overview Figure Generation|Overview Figure Generation]]
- [[_COMMUNITY_Report Figure Candidates|Report Figure Candidates]]
- [[_COMMUNITY_Image Property Analysis|Image Property Analysis]]
- [[_COMMUNITY_Season Split Builder|Season Split Builder]]
- [[_COMMUNITY_SeasonTag Provenance Lookup|Season/Tag Provenance Lookup]]
- [[_COMMUNITY_Benchmark Board-State Controls|Benchmark Board-State Controls]]
- [[_COMMUNITY_K-Fold & Season Module Docs|K-Fold & Season Module Docs]]
- [[_COMMUNITY_Markdown Table Rendering|Markdown Table Rendering]]
- [[_COMMUNITY_YOLO Label Parsing|YOLO Label Parsing]]
- [[_COMMUNITY_LOSO Aggregation Stats|LOSO Aggregation Stats]]
- [[_COMMUNITY_Per-Class Season Accuracy (Test)|Per-Class Season Accuracy (Test)]]
- [[_COMMUNITY_Edge Benchmark & Model Selection Docs|Edge Benchmark & Model Selection Docs]]
- [[_COMMUNITY_Per-Class Instance Counting|Per-Class Instance Counting]]
- [[_COMMUNITY_Model Zoo Comparison Table|Model Zoo Comparison Table]]
- [[_COMMUNITY_Per-Class Season Accuracy (Val)|Per-Class Season Accuracy (Val)]]
- [[_COMMUNITY_Withdrawn Benchmark Sweep|Withdrawn Benchmark Sweep]]
- [[_COMMUNITY_Model Selection Rationale|Model Selection Rationale]]
- [[_COMMUNITY_Tuning Gain vs Noise Floor|Tuning Gain vs Noise Floor]]
- [[_COMMUNITY_GeographySite Cross-Tabulation|Geography/Site Cross-Tabulation]]
- [[_COMMUNITY_Tuned vs Untuned Comparison Table|Tuned vs Untuned Comparison Table]]
- [[_COMMUNITY_Season mAP Breakdown (Val)|Season mAP Breakdown (Val)]]
- [[_COMMUNITY_Benchmark Precision-Axis Defect|Benchmark Precision-Axis Defect]]
- [[_COMMUNITY_Paired K-Fold Tuning Comparison|Paired K-Fold Tuning Comparison]]
- [[_COMMUNITY_Mosaic Augmentation Findings|Mosaic Augmentation Findings]]
- [[_COMMUNITY_RT-DETR Training Quirks|RT-DETR Training Quirks]]
- [[_COMMUNITY_Frame Exemplar Scoring|Frame Exemplar Scoring]]
- [[_COMMUNITY_K-Fold Symlink Writer|K-Fold Symlink Writer]]
- [[_COMMUNITY_Hyperparameter Search Script|Hyperparameter Search Script]]
- [[_COMMUNITY_Tuning Gain Decomposition|Tuning Gain Decomposition]]
- [[_COMMUNITY_Tuning Verification Logging|Tuning Verification Logging]]
- [[_COMMUNITY_Tuning Verify Audit Trail|Tuning Verify Audit Trail]]
- [[_COMMUNITY_ProgLoss Weight Recording|ProgLoss Weight Recording]]

## God Nodes (most connected - your core abstractions)
1. `main()` - 26 edges
2. `build_report()` - 22 edges
3. `generate_figures()` - 20 edges
4. `main()` - 16 edges
5. `_release()` - 15 edges
6. `add_sample_montage()` - 14 edges
7. `class_counts()` - 14 edges
8. `class_name()` - 13 edges
9. `source_paths()` - 13 edges
10. `main()` - 13 edges

## Surprising Connections (you probably didn't know these)
- `Artifact Hashing / precision_effective Check` --semantically_similar_to--> `rtdetr-x Broken Validation Pass (Run Integrity)`  [INFERRED] [semantically similar]
  bench.md → model_selection.md
- `--repeat Median/Min/Max/Spread Reporting` --semantically_similar_to--> `0.032 Split-to-Split Noise Floor`  [INFERRED] [semantically similar]
  bench.md → kfold.yaml
- `ProgLoss Ramp Retargeting Tested and Rejected` --semantically_similar_to--> `YOLO26 One2One Head Under-Supervision Finding`  [INFERRED] [semantically similar]
  train.yaml → train_baseline.md
- `Model Capacity Does Not Help on This Small Dataset` --semantically_similar_to--> `Genetic Tuner Indistinguishable From Random Search`  [INFERRED] [semantically similar]
  train_baseline.md → tune/tuning.md
- `Edge Benchmark Protocol (bench.md)` --shares_data_with--> `Superseded Results Notice`  [INFERRED]
  bench.md → bench/result/README.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **The Withdrawn 2026-08-24 Benchmark Sweep and Its Two Defects** — codebase_bench_archived_sweep, codebase_bench_orin_nx_state_defect, codebase_bench_precision_axis_defect, result_orin_nano_report, result_orin_nx_report, result_raspberry_pi_5_report [EXTRACTED 0.90]
- **bench.py's Controls Closing the Withdrawn Sweep's Defects** — codebase_bench_benchpy, codebase_bench_device_state_control, codebase_bench_require_power_mode, codebase_bench_precision_effective_check, codebase_bench_subprocess_isolation, codebase_bench_backend_device_field [EXTRACTED 0.90]
- **model_selection.md's Reference Bibliography** — codebase_model_selection_doc, codebase_model_selection_yolov10_paper, codebase_model_selection_augmentation_survey, codebase_model_selection_yolov4_paper, codebase_model_selection_quantization_paper, codebase_model_selection_tensorrt_jetson_paper, codebase_model_selection_rtdetr_paper [EXTRACTED 0.85]
- **Cross-Season Evaluation Result Figures** — season_season_config, result_fig_season_test, result_fig_season_val, result_fig_season_per_class_test, result_fig_season_per_class_val, result_fig_season_val_vs_test [EXTRACTED 1.00]
- **LOSO Cross-Season Experiment Group** — season_loso_config, result_loso_fig_loso_paired, result_loso_fig_loso_variants, season_season_pooled_checkpoint [EXTRACTED 1.00]
- **Hyperparameter Tuning Search and Critique** — tune_tune_config, season_best_hyperparameters_config, tuning_doc, tuning_genetic_tuner_no_better_than_random [INFERRED 0.85]

## Communities (45 total, 4 thin omitted)

### Community 0 - "Dataset Prep & Roboflow Ingest"
Cohesion: 0.06
Nodes (69): backfill_images(), build_image_index(), build_label_index(), build_roboflow_label_index(), copy_sample(), download_from_roboflow(), download_roboflow_export(), fetch_project_images() (+61 more)

### Community 1 - "Edge Benchmark Script (bench.py)"
Cohesion: 0.06
Nodes (60): aggregate(), _archive(), artifact_path(), backend_device(), board_slug(), _cpu_state(), data_for_split(), detect_board() (+52 more)

### Community 2 - "Baseline Training Findings"
Cohesion: 0.06
Nodes (55): Model Capacity Does Not Help on This Small Dataset, DFL Removal Costs Nothing Measurable, Baseline Training Protocol and YOLO11 vs YOLO26 Diagnosis, MuSGD Fixes Confidence Calibration, Not mAP50-95, YOLO26 One2One Head Under-Supervision Finding, Two-Layer CUDA OOM Failsafe, Per-Class Structure: Roundabout Near Ceiling, Junctions Weak, RT-DETR Trains at 1280px Unless Stopped (+47 more)

### Community 3 - "Season Figure Rendering"
Cohesion: 0.08
Nodes (40): _apply_style(), figure_paired(), figure_variants(), The headline: seen-season versus unseen-season, on identical images.      Paired, Every measured set per season, so the headline is read next to its qualifiers., aggregate(), _bar_labels(), cell_facts() (+32 more)

### Community 4 - "Dataset Analysis Reporting"
Cohesion: 0.08
Nodes (31): _clear_legend(), _clustered_median_interval(), _ecdf(), _esc(), generate_html_report(), generate_markdown_report(), _img_data_uri(), load_classes_from_yaml() (+23 more)

### Community 5 - "LOSO Training Pipeline"
Cohesion: 0.10
Nodes (30): discover_folds(), eval_fold(), fold_facts(), load_config(), _load_reports(), _log_row(), log_to_wandb(), main() (+22 more)

### Community 6 - "Results Summary Aggregation"
Cohesion: 0.12
Nodes (27): baseline_table(), best_run_per_model(), collect_runs(), _current_classes(), _epoch_record(), _fitness(), load_summary(), main() (+19 more)

### Community 7 - "Dataset Analysis Figure Builders"
Cohesion: 0.15
Nodes (28): add_altitude_scale(), add_center_prior_by_class(), add_class_cooccurrence_by_season(), add_instances_per_frame(), add_sample_montage(), add_scale_by_class_season(), add_scale_ecdf(), class_abbrev_legend() (+20 more)

### Community 8 - "K-Fold Split Composition"
Cohesion: 0.12
Nodes (27): _deviation_delta(), Rise in sum((placed - wanted)^2 / wanted) from adding `profile` to a split., assign_folds(), build_composition(), build_groups(), load_rows(), main(), _md_table() (+19 more)

### Community 9 - "Image Metadata & Telemetry"
Cohesion: 0.13
Nodes (27): alt_band(), _attr(), _cached_telemetry(), _captured_at(), haversine_m(), image_records(), image_telemetry(), ingest_log_index() (+19 more)

### Community 10 - "LOSO Fold Splitting"
Cohesion: 0.13
Nodes (23): classes_block(), load_class_names(), load_rows(), main(), parse_args(), print_folds(), Namespace, Path (+15 more)

### Community 11 - "K-Fold Training/Eval"
Cohesion: 0.13
Nodes (22): aggregate(), _batch_actual(), check_provenance(), discover_folds(), load_config(), _load_reports(), log_aggregate_to_wandb(), main() (+14 more)

### Community 12 - "Per-Fold Checkpoint Evaluation"
Cohesion: 0.13
Nodes (22): eval_fold(), Score one fold's best.pt on each configured split, through every head it exposes, One W&B run: train one fold at one seed, then score the checkpoint., _run(), _eval_checkpoint(), eval_existing(), _find_checkpoint(), load_config() (+14 more)

### Community 13 - "Overview Figure Generation"
Cohesion: 0.19
Nodes (22): arrow(), body_lines(), build_scene(), check_fits(), _chrome(), esc(), est_width(), export_pdf() (+14 more)

### Community 14 - "Report Figure Candidates"
Cohesion: 0.26
Nodes (19): DataFrame, Figure, add_status_banner(), altitude_scale(), apply_style(), clustered_median_interval(), cross_season_transfer(), deployment_pareto() (+11 more)

### Community 15 - "Image Property Analysis"
Cohesion: 0.13
Nodes (18): analyze_image_properties(), _aspect_label(), _band_share(), build_report(), calc_stats(), _labelled_frames(), list_images(), list_labels() (+10 more)

### Community 16 - "Season Split Builder"
Cohesion: 0.17
Nodes (17): compose(), group_cells(), load_rows(), main(), parse_args(), Namespace, Path, Per-season slices of the existing val and test splits, for cross-season evaluati (+9 more)

### Community 17 - "Season/Tag Provenance Lookup"
Cohesion: 0.15
Nodes (17): build_tag_stats(), image_tags(), stem -> [tag, ...] from data/tags.json, or {} when it has not been written., Where season/tag information came from, for report provenance., stem -> season, from the data/metadata.json manifest.      Preferred over the ra, stem -> season, from the Roboflow tags.      A stem tagged both summer and winte, stem -> capture season, from the ingest_log.csv sidecars under images/., stem -> capture season: the manifest first, then the tags, then the sidecars. (+9 more)

### Community 18 - "Benchmark Board-State Controls"
Cohesion: 0.27
Nodes (10): backend_device Actual-Execution-Location Field, bench.py (rebuilt benchmark script), device_state() Board State Recording Control, NCNN Orin NX 3.8x Run-to-Run Spread Finding, Orin NX Non-Comparable Operating State Defect, --repeat Median/Min/Max/Spread Reporting, --require-power-mode Abort Control, Ultralytics benchmark() Function (+2 more)

### Community 19 - "K-Fold & Season Module Docs"
Cohesion: 0.31
Nodes (10): K-Fold Cross-Validation Configuration (kfold.yaml), kfold_split.py (site-grouped stratified fold builder), kfold_train.py (k-fold training/eval), RoadSight-kfold-yolo26n W&B Project, Cross-Season Validation, RoadSight Training Code README, Leave-One-Season-Out (LOSO) Validation, season/ Cross-Season & LOSO Module (+2 more)

### Community 20 - "Markdown Table Rendering"
Cohesion: 0.20
Nodes (10): add_table_figures(), _markdown_table(), _md_escape(), _md_escape_plain(), Escape a cell value for Markdown, and map the unicode we actually emit.      A c, Neutralise the two characters that would break a pipe table., Write a pipe table beside the PNG/JSON, for the paper to be authored from., Render a table as PNG + companion JSON + a Markdown pipe table.      Three artef (+2 more)

### Community 21 - "YOLO Label Parsing"
Cohesion: 0.20
Nodes (8): class_abbrev_map(), Instance, parse_label_file(), Image filename for a label stem, so issues can be traced back to Roboflow., One annotated object: a YOLO bounding box in normalized coordinates., Parse one YOLO label file into instances plus any per-row issues found.      Exa, Short axis/table labels: roundabout -> R, t_intersection -> T.      Class names, source_image_name()

### Community 22 - "LOSO Aggregation Stats"
Cohesion: 0.22
Nodes (10): mean / std / min / max over the folds, with the raw values kept.      Sample sta, _stats(), aggregate(), _domain_confounds(), _per_class(), _pooled_context(), season_val.py's per-season val/test cell numbers, for context beside `matched`., Per-season rows, the LOSO spread, and the paired seen-vs-unseen gap. (+2 more)

### Community 23 - "Per-Class Season Accuracy (Test)"
Cohesion: 0.31
Nodes (10): Per-Class Accuracy by Season, Test Split (Figure), Low sample size caveat (autumn roundabout, n=7, too few instances), mAP50-95 metric, Roundabout class, Seasonal accuracy variation (summer/winter/autumn), Summer season yields highest per-class accuracy, T intersection class, Test split (dataset) (+2 more)

### Community 24 - "Edge Benchmark & Model Selection Docs"
Cohesion: 0.22
Nodes (9): Edge Benchmark Protocol (bench.md), On-Device Benchmarking Deferred to bench.py, Model Selection Document, Raspberry Pi 5 Real-Time Infeasibility at 640x640, Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference [4], TensorRT-Based Framework for Deep Learning Inference on Jetson Boards [5], bench/ Self-Contained Edge Benchmark Folder, train.py (baseline training) (+1 more)

### Community 25 - "Per-Class Instance Counting"
Cohesion: 0.28
Nodes (9): class_counts(), Counter, {class_id: n_boxes} for a YOLO label file.      The per-class counterpart to lab, (image, label) for a stem, inside whichever split dataset_prepare put it in., source_paths(), compose(), part_facts(), Images, backgrounds, sites and per-class instance counts for one part. (+1 more)

### Community 26 - "Model Zoo Comparison Table"
Cohesion: 0.33
Nodes (8): _fmt3(), load(), main(), models(), The model-zoo comparison table (tab:ol-main), generated rather than hand-typed., The zoo as one wide Markdown pipe table -- metrics down, models across.      Bes, .799 -- three decimals, no leading zero, as the table has always printed., render()

### Community 27 - "Per-Class Season Accuracy (Val)"
Cohesion: 0.36
Nodes (9): Per-Class Accuracy by Season, Val Split (Figure), mAP50-95 metric, Per-class accuracy by season analysis, roundabout class, Seasonal performance variation insight, Too-few-instances sample size caveat, t intersection class, tuned-yolo26n model (+1 more)

### Community 28 - "Withdrawn Benchmark Sweep"
Cohesion: 0.43
Nodes (8): Archived 2026-08-24 Benchmark Sweep (Withdrawn), Orin Nano Test-Split Data Config, Orin Nano Benchmark Report (2026-08-24), Orin NX Test-Split Data Config, Orin NX Benchmark Report (2026-08-24), Raspberry Pi 5 Test-Split Data Config, Raspberry Pi 5 Benchmark Report (2026-08-24), Superseded Results Notice

### Community 29 - "Model Selection Rationale"
Cohesion: 0.25
Nodes (8): eval_splits [test, val] Reporting Order, primary_head one2many Reporting Choice, one2many (NMS) Head, one2one (NMS-free) Head, Pareto Analysis (Latency vs mAP), YOLO11s (Accuracy Alternative), YOLO26n (Chosen Edge Model), YOLOv10: Real-Time End-to-End Object Detection [1]

### Community 30 - "Tuning Gain vs Noise Floor"
Cohesion: 0.32
Nodes (8): Tuned Hyperparameters Block (hyp), MuSGD Optimizer Requirement, 0.032 Split-to-Split Noise Floor, Provenance Check Against best_hyperparameters.yaml, tune.py 100-Trial Hyperparameter Search, Validation-to-Test mAP Instability (std 0.032), K-Fold Paired Tuned vs Untuned Results Table, Tuning Gain: Schedule vs Search Decomposition

### Community 31 - "Geography/Site Cross-Tabulation"
Cohesion: 0.25
Nodes (8): build_geography_stats(), _normalise_overrides(), MONTAGE_FRAMES in either shape -> [((row, col), frame_ref), ...].      Accepts t, Fill the season grid: `n_rows` frames per column, one per (row, column).      Th, Cross-tabulate capture site and flight altitude against splits and classes., _select_montage_grid(), load_metadata(), Read data/metadata.json into {stem: record}, or {} when it is absent.      Absen

### Community 32 - "Tuned vs Untuned Comparison Table"
Cohesion: 0.39
Nodes (7): _cell(), collect(), main(), The tuned-vs-untuned comparison table, on ONE evaluation standard.      python t, One metric from an eval.json, tolerating both layouts it ships in., render_md(), _table()

### Community 33 - "Season mAP Breakdown (Val)"
Cohesion: 0.38
Nodes (7): fig_season_val.png (tuned-yolo26n mAP by season, val split), mAP50-95 metric, mAP50 metric, Seasonal performance breakdown (summer, winter, autumn), tuned-yolo26n model, Validation split evaluation, Winter season shows lowest AP (below pooled mean)

### Community 34 - "Benchmark Precision-Axis Defect"
Cohesion: 0.40
Nodes (6): RTX 2080 Ti FP16 Control Measurement, Precision Axis Never Took Effect Defect, Artifact Hashing / precision_effective Check, Run Order Read As Precision Confound, Per-Pair Subprocess Isolation Control, Ultralytics valid_args Flag-Dropping Mechanism

### Community 35 - "Paired K-Fold Tuning Comparison"
Cohesion: 0.47
Nodes (5): main(), _metric(), Path, Paired k-fold comparison: tuned vs untuned hyperparameters on identical folds., render_md()

### Community 36 - "Mosaic Augmentation Findings"
Cohesion: 0.40
Nodes (5): close_mosaic: 0 Fixed Setting, A Survey on Image Data Augmentation for Deep Learning [2], close_mosaic: 0 Measured-Negative Finding, mosaic: 0.5 Reduced Augmentation Recipe, YOLOv4: Optimal Speed and Accuracy of Object Detection [3]

### Community 37 - "RT-DETR Training Quirks"
Cohesion: 0.50
Nodes (5): RT-DETR-l, RT-DETR Never Letterboxes Quirk, RT-DETR Trains Without Mosaic Quirk, DETRs Beat YOLOs on Real-Time Object Detection [6], rtdetr-x Broken Validation Pass (Run Integrity)

### Community 38 - "Frame Exemplar Scoring"
Cohesion: 0.50
Nodes (4): _clipped_edge_count(), _exemplar_score(), How well one frame shows `class_id`: the area of its clearest box.      Area alo, Number of frame edges an annotation touches within a 2% guard band.

### Community 39 - "K-Fold Symlink Writer"
Cohesion: 0.50
Nodes (4): link(), Relative symlink dest -> src, replacing whatever is already there.      Relative, Materialise fold_0..fold_{k-1}, each a train/ + val/ tree of symlinks., write_folds()

### Community 40 - "Hyperparameter Search Script"
Cohesion: 0.50
Nodes (3): RoadSight hyperparameter search. Config lives in tune.yaml.      cd codebase &&, {mAP50, mAP50-95} for the untuned recipe on test, or None if absent., untuned_reference()

## Knowledge Gaps
- **24 isolated node(s):** `RTX 2080 Ti FP16 Control Measurement`, `Ultralytics benchmark() Function`, `RoadSight-kfold-yolo26n W&B Project`, `YOLO11s (Accuracy Alternative)`, `one2one (NMS-free) Head` (+19 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_apply_style()` connect `Season Figure Rendering` to `Dataset Analysis Reporting`, `Dataset Analysis Figure Builders`?**
  _High betweenness centrality (0.063) - this node is a cross-community bridge._
- **Why does `render_drawio()` connect `Overview Figure Generation` to `YOLO Label Parsing`?**
  _High betweenness centrality (0.034) - this node is a cross-community bridge._
- **Why does `_release()` connect `Per-Fold Checkpoint Evaluation` to `Season Figure Rendering`, `K-Fold Training/Eval`, `LOSO Training Pipeline`?**
  _High betweenness centrality (0.015) - this node is a cross-community bridge._
- **What connects `INT8' / 'FP16' / 'FP32' from the integer the CLI takes.`, `Identify the board so a results file can be attributed to hardware.      Pi and`, `Short, filename-safe tag: 'Raspberry Pi 5 Model B' -> 'raspberry-pi-5'.` to the rest of the system?**
  _280 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Dataset Prep & Roboflow Ingest` be split into smaller, more focused modules?**
  _Cohesion score 0.056338028169014086 - nodes in this community are weakly interconnected._
- **Should `Edge Benchmark Script (bench.py)` be split into smaller, more focused modules?**
  _Cohesion score 0.05573770491803279 - nodes in this community are weakly interconnected._
- **Should `Baseline Training Findings` be split into smaller, more focused modules?**
  _Cohesion score 0.05589225589225589 - nodes in this community are weakly interconnected._