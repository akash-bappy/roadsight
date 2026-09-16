# Graph Report - codebase  (2026-09-16)

## Corpus Check
- 50 files · ~128,627 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 672 nodes · 1231 edges · 32 communities (30 shown, 2 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 39 edges (avg confidence: 0.81)
- Token cost: 271,172 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Roboflow Dataset Ingestion|Roboflow Dataset Ingestion]]
- [[_COMMUNITY_K-Fold Training Pipeline|K-Fold Training Pipeline]]
- [[_COMMUNITY_K-Fold Statistical Analysis|K-Fold Statistical Analysis]]
- [[_COMMUNITY_LOSO Seasonal Evaluation|LOSO Seasonal Evaluation]]
- [[_COMMUNITY_Cross-Validation Methodology & Citations|Cross-Validation Methodology & Citations]]
- [[_COMMUNITY_Baseline Training & Architecture Refs|Baseline Training & Architecture Refs]]
- [[_COMMUNITY_Baseline Model Comparison Report|Baseline Model Comparison Report]]
- [[_COMMUNITY_Dataset Analysis & Reporting|Dataset Analysis & Reporting]]
- [[_COMMUNITY_Image Metadata & Geolocation|Image Metadata & Geolocation]]
- [[_COMMUNITY_Dataset Figure Generation|Dataset Figure Generation]]
- [[_COMMUNITY_K-Fold Split Assignment|K-Fold Split Assignment]]
- [[_COMMUNITY_LOSO Split Construction|LOSO Split Construction]]
- [[_COMMUNITY_Image Property Analysis|Image Property Analysis]]
- [[_COMMUNITY_Benchmark Board & Archiving Utils|Benchmark Board & Archiving Utils]]
- [[_COMMUNITY_Board Power & Clock State|Board Power & Clock State]]
- [[_COMMUNITY_Season Split Materialization|Season Split Materialization]]
- [[_COMMUNITY_Season & Tag Resolution|Season & Tag Resolution]]
- [[_COMMUNITY_Export Artifact Hashing|Export Artifact Hashing]]
- [[_COMMUNITY_Archived Sweep Defects & Aggregation|Archived Sweep Defects & Aggregation]]
- [[_COMMUNITY_Precision & Device Selection|Precision & Device Selection]]
- [[_COMMUNITY_Class Composition Stats|Class Composition Stats]]
- [[_COMMUNITY_Markdown Table Rendering|Markdown Table Rendering]]
- [[_COMMUNITY_YOLO Label Parsing|YOLO Label Parsing]]
- [[_COMMUNITY_Sustained Power & FPS Measurement|Sustained Power & FPS Measurement]]
- [[_COMMUNITY_Geography & Montage Figures|Geography & Montage Figures]]
- [[_COMMUNITY_LOSO Generalization Gap Figure|LOSO Generalization Gap Figure]]
- [[_COMMUNITY_Sweep Warning Checks|Sweep Warning Checks]]
- [[_COMMUNITY_Jetson Power Mode Query|Jetson Power Mode Query]]
- [[_COMMUNITY_Path & Frame Sampling Helpers|Path & Frame Sampling Helpers]]
- [[_COMMUNITY_Exemplar Frame Scoring|Exemplar Frame Scoring]]
- [[_COMMUNITY_W&B Sync Script|W&B Sync Script]]
- [[_COMMUNITY_Python Dependencies|Python Dependencies]]

## God Nodes (most connected - your core abstractions)
1. `main()` - 26 edges
2. `build_report()` - 22 edges
3. `generate_figures()` - 20 edges
4. `main()` - 17 edges
5. `add_sample_montage()` - 14 edges
6. `class_counts()` - 14 edges
7. `class_name()` - 13 edges
8. `main()` - 13 edges
9. `K-fold cross-validation baseline arm (kfold/README.md)` - 13 edges
10. `main()` - 12 edges

## Surprising Connections (you probably didn't know these)
- `Precision axis (FP32/FP16/INT8) never took effect in archived sweep` --semantically_similar_to--> `optimizer='auto' can never select MuSGD on this dataset size; name it explicitly`  [INFERRED] [semantically similar]
  bench/bench.md → train/train_baseline.md
- `NCNN consistently reports higher mAP50-95 than PyTorch on same weights` --semantically_similar_to--> `YOLO26 one2one (NMS-free) head is under-supervised at this dataset size`  [AMBIGUOUS] [semantically similar]
  bench/result/result.md → train/train_baseline.md
- `Fold-to-fold difficulty confound (fold 3 scores far below other folds)` --semantically_similar_to--> `Unequal LOSO training pools (806-1030 images; autumn hardest fold twice over)`  [INFERRED] [semantically similar]
  kfold/README.md → loso/loso.yaml
- `Selection bias of best-of-N on a noisy k-fold objective (sigma_K*sqrt(2lnN))` --semantically_similar_to--> `Nadeau-Bengio overlap correction (1/K + rho) for correlated fold scores`  [INFERRED] [semantically similar]
  roihu/optuna_search.md → kfold/cv_protocol_report.md
- `write_fold()` --calls--> `source_paths()`  [INFERRED]
  loso/loso_split.py → kfold/kfold_split.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **LOSO benchmark figure jointly comparing pooled vs LOSO training across seasons on two mAP metrics** — result_loso_fig_loso_paired_loso_evaluation, result_loso_fig_loso_paired_pooled_training, result_loso_fig_loso_paired_map50_metric, result_loso_fig_loso_paired_map50_95_metric, result_loso_fig_loso_paired_winter_generalization_gap [EXTRACTED 1.00]
- **Cross-season mAP50-95 comparison across plain/matched/val evaluation variants** — result_loso_fig_loso_variants_plain_variant, result_loso_fig_loso_variants_matched_variant, result_loso_fig_loso_variants_val_variant, result_loso_fig_loso_variants_map50_95_metric [EXTRACTED 0.90]
- **Baseline benchmark -> K-fold -> LOSO -> Edge benchmark validation chain** — baseline_baseline_report, kfold_readme, loso_loso, bench_bench [EXTRACTED 1.00]
- **Nadeau-Bengio corrected CI applied across the k-fold outputs** — kfold_cv_protocol_report_nadeau_bengio_correction, kfold_kfold, result_kfold_results, rtdetr_l_kfold_results, kfold_readme_one_arm_kfold_design [EXTRACTED 1.00]
- **YOLO26 one2many vs one2one head trade-off across sweep, selection and k-fold docs** — train_train_baseline_one2one_undersupervision, baseline_baseline_report_head_comparison, result_model_selection_yolo26n_decision, baseline_frontier_model_finetuning_report_decision, result_kfold_results [EXTRACTED 1.00]

## Communities (32 total, 2 thin omitted)

### Community 0 - "Roboflow Dataset Ingestion"
Cohesion: 0.06
Nodes (67): backfill_images(), build_image_index(), build_label_index(), build_roboflow_label_index(), copy_sample(), download_from_roboflow(), download_roboflow_export(), fetch_project_images() (+59 more)

### Community 1 - "K-Fold Training Pipeline"
Cohesion: 0.05
Nodes (56): discover_folds(), eval_fold(), load_config(), log_aggregate_to_wandb(), main(), Train the BASELINE recipe on every K-fold. Config in kfold.yaml, stats in kfold_, A stage config with directories resolved against CODEBASE rather than the cwd., Resolve the baseline training arguments out of train.yaml, exactly as train.py d (+48 more)

### Community 2 - "K-Fold Statistical Analysis"
Cohesion: 0.08
Nodes (45): aggregate(), analyse(), _batch_actual(), _betainc(), _bootstrap_ci(), _by_fold_first(), _ci(), compare_arms() (+37 more)

### Community 3 - "LOSO Seasonal Evaluation"
Cohesion: 0.08
Nodes (40): _apply_style(), figure_paired(), figure_variants(), The headline: seen-season versus unseen-season, on identical images.      Paired, Every measured set per season, so the headline is read next to its qualifiers., aggregate(), _bar_labels(), cell_facts() (+32 more)

### Community 4 - "Cross-Validation Methodology & Citations"
Cohesion: 0.09
Nodes (39): Tuned trial-27 checkpoint (md5 c9048a71...), outside the validation chain, Baseline benchmark -> k-fold -> LOSO -> edge benchmark validation chain, Bouckaert & Frank (2004) — Evaluating Replicability of Significance Tests, Dietterich (1998) — Approximate Statistical Tests for Comparing Learning Algorithms, Nadeau & Bengio (2003) — Inference for the Generalization Error, Roberts et al. (2017) — Cross-validation strategies for structured data, Ultralytics K-Fold Cross Validation guide, RoadSight training code overview (readme.md) (+31 more)

### Community 5 - "Baseline Training & Architecture Refs"
Cohesion: 0.07
Nodes (37): Li et al. (2020) — Generalized Focal Loss, Jordan et al. (2024) — Muon optimizer for hidden layers, Feng et al. (2021) — TOOD: Task-aligned One-stage Object Detection, Khanam & Hussain (2024) — YOLOv11 architectural overview, Baseline training protocol and YOLO11/YOLO26 diagnosis (train_baseline.md), optimizer='auto' can never select MuSGD on this dataset size; name it explicitly, RT-DETR trains at 1280px unless mosaic=0.0 is forced (stretch=True bug), _eval_checkpoint() (+29 more)

### Community 6 - "Baseline Model Comparison Report"
Cohesion: 0.09
Nodes (32): Baseline benchmark readiness assessment, _batch_actual(), caveats(), _fmt3(), YOLO26 one2many (NMS) vs one2one (NMS-free) head comparison table, load(), load_yolo26_heads(), main() (+24 more)

### Community 7 - "Dataset Analysis & Reporting"
Cohesion: 0.08
Nodes (31): _clear_legend(), _clustered_median_interval(), _ecdf(), _esc(), generate_html_report(), generate_markdown_report(), _img_data_uri(), load_classes_from_yaml() (+23 more)

### Community 8 - "Image Metadata & Geolocation"
Cohesion: 0.12
Nodes (29): alt_band(), _attr(), _cached_telemetry(), _captured_at(), cluster_locations(), haversine_m(), image_records(), image_telemetry() (+21 more)

### Community 9 - "Dataset Figure Generation"
Cohesion: 0.15
Nodes (28): add_altitude_scale(), add_center_prior_by_class(), add_class_cooccurrence_by_season(), add_instances_per_frame(), add_sample_montage(), add_scale_by_class_season(), add_scale_ecdf(), class_abbrev_legend() (+20 more)

### Community 10 - "K-Fold Split Assignment"
Cohesion: 0.12
Nodes (27): _deviation_delta(), Rise in sum((placed - wanted)^2 / wanted) from adding `profile` to a split., assign_folds(), build_groups(), link(), load_rows(), main(), _md_table() (+19 more)

### Community 11 - "LOSO Split Construction"
Cohesion: 0.12
Nodes (25): carve_val(), classes_block(), load_class_names(), load_rows(), main(), parse_args(), print_folds(), Namespace (+17 more)

### Community 12 - "Image Property Analysis"
Cohesion: 0.13
Nodes (18): analyze_image_properties(), _aspect_label(), _band_share(), build_report(), calc_stats(), _labelled_frames(), list_images(), list_labels() (+10 more)

### Community 13 - "Benchmark Board & Archiving Utils"
Cohesion: 0.11
Nodes (19): _archive(), board_slug(), data_for_split(), detect_board(), main(), mark_ineffective(), model_md5(), onnx_providers() (+11 more)

### Community 14 - "Board Power & Clock State"
Cohesion: 0.15
Nodes (16): _cpu_state(), device_state(), _gpu_freq(), power_rails(), First line of a sysfs file, or None. Never raises: this is all best effort., (current, min, max, governor) for the integrated GPU, in MHz, or Nones.      Ori, (online cores, min observed MHz, max observed MHz, governor, locked).      Repor, cpu-thermal 48.2C; gpu-thermal 51.0C' across every named thermal zone.      Take (+8 more)

### Community 15 - "Season Split Materialization"
Cohesion: 0.17
Nodes (17): compose(), group_cells(), load_rows(), main(), parse_args(), Namespace, Path, Per-season slices of the existing val and test splits, for cross-season evaluati (+9 more)

### Community 16 - "Season & Tag Resolution"
Cohesion: 0.15
Nodes (17): build_tag_stats(), image_tags(), stem -> [tag, ...] from data/tags.json, or {} when it has not been written., Where season/tag information came from, for report provenance., stem -> season, from the data/metadata.json manifest.      Preferred over the ra, stem -> season, from the Roboflow tags.      A stem tagged both summer and winte, stem -> capture season, from the ingest_log.csv sidecars under images/., stem -> capture season: the manifest first, then the tags, then the sidecars. (+9 more)

### Community 17 - "Export Artifact Hashing"
Cohesion: 0.14
Nodes (14): artifact_path(), clean_artifacts(), digest(), export_path(), export_table(), peak_rss_mb(), This process's high-water RSS in MB, or None off Linux.      Recorded per pass b, {format argument: {name, suffix, valid_args, cpu, gpu}} from Ultralytics.      R (+6 more)

### Community 18 - "Archived Sweep Defects & Aggregation"
Cohesion: 0.24
Nodes (11): aggregate(), bench.py's 16 controls (board-state capture, artifact hashing, subprocess isolation, etc.), _isnum(), Orin NX not in a comparable operating state (clock/power-mode defect), Precision axis (FP32/FP16/INT8) never took effect in archived sweep, Median, min and max latency per (format, precision), excluding dead rows.      A, First installed version among candidate distribution names, or None.      Uses p, Versions of everything that can change a latency number.      The archived runs (+3 more)

### Community 19 - "Precision & Device Selection"
Cohesion: 0.17
Nodes (12): backend_device(), label(), precision_supported(), Shuffle every valid (format, precision) pair over `--repeat` passes.      Return, INT8' / 'FP16' / 'FP32' from the integer the CLI takes., Can this format receive this precision flag at all?      FP32 is always availabl, Can `benchmark()` run inference on this format on this machine at all?      A fo, The device to hand the worker for this format, which is not always --device. (+4 more)

### Community 20 - "Class Composition Stats"
Cohesion: 0.24
Nodes (11): class_counts(), Counter, {class_id: n_boxes} for a YOLO label file.      The per-class counterpart to lab, build_composition(), Machine-readable validation-fold composition from the assignment itself.      Th, (image, label) for a stem, inside whichever split dataset_prepare put it in., source_paths(), compose() (+3 more)

### Community 21 - "Markdown Table Rendering"
Cohesion: 0.20
Nodes (10): add_table_figures(), _markdown_table(), _md_escape(), _md_escape_plain(), Escape a cell value for Markdown, and map the unicode we actually emit.      A c, Neutralise the two characters that would break a pipe table., Write a pipe table beside the PNG/JSON, for the paper to be authored from., Render a table as PNG + companion JSON + a Markdown pipe table.      Three artef (+2 more)

### Community 22 - "YOLO Label Parsing"
Cohesion: 0.20
Nodes (8): class_abbrev_map(), Instance, parse_label_file(), Image filename for a label stem, so issues can be traced back to Roboflow., One annotated object: a YOLO bounding box in normalized coordinates., Parse one YOLO label file into instances plus any per-row issues found.      Exa, Short axis/table labels: roundabout -> R, t_intersection -> T.      Class names, source_image_name()

### Community 23 - "Sustained Power & FPS Measurement"
Cohesion: 0.25
Nodes (6): PowerSampler, Mean and peak board watts over a timed region, sampled in a thread.      Used on, This process's resident set right now, in MB, or None off Linux., End-to-end FPS, board watts and steady-state RSS for one exported artifact., rss_mb(), sustained()

### Community 24 - "Geography & Montage Figures"
Cohesion: 0.25
Nodes (8): build_geography_stats(), _normalise_overrides(), MONTAGE_FRAMES in either shape -> [((row, col), frame_ref), ...].      Accepts t, Fill the season grid: `n_rows` frames per column, one per (row, column).      Th, Cross-tabulate capture site and flight altitude against splits and classes., _select_montage_grid(), load_metadata(), Read data/metadata.json into {stem: record}, or {} when it is absent.      Absen

### Community 25 - "LOSO Generalization Gap Figure"
Cohesion: 0.38
Nodes (7): LOSO Paired Bar Chart (mAP50 vs mAP50-95, Pooled vs LOSO by Season), Leave-One-Season-Out (LOSO) Cross-Validation, mAP@50-95 Metric, mAP@50 Metric, Pooled Training (model trained including the target season), Seasonal Domain Shift Degrades Detector Generalization, Winter shows the largest pooled-to-LOSO performance drop (mAP50: 0.727 to 0.253; mAP50-95: 0.394 to 0.076), larger than summer (0.830->0.413; 0.491->0.210) or autumn (0.718->0.617; 0.370->0.289)

### Community 26 - "Sweep Warning Checks"
Cohesion: 0.50
Nodes (4): _max_temp(), Hottest thermal zone in a device_state dict, as a float, or None., (warnings, blocking) for conditions that make the rows less comparable.      The, sweep_warnings()

### Community 27 - "Jetson Power Mode Query"
Cohesion: 0.50
Nodes (4): power_mode(), Run a command and return its combined output, or None if it is not there.      E, (name, id) from `nvpmodel -q`, or (None, None) off a Jetson.      Output is two, _sh()

### Community 28 - "Path & Frame Sampling Helpers"
Cohesion: 0.50
Nodes (4): Resolve a relative path against this script, not the cwd., A few real images from the yaml's scored split, for warmup and power.      Real, resolve(), sample_images()

### Community 29 - "Exemplar Frame Scoring"
Cohesion: 0.50
Nodes (4): _clipped_edge_count(), _exemplar_score(), How well one frame shows `class_id`: the area of its clearest box.      Area alo, Number of frame edges an annotation touches within a 2% guard band.

## Ambiguous Edges - Review These
- `NCNN consistently reports higher mAP50-95 than PyTorch on same weights` → `YOLO26 one2one (NMS-free) head is under-supervised at this dataset size`  [AMBIGUOUS]
  bench/result/result.md · relation: semantically_similar_to

## Knowledge Gaps
- **15 isolated node(s):** `wandb_sync.sh script`, `Training Code Python Dependencies`, `mAP@50 Metric`, `mAP@50-95 Metric`, `mAP50-95 Metric` (+10 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `NCNN consistently reports higher mAP50-95 than PyTorch on same weights` and `YOLO26 one2one (NMS-free) head is under-supervised at this dataset size`?**
  _Edge tagged AMBIGUOUS (relation: semantically_similar_to) - confidence is low._
- **Why does `_apply_style()` connect `LOSO Seasonal Evaluation` to `Dataset Figure Generation`, `Dataset Analysis & Reporting`?**
  _High betweenness centrality (0.421) - this node is a cross-community bridge._
- **Why does `score()` connect `LOSO Seasonal Evaluation` to `K-Fold Training Pipeline`, `Baseline Training & Architecture Refs`?**
  _High betweenness centrality (0.363) - this node is a cross-community bridge._
- **Why does `_release()` connect `K-Fold Training Pipeline` to `LOSO Seasonal Evaluation`, `Baseline Training & Architecture Refs`?**
  _High betweenness centrality (0.240) - this node is a cross-community bridge._
- **What connects `INT8' / 'FP16' / 'FP32' from the integer the CLI takes.`, `Identify the board so a results file can be attributed to hardware.      Pi and`, `Short, filename-safe tag: 'Raspberry Pi 5 Model B' -> 'raspberry-pi-5'.` to the rest of the system?**
  _274 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Roboflow Dataset Ingestion` be split into smaller, more focused modules?**
  _Cohesion score 0.05839727195225917 - nodes in this community are weakly interconnected._
- **Should `K-Fold Training Pipeline` be split into smaller, more focused modules?**
  _Cohesion score 0.0544464609800363 - nodes in this community are weakly interconnected._