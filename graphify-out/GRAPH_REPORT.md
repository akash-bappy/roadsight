# Graph Report - codebase  (2026-09-17)

## Corpus Check
- 53 files · ~136,072 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 732 nodes · 1291 edges · 46 communities (31 shown, 15 thin omitted)
- Extraction: 96% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 44 edges (avg confidence: 0.8)
- Token cost: 0 input · 75,908 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Dataset Preparation Pipeline|Dataset Preparation Pipeline]]
- [[_COMMUNITY_Training Pipeline (Base + K-fold)|Training Pipeline (Base + K-fold)]]
- [[_COMMUNITY_K-fold Statistical Analysis|K-fold Statistical Analysis]]
- [[_COMMUNITY_LOSO Training Pipeline|LOSO Training Pipeline]]
- [[_COMMUNITY_Cross-Validation Research Docs & Citations|Cross-Validation Research Docs & Citations]]
- [[_COMMUNITY_LOSO Seasonal Validation|LOSO Seasonal Validation]]
- [[_COMMUNITY_Baseline Model Selection Report|Baseline Model Selection Report]]
- [[_COMMUNITY_Dataset Analysis Report Generation|Dataset Analysis Report Generation]]
- [[_COMMUNITY_Orin Nano Edge Export Benchmark|Orin Nano Edge Export Benchmark]]
- [[_COMMUNITY_Dataset Analysis Figures|Dataset Analysis Figures]]
- [[_COMMUNITY_K-fold Dataset Splitting|K-fold Dataset Splitting]]
- [[_COMMUNITY_LOSO Dataset Splitting|LOSO Dataset Splitting]]
- [[_COMMUNITY_Image Metadata Extraction|Image Metadata Extraction]]
- [[_COMMUNITY_Benchmark Power & Thermal Sampling|Benchmark Power & Thermal Sampling]]
- [[_COMMUNITY_Dataset Image Property Analysis|Dataset Image Property Analysis]]
- [[_COMMUNITY_LOSO Season Splitting|LOSO Season Splitting]]
- [[_COMMUNITY_Benchmark Aggregation & Versioning|Benchmark Aggregation & Versioning]]
- [[_COMMUNITY_Dataset Season & Tag Mapping|Dataset Season & Tag Mapping]]
- [[_COMMUNITY_Benchmark Device & ONNX Providers|Benchmark Device & ONNX Providers]]
- [[_COMMUNITY_Benchmark Export Artifacts|Benchmark Export Artifacts]]
- [[_COMMUNITY_Benchmark Power Sampler & Quantization|Benchmark Power Sampler & Quantization]]
- [[_COMMUNITY_Benchmark Backend Device Support|Benchmark Backend Device Support]]
- [[_COMMUNITY_Fold Composition & Class Counts|Fold Composition & Class Counts]]
- [[_COMMUNITY_Benchmark Archiving|Benchmark Archiving]]
- [[_COMMUNITY_Dataset Analysis Markdown Tables|Dataset Analysis Markdown Tables]]
- [[_COMMUNITY_Dataset Label File Parsing|Dataset Label File Parsing]]
- [[_COMMUNITY_YOLO26 Head Architecture Comparison|YOLO26 Head Architecture Comparison]]
- [[_COMMUNITY_Dataset Geography Stats|Dataset Geography Stats]]
- [[_COMMUNITY_LOSO Paired Figure Concepts|LOSO Paired Figure Concepts]]
- [[_COMMUNITY_Benchmark Image Resolution|Benchmark Image Resolution]]
- [[_COMMUNITY_Dataset Exemplar Scoring|Dataset Exemplar Scoring]]
- [[_COMMUNITY_RT-DETR-X Training Divergence|RT-DETR-X Training Divergence]]
- [[_COMMUNITY_W&B Sync Script|W&B Sync Script]]
- [[_COMMUNITY_Model RT-DETR-L|Model: RT-DETR-L]]
- [[_COMMUNITY_Model YOLO11l|Model: YOLO11l]]
- [[_COMMUNITY_Model YOLO11m|Model: YOLO11m]]
- [[_COMMUNITY_Model YOLO11n|Model: YOLO11n]]
- [[_COMMUNITY_Model YOLO11s|Model: YOLO11s]]
- [[_COMMUNITY_Model YOLO11x|Model: YOLO11x]]
- [[_COMMUNITY_Model YOLOv8l|Model: YOLOv8l]]
- [[_COMMUNITY_Model YOLOv8m|Model: YOLOv8m]]
- [[_COMMUNITY_Model YOLOv8n|Model: YOLOv8n]]
- [[_COMMUNITY_Model YOLOv8s|Model: YOLOv8s]]
- [[_COMMUNITY_Model YOLOv8x|Model: YOLOv8x]]
- [[_COMMUNITY_Project Requirements Doc|Project Requirements Doc]]
- [[_COMMUNITY_Orin Nano Test Config|Orin Nano Test Config]]

## God Nodes (most connected - your core abstractions)
1. `main()` - 26 edges
2. `build_report()` - 22 edges
3. `generate_figures()` - 20 edges
4. `best.pt model checkpoint (md5 7dc03b7f...)` - 18 edges
5. `main()` - 17 edges
6. `add_sample_montage()` - 14 edges
7. `class_counts()` - 14 edges
8. `class_name()` - 13 edges
9. `main()` - 13 edges
10. `K-fold cross-validation baseline arm (kfold/README.md)` - 13 edges

## Surprising Connections (you probably didn't know these)
- `NCNN consistently reports higher mAP50-95 than PyTorch on same weights` --semantically_similar_to--> `YOLO26 one2one (NMS-free) head is under-supervised at this dataset size`  [AMBIGUOUS] [semantically similar]
  bench/result/result.md → train/train_baseline.md
- `Precision axis (FP32/FP16/INT8) never took effect in archived sweep` --semantically_similar_to--> `optimizer='auto' can never select MuSGD on this dataset size; name it explicitly`  [INFERRED] [semantically similar]
  bench/bench.md → train/train_baseline.md
- `Fold-to-fold difficulty confound (fold 3 scores far below other folds)` --semantically_similar_to--> `Unequal LOSO training pools (806-1030 images; autumn hardest fold twice over)`  [INFERRED] [semantically similar]
  kfold/README.md → loso/loso.yaml
- `Selection bias of best-of-N on a noisy k-fold objective (sigma_K*sqrt(2lnN))` --semantically_similar_to--> `Nadeau-Bengio overlap correction (1/K + rho) for correlated fold scores`  [INFERRED] [semantically similar]
  roihu/optuna_search.md → kfold/cv_protocol_report.md
- `ms_median/FPS_median vs sustained_fps metric definitions` --semantically_similar_to--> `Inference (ms) metric (per-model architecture latency)`  [INFERRED] [semantically similar]
  bench/result/orin-nano.md → result/baseline/baseline_report.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Baseline benchmark -> K-fold -> LOSO -> Edge benchmark validation chain** — baseline_baseline_report, kfold_readme, loso_loso, bench_bench [EXTRACTED 1.00]
- **Nadeau-Bengio corrected CI applied across the k-fold outputs** — kfold_cv_protocol_report_nadeau_bengio_correction, kfold_kfold, result_kfold_results, rtdetr_l_kfold_results, kfold_readme_one_arm_kfold_design [EXTRACTED 1.00]
- **YOLO26 one2many vs one2one head trade-off across sweep, selection and k-fold docs** — train_train_baseline_one2one_undersupervision, baseline_baseline_report_head_comparison, result_model_selection_yolo26n_decision, baseline_frontier_model_finetuning_report_decision, result_kfold_results [EXTRACTED 1.00]
- **LOSO benchmark figure jointly comparing pooled vs LOSO training across seasons on two mAP metrics** — result_loso_fig_loso_paired_loso_evaluation, result_loso_fig_loso_paired_pooled_training, result_loso_fig_loso_paired_map50_metric, result_loso_fig_loso_paired_map50_95_metric, result_loso_fig_loso_paired_winter_generalization_gap [EXTRACTED 1.00]
- **Cross-season mAP50-95 comparison across plain/matched/val evaluation variants** — result_loso_fig_loso_variants_plain_variant, result_loso_fig_loso_variants_matched_variant, result_loso_fig_loso_variants_val_variant, result_loso_fig_loso_variants_map50_95_metric [EXTRACTED 0.90]
- **Orin Nano Benchmark — Supported Export Formats** — result_orin_nano_tensorrt, result_orin_nano_torchscript, result_orin_nano_pytorch, result_orin_nano_ncnn, result_orin_nano_mnn, result_orin_nano_onnx, result_orin_nano_openvino, result_orin_nano_tensorflow_graphdef, result_orin_nano_tensorflow_savedmodel [EXTRACTED 1.00]
- **Orin Nano Benchmark — Formats With No Usable Row** — result_orin_nano_coreml, result_orin_nano_executorch, result_orin_nano_imx, result_orin_nano_litert, result_orin_nano_paddlepaddle, result_orin_nano_tensorflow_edge_tpu [EXTRACTED 1.00]
- **YOLO26 one2many vs one2one Head Comparison** — baseline_baseline_report_yolo26n, baseline_baseline_report_yolo26s, baseline_baseline_report_yolo26m, baseline_baseline_report_yolo26l, baseline_baseline_report_yolo26x, baseline_baseline_report_one2many_head, baseline_baseline_report_one2one_head [EXTRACTED 1.00]

## Communities (46 total, 15 thin omitted)

### Community 0 - "Dataset Preparation Pipeline"
Cohesion: 0.05
Nodes (73): backfill_images(), build_image_index(), build_label_index(), build_roboflow_label_index(), copy_sample(), download_from_roboflow(), download_roboflow_export(), fetch_project_images() (+65 more)

### Community 1 - "Training Pipeline (Base + K-fold)"
Cohesion: 0.06
Nodes (47): discover_folds(), eval_fold(), load_config(), log_aggregate_to_wandb(), main(), Train the BASELINE recipe on every K-fold. Config in kfold.yaml, stats in kfold_, A stage config with directories resolved against CODEBASE rather than the cwd., Resolve the baseline training arguments out of train.yaml, exactly as train.py d (+39 more)

### Community 2 - "K-fold Statistical Analysis"
Cohesion: 0.08
Nodes (45): aggregate(), analyse(), _batch_actual(), _betainc(), _bootstrap_ci(), _by_fold_first(), _ci(), compare_arms() (+37 more)

### Community 3 - "LOSO Training Pipeline"
Cohesion: 0.07
Nodes (41): aggregate(), discover_folds(), _domain_confounds(), eval_fold(), figure_variants(), fold_facts(), load_config(), _load_reports() (+33 more)

### Community 4 - "Cross-Validation Research Docs & Citations"
Cohesion: 0.09
Nodes (39): Tuned trial-27 checkpoint (md5 c9048a71...), outside the validation chain, Baseline benchmark -> k-fold -> LOSO -> edge benchmark validation chain, Bouckaert & Frank (2004) — Evaluating Replicability of Significance Tests, Dietterich (1998) — Approximate Statistical Tests for Comparing Learning Algorithms, Nadeau & Bengio (2003) — Inference for the Generalization Error, Roberts et al. (2017) — Cross-validation strategies for structured data, Ultralytics K-Fold Cross Validation guide, RoadSight training code overview (readme.md) (+31 more)

### Community 5 - "LOSO Seasonal Validation"
Cohesion: 0.08
Nodes (38): _apply_style(), figure_paired(), The headline: seen-season versus unseen-season, on identical images.      Paired, aggregate(), _bar_labels(), cell_facts(), discover_cells(), evaluate() (+30 more)

### Community 6 - "Baseline Model Selection Report"
Cohesion: 0.08
Nodes (35): Baseline benchmark readiness assessment, _batch_actual(), caveats(), _fmt3(), load(), load_yolo26_heads(), main(), models() (+27 more)

### Community 7 - "Dataset Analysis Report Generation"
Cohesion: 0.08
Nodes (31): _clear_legend(), _clustered_median_interval(), _ecdf(), _esc(), generate_html_report(), generate_markdown_report(), _img_data_uri(), load_classes_from_yaml() (+23 more)

### Community 8 - "Orin Nano Edge Export Benchmark"
Cohesion: 0.08
Nodes (31): RoadSight Baseline Benchmark Report, run/recipe/*/eval.json (source data), baseline_report.py (report generator), Inference (ms) metric (per-model architecture latency), mAP50 / mAP50-95 metrics, NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super, Unlocked GPU/CPU clocks (DVFS ramp) caveat, CoreML export format (no usable row on this board) (+23 more)

### Community 9 - "Dataset Analysis Figures"
Cohesion: 0.15
Nodes (28): add_altitude_scale(), add_center_prior_by_class(), add_class_cooccurrence_by_season(), add_instances_per_frame(), add_sample_montage(), add_scale_by_class_season(), add_scale_ecdf(), class_abbrev_legend() (+20 more)

### Community 10 - "K-fold Dataset Splitting"
Cohesion: 0.12
Nodes (27): _deviation_delta(), Rise in sum((placed - wanted)^2 / wanted) from adding `profile` to a split., assign_folds(), build_groups(), link(), load_rows(), main(), _md_table() (+19 more)

### Community 11 - "LOSO Dataset Splitting"
Cohesion: 0.12
Nodes (25): carve_val(), classes_block(), load_class_names(), load_rows(), main(), parse_args(), print_folds(), Namespace (+17 more)

### Community 12 - "Image Metadata Extraction"
Cohesion: 0.15
Nodes (23): alt_band(), _attr(), _cached_telemetry(), _captured_at(), haversine_m(), image_records(), image_telemetry(), ingest_log_index() (+15 more)

### Community 13 - "Benchmark Power & Thermal Sampling"
Cohesion: 0.12
Nodes (20): _cpu_state(), device_state(), _gpu_freq(), power_mode(), power_rails(), Run the checkpoint until the board's clocks have finished ramping.      Jetson's, First line of a sysfs file, or None. Never raises: this is all best effort., Run a command and return its combined output, or None if it is not there.      E (+12 more)

### Community 14 - "Dataset Image Property Analysis"
Cohesion: 0.13
Nodes (18): analyze_image_properties(), _aspect_label(), _band_share(), build_report(), calc_stats(), _labelled_frames(), list_images(), list_labels() (+10 more)

### Community 15 - "LOSO Season Splitting"
Cohesion: 0.17
Nodes (17): compose(), group_cells(), load_rows(), main(), parse_args(), Namespace, Path, Per-season slices of the existing val and test splits, for cross-season evaluati (+9 more)

### Community 16 - "Benchmark Aggregation & Versioning"
Cohesion: 0.16
Nodes (16): aggregate(), bench.py's 16 controls (board-state capture, artifact hashing, subprocess isolation, etc.), _isnum(), YOLO26 NMS-free head's ~0.1ms postprocess vs 1.2-1.6ms for NMS families, Orin NX not in a comparable operating state (clock/power-mode defect), Precision axis (FP32/FP16/INT8) never took effect in archived sweep, Median, min and max latency per (format, precision), excluding dead rows.      A, First installed version among candidate distribution names, or None.      Uses p (+8 more)

### Community 17 - "Dataset Season & Tag Mapping"
Cohesion: 0.15
Nodes (17): build_tag_stats(), image_tags(), stem -> [tag, ...] from data/tags.json, or {} when it has not been written., Where season/tag information came from, for report provenance., stem -> season, from the data/metadata.json manifest.      Preferred over the ra, stem -> season, from the Roboflow tags.      A stem tagged both summer and winte, stem -> capture season, from the ingest_log.csv sidecars under images/., stem -> capture season: the manifest first, then the tags, then the sidecars. (+9 more)

### Community 18 - "Benchmark Device & ONNX Providers"
Cohesion: 0.13
Nodes (15): board_slug(), data_for_split(), detect_board(), main(), mark_ineffective(), _max_temp(), onnx_providers(), Flag every row whose artifact is byte-identical to that format's FP32 export. (+7 more)

### Community 19 - "Benchmark Export Artifacts"
Cohesion: 0.14
Nodes (14): artifact_path(), clean_artifacts(), digest(), export_path(), export_table(), peak_rss_mb(), Benchmark exactly one (format, precision) pair and print one JSON row.      Runs, This process's high-water RSS in MB, or None off Linux.      Recorded per pass b (+6 more)

### Community 20 - "Benchmark Power Sampler & Quantization"
Cohesion: 0.17
Nodes (10): PowerSampler, precision_kwargs(), quantize_api(), End-to-end FPS, board watts and steady-state RSS for one exported artifact., Does this Ultralytics release take `quantize=`, or the legacy `half=`/`int8=`?, The benchmark()/predict() keyword arguments that select `bits`., Mean and peak board watts over a timed region, sampled in a thread.      Used on, This process's resident set right now, in MB, or None off Linux. (+2 more)

### Community 21 - "Benchmark Backend Device Support"
Cohesion: 0.18
Nodes (12): backend_device(), precision_supported(), quantize_format_sets(), Shuffle every valid (format, precision) pair over `--repeat` passes.      Return, {16: FP16_FORMATS, 8: INT8_FORMATS} on releases that have them, else None., Can this format receive this precision flag at all?      FP32 is always availabl, Can `benchmark()` run inference on this format on this machine at all?      A fo, The device to hand the worker for this format, which is not always --device. (+4 more)

### Community 22 - "Fold Composition & Class Counts"
Cohesion: 0.24
Nodes (11): class_counts(), Counter, {class_id: n_boxes} for a YOLO label file.      The per-class counterpart to lab, build_composition(), Machine-readable validation-fold composition from the assignment itself.      Th, (image, label) for a stem, inside whichever split dataset_prepare put it in., source_paths(), compose() (+3 more)

### Community 23 - "Benchmark Archiving"
Cohesion: 0.20
Nodes (10): _archive(), label(), model_md5(), Move an existing result out of the way instead of overwriting it.      The filen, md5 of the checkpoint, so a results file can be tied to exact weights., Markdown table body for a list of dicts., One JSON source of record and one Markdown report per board.      JSON carries e, INT8' / 'FP16' / 'FP32' from the integer the CLI takes. (+2 more)

### Community 24 - "Dataset Analysis Markdown Tables"
Cohesion: 0.20
Nodes (10): add_table_figures(), _markdown_table(), _md_escape(), _md_escape_plain(), Escape a cell value for Markdown, and map the unicode we actually emit.      A c, Neutralise the two characters that would break a pipe table., Write a pipe table beside the PNG/JSON, for the paper to be authored from., Render a table as PNG + companion JSON + a Markdown pipe table.      Three artef (+2 more)

### Community 25 - "Dataset Label File Parsing"
Cohesion: 0.20
Nodes (8): class_abbrev_map(), Instance, parse_label_file(), Image filename for a label stem, so issues can be traced back to Roboflow., One annotated object: a YOLO bounding box in normalized coordinates., Parse one YOLO label file into instances plus any per-row issues found.      Exa, Short axis/table labels: roundabout -> R, t_intersection -> T.      Class names, source_image_name()

### Community 26 - "YOLO26 Head Architecture Comparison"
Cohesion: 0.39
Nodes (8): one2many head (NMS-based), one2one head (NMS-free, Detect.end2end), Why one2one trails one2many (lower assignment density, detached features), yolo26l, yolo26m, yolo26n, yolo26s, yolo26x

### Community 27 - "Dataset Geography Stats"
Cohesion: 0.25
Nodes (8): build_geography_stats(), _normalise_overrides(), MONTAGE_FRAMES in either shape -> [((row, col), frame_ref), ...].      Accepts t, Fill the season grid: `n_rows` frames per column, one per (row, column).      Th, Cross-tabulate capture site and flight altitude against splits and classes., _select_montage_grid(), load_metadata(), Read data/metadata.json into {stem: record}, or {} when it is absent.      Absen

### Community 28 - "LOSO Paired Figure Concepts"
Cohesion: 0.38
Nodes (7): LOSO Paired Bar Chart (mAP50 vs mAP50-95, Pooled vs LOSO by Season), Leave-One-Season-Out (LOSO) Cross-Validation, mAP@50-95 Metric, mAP@50 Metric, Pooled Training (model trained including the target season), Seasonal Domain Shift Degrades Detector Generalization, Winter shows the largest pooled-to-LOSO performance drop (mAP50: 0.727 to 0.253; mAP50-95: 0.394 to 0.076), larger than summer (0.830->0.413; 0.491->0.210) or autumn (0.718->0.617; 0.370->0.289)

### Community 29 - "Benchmark Image Resolution"
Cohesion: 0.50
Nodes (4): Resolve a relative path against this script, not the cwd., A few real images from the yaml's scored split, for warmup and power.      Real, resolve(), sample_images()

### Community 30 - "Dataset Exemplar Scoring"
Cohesion: 0.50
Nodes (4): _clipped_edge_count(), _exemplar_score(), How well one frame shows `class_id`: the area of its clearest box.      Area alo, Number of frame edges an annotation touches within a 2% guard band.

## Ambiguous Edges - Review These
- `NCNN consistently reports higher mAP50-95 than PyTorch on same weights` → `YOLO26 one2one (NMS-free) head is under-supervised at this dataset size`  [AMBIGUOUS]
  bench/result/result.md · relation: semantically_similar_to
- `best.pt model checkpoint (md5 7dc03b7f...)` → `RoadSight Baseline Benchmark Report`  [AMBIGUOUS]
  bench/result/orin-nano.md · relation: conceptually_related_to

## Knowledge Gaps
- **42 isolated node(s):** `wandb_sync.sh script`, `YOLO26 NMS-free head's ~0.1ms postprocess vs 1.2-1.6ms for NMS families`, `Orin Nano Test-Split Data Config`, `Dietterich (1998) — Approximate Statistical Tests for Comparing Learning Algorithms`, `Training Code Python Dependencies` (+37 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **15 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `NCNN consistently reports higher mAP50-95 than PyTorch on same weights` and `YOLO26 one2one (NMS-free) head is under-supervised at this dataset size`?**
  _Edge tagged AMBIGUOUS (relation: semantically_similar_to) - confidence is low._
- **What is the exact relationship between `best.pt model checkpoint (md5 7dc03b7f...)` and `RoadSight Baseline Benchmark Report`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **Why does `_apply_style()` connect `LOSO Seasonal Validation` to `Dataset Analysis Figures`, `Dataset Analysis Report Generation`?**
  _High betweenness centrality (0.372) - this node is a cross-community bridge._
- **Why does `score()` connect `LOSO Seasonal Validation` to `Training Pipeline (Base + K-fold)`, `LOSO Training Pipeline`?**
  _High betweenness centrality (0.326) - this node is a cross-community bridge._
- **Why does `_release()` connect `Training Pipeline (Base + K-fold)` to `LOSO Training Pipeline`, `LOSO Seasonal Validation`?**
  _High betweenness centrality (0.215) - this node is a cross-community bridge._
- **What connects `Does this Ultralytics release take `quantize=`, or the legacy `half=`/`int8=`?`, `The benchmark()/predict() keyword arguments that select `bits`.`, `INT8' / 'FP16' / 'FP32' from the integer the CLI takes.` to the rest of the system?**
  _307 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Dataset Preparation Pipeline` be split into smaller, more focused modules?**
  _Cohesion score 0.05297297297297297 - nodes in this community are weakly interconnected._