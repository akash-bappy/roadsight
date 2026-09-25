# Graph Report - .  (2026-09-24)

## Corpus Check
- 62 files · ~167,772 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 787 nodes · 1349 edges · 54 communities (38 shown, 16 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 54 edges (avg confidence: 0.83)
- Token cost: 176,141 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Dataset Preparation (Roboflow)|Dataset Preparation (Roboflow)]]
- [[_COMMUNITY_K-Fold Split Construction|K-Fold Split Construction]]
- [[_COMMUNITY_K-Fold Training Runner|K-Fold Training Runner]]
- [[_COMMUNITY_K-Fold Statistical Analysis|K-Fold Statistical Analysis]]
- [[_COMMUNITY_LOSO Training Runner|LOSO Training Runner]]
- [[_COMMUNITY_Baseline Model-Zoo Report|Baseline Model-Zoo Report]]
- [[_COMMUNITY_Cross-Season Evaluation Figures|Cross-Season Evaluation Figures]]
- [[_COMMUNITY_Dataset Analysis Report|Dataset Analysis Report]]
- [[_COMMUNITY_Dataset Stats Figures|Dataset Stats Figures]]
- [[_COMMUNITY_Edge Benchmark Table Export|Edge Benchmark Table Export]]
- [[_COMMUNITY_Image Metadata & Telemetry|Image Metadata & Telemetry]]
- [[_COMMUNITY_K-Fold Validation Literature & Rationale|K-Fold Validation Literature & Rationale]]
- [[_COMMUNITY_Image Property Analysis|Image Property Analysis]]
- [[_COMMUNITY_Edge Benchmark Power Sampling|Edge Benchmark Power Sampling]]
- [[_COMMUNITY_Board Clock Pinning (JetsonPi)|Board Clock Pinning (Jetson/Pi)]]
- [[_COMMUNITY_Cross-Season Data Splitting|Cross-Season Data Splitting]]
- [[_COMMUNITY_SeasonTag Provenance Mapping|Season/Tag Provenance Mapping]]
- [[_COMMUNITY_Edge Benchmark Protocol & Citations|Edge Benchmark Protocol & Citations]]
- [[_COMMUNITY_K-Fold Recipe & Nadeau-Bengio Correction|K-Fold Recipe & Nadeau-Bengio Correction]]
- [[_COMMUNITY_Benchmark Sweep Defects & Fixes|Benchmark Sweep Defects & Fixes]]
- [[_COMMUNITY_Edge Benchmark Board Reports|Edge Benchmark Board Reports]]
- [[_COMMUNITY_Training Workflow Overview (README)|Training Workflow Overview (README)]]
- [[_COMMUNITY_Baseline Sweep Readiness & Selection Docs|Baseline Sweep Readiness & Selection Docs]]
- [[_COMMUNITY_LOSO Results & Figures|LOSO Results & Figures]]
- [[_COMMUNITY_Benchmark Harness Acceptance Criteria|Benchmark Harness Acceptance Criteria]]
- [[_COMMUNITY_Markdown Table Rendering|Markdown Table Rendering]]
- [[_COMMUNITY_YOLO Label Parsing|YOLO Label Parsing]]
- [[_COMMUNITY_CPU Usage Sampling|CPU Usage Sampling]]
- [[_COMMUNITY_Season Montage & Geography Stats|Season Montage & Geography Stats]]
- [[_COMMUNITY_Board State Shell Commands|Board State Shell Commands]]
- [[_COMMUNITY_LOSO Seasonal Domain-Shift Findings|LOSO Seasonal Domain-Shift Findings]]
- [[_COMMUNITY_Dataset Split Fingerprinting|Dataset Split Fingerprinting]]
- [[_COMMUNITY_Board Idle-Load Gate|Board Idle-Load Gate]]
- [[_COMMUNITY_Baseline Benchmark Report Metrics|Baseline Benchmark Report Metrics]]
- [[_COMMUNITY_Latency Percentile Statistics|Latency Percentile Statistics]]
- [[_COMMUNITY_Benchmark Run SignaturePrecision Kwargs|Benchmark Run Signature/Precision Kwargs]]
- [[_COMMUNITY_Annotation Frame Quality Scoring|Annotation Frame Quality Scoring]]
- [[_COMMUNITY_YOLO26 MuSGDProgLoss Notes|YOLO26 MuSGD/ProgLoss Notes]]
- [[_COMMUNITY_RT-DETR-x Training Divergence|RT-DETR-x Training Divergence]]
- [[_COMMUNITY_ONNX Runtime CUDA Provider Check|ONNX Runtime CUDA Provider Check]]
- [[_COMMUNITY_Benchmark Device Pairing|Benchmark Device Pairing]]
- [[_COMMUNITY_W&B Sync Script|W&B Sync Script]]
- [[_COMMUNITY_RT-DETR-l Checkpoint|RT-DETR-l Checkpoint]]
- [[_COMMUNITY_YOLO11l Checkpoint|YOLO11l Checkpoint]]
- [[_COMMUNITY_YOLO11m Checkpoint|YOLO11m Checkpoint]]
- [[_COMMUNITY_YOLO11n Checkpoint|YOLO11n Checkpoint]]
- [[_COMMUNITY_YOLO11s Checkpoint|YOLO11s Checkpoint]]
- [[_COMMUNITY_YOLO11x Checkpoint|YOLO11x Checkpoint]]
- [[_COMMUNITY_YOLOv8l Checkpoint|YOLOv8l Checkpoint]]
- [[_COMMUNITY_YOLOv8m Checkpoint|YOLOv8m Checkpoint]]
- [[_COMMUNITY_YOLOv8n Checkpoint|YOLOv8n Checkpoint]]
- [[_COMMUNITY_YOLOv8s Checkpoint|YOLOv8s Checkpoint]]
- [[_COMMUNITY_YOLOv8x Checkpoint|YOLOv8x Checkpoint]]
- [[_COMMUNITY_Training Code Python Dependencies|Training Code Python Dependencies]]

## God Nodes (most connected - your core abstractions)
1. `main()` - 26 edges
2. `main()` - 22 edges
3. `build_report()` - 22 edges
4. `generate_figures()` - 20 edges
5. `add_sample_montage()` - 14 edges
6. `class_counts()` - 14 edges
7. `class_name()` - 13 edges
8. `main()` - 13 edges
9. `RoadSight training configuration (train.yaml)` - 13 edges
10. `main()` - 12 edges

## Surprising Connections (you probably didn't know these)
- `LOSO caveats: three folds, unequal pools, season-campaign confound` --semantically_similar_to--> `The 2026-08-24 sweep, withdrawn`  [INFERRED] [semantically similar]
  loso/loso.yaml → bench/result/README.md
- `LOSO rho computation (mean 0.611, per-fold n_heldout/n_train)` --semantically_similar_to--> `Nadeau-Bengio overlap correction (rho=0.25)`  [INFERRED] [semantically similar]
  loso/loso.yaml → kfold/kfold.yaml
- `Selection bias of best-of-N on a noisy k-fold objective (sigma_K*sqrt(2lnN))` --semantically_similar_to--> `Nadeau-Bengio overlap correction (1/K + rho) for correlated fold scores`  [INFERRED] [semantically similar]
  roihu/optuna_search.md → kfold/cv_protocol_report.md
- `yolo26n — deployed model variant` --conceptually_related_to--> `best.pt baseline-recipe checkpoint (md5 7dc03b7f...)`  [INFERRED]
  train/train.yaml → bench/bench.md
- `LOSO recipe resolved from train.yaml (tuning-leak removed)` --semantically_similar_to--> `Recipe resolved from train.yaml, never copied`  [INFERRED] [semantically similar]
  loso/loso.yaml → kfold/kfold.yaml

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Nadeau-Bengio corrected CI applied across the k-fold outputs** — kfold_cv_protocol_report_nadeau_bengio_correction, kfold_kfold, result_kfold_results, rtdetr_l_kfold_results, kfold_readme_one_arm_kfold_design [EXTRACTED 1.00]
- **YOLO26 one2many vs one2one Head Comparison** — baseline_baseline_report_yolo26n, baseline_baseline_report_yolo26s, baseline_baseline_report_yolo26m, baseline_baseline_report_yolo26l, baseline_baseline_report_yolo26x, baseline_baseline_report_one2many_head, baseline_baseline_report_one2one_head [EXTRACTED 1.00]
- **YOLO26 one2many vs one2one head trade-off across sweep, selection and k-fold docs** — train_train_baseline_one2one_undersupervision, baseline_baseline_report_head_comparison, result_model_selection_yolo26n_decision, baseline_frontier_model_finetuning_report_decision, result_kfold_results [EXTRACTED 1.00]
- **LOSO benchmark figure jointly comparing pooled vs LOSO training across seasons on two mAP metrics** — result_loso_fig_loso_paired_loso_evaluation, result_loso_fig_loso_paired_pooled_training, result_loso_fig_loso_paired_map50_metric, result_loso_fig_loso_paired_map50_95_metric, result_loso_fig_loso_paired_winter_generalization_gap [EXTRACTED 1.00]
- **Cross-season mAP50-95 comparison across plain/matched/val evaluation variants** — result_loso_fig_loso_variants_plain_variant, result_loso_fig_loso_variants_matched_variant, result_loso_fig_loso_variants_val_variant, result_loso_fig_loso_variants_map50_95_metric [EXTRACTED 0.90]
- **Validation pipeline: baseline benchmark -> k-fold -> LOSO -> edge benchmark** — baseline_baseline_readiness_sweep_config, kfold_kfold_config, loso_loso_config, bench_bench_procedure [EXTRACTED 1.00]
- **Three-board edge benchmark comparison sharing one checkpoint and dataset** — result_orin_nano_report, result_orin_nx_report, result_raspberry_pi_5_report, bench_bench_baseline_checkpoint [EXTRACTED 1.00]
- **Literature basis forming the benchmark's methodological grounding** — bench_research_mlperf_inference, bench_research_hoefler_belli, bench_research_benoit_cattin_thermal, bench_research_mlperf_tiny, bench_research_deepedgebench, bench_research_suchy_turcanik [EXTRACTED 1.00]

## Communities (54 total, 16 thin omitted)

### Community 0 - "Dataset Preparation (Roboflow)"
Cohesion: 0.05
Nodes (74): backfill_images(), build_image_index(), build_label_index(), build_roboflow_label_index(), copy_sample(), download_from_roboflow(), download_roboflow_export(), fetch_project_images() (+66 more)

### Community 1 - "K-Fold Split Construction"
Cohesion: 0.06
Nodes (63): _deviation_delta(), Rise in sum((placed - wanted)^2 / wanted) from adding `profile` to a split., class_counts(), Counter, {class_id: n_boxes} for a YOLO label file.      The per-class counterpart to lab, assign_folds(), build_composition(), build_groups() (+55 more)

### Community 2 - "K-Fold Training Runner"
Cohesion: 0.06
Nodes (47): discover_folds(), eval_fold(), load_config(), log_aggregate_to_wandb(), main(), Train the BASELINE recipe on every K-fold. Config in kfold.yaml, stats in kfold_, A stage config with directories resolved against CODEBASE rather than the cwd., Resolve the baseline training arguments out of train.yaml, exactly as train.py d (+39 more)

### Community 3 - "K-Fold Statistical Analysis"
Cohesion: 0.08
Nodes (45): aggregate(), analyse(), _batch_actual(), _betainc(), _bootstrap_ci(), _by_fold_first(), _ci(), compare_arms() (+37 more)

### Community 4 - "LOSO Training Runner"
Cohesion: 0.07
Nodes (41): aggregate(), discover_folds(), _domain_confounds(), eval_fold(), fold_facts(), load_config(), _load_reports(), _log_row() (+33 more)

### Community 5 - "Baseline Model-Zoo Report"
Cohesion: 0.08
Nodes (38): _batch_actual(), caveats(), _fmt3(), load(), load_yolo26_heads(), main(), models(), one2many head (NMS-based) (+30 more)

### Community 6 - "Cross-Season Evaluation Figures"
Cohesion: 0.08
Nodes (38): _apply_style(), figure_paired(), figure_variants(), The headline: seen-season versus unseen-season, on identical images.      Paired, Every measured set per season, so the headline is read next to its qualifiers., aggregate(), _bar_labels(), cell_facts() (+30 more)

### Community 7 - "Dataset Analysis Report"
Cohesion: 0.08
Nodes (31): _clear_legend(), _clustered_median_interval(), _ecdf(), _esc(), generate_html_report(), generate_markdown_report(), _img_data_uri(), load_classes_from_yaml() (+23 more)

### Community 8 - "Dataset Stats Figures"
Cohesion: 0.15
Nodes (28): add_altitude_scale(), add_center_prior_by_class(), add_class_cooccurrence_by_season(), add_instances_per_frame(), add_sample_montage(), add_scale_by_class_season(), add_scale_ecdf(), class_abbrev_legend() (+20 more)

### Community 9 - "Edge Benchmark Table Export"
Cohesion: 0.08
Nodes (27): backend_device(), board_slug(), data_for_split(), export_table(), find_power_rails(), flatten(), label(), load_frames() (+19 more)

### Community 10 - "Image Metadata & Telemetry"
Cohesion: 0.15
Nodes (23): alt_band(), _attr(), _cached_telemetry(), _captured_at(), haversine_m(), image_records(), image_telemetry(), ingest_log_index() (+15 more)

### Community 11 - "K-Fold Validation Literature & Rationale"
Cohesion: 0.15
Nodes (21): Bouckaert & Frank (2004) — Evaluating Replicability of Significance Tests, Dietterich (1998) — Approximate Statistical Tests for Comparing Learning Algorithms, Nadeau & Bengio (2003) — Inference for the Generalization Error, Roberts et al. (2017) — Cross-validation strategies for structured data, Ultralytics K-Fold Cross Validation guide, Protocol comparison vs Ultralytics k-fold guide (cv_protocol_report.md), Nadeau-Bengio overlap correction (1/K + rho) for correlated fold scores, K-fold cross-validation baseline arm (kfold/README.md) (+13 more)

### Community 12 - "Image Property Analysis"
Cohesion: 0.13
Nodes (18): analyze_image_properties(), _aspect_label(), _band_share(), build_report(), calc_stats(), _labelled_frames(), list_images(), list_labels() (+10 more)

### Community 13 - "Edge Benchmark Power Sampling"
Cohesion: 0.12
Nodes (15): cooldown(), hottest_c(), main_rail(), measure_latency(), PowerSampler, One pass over the frames: end-to-end ms per frame, plus the components.      Wal, Warm up, then `repeats` independent timed passes with power sampled.      The pa, The hottest thermal zone in degrees C, or None if the board exposes none.      T (+7 more)

### Community 14 - "Board Clock Pinning (Jetson/Pi)"
Cohesion: 0.18
Nodes (17): clock_lock(), clock_summary(), ensure_clocks(), gpu_devfreq(), is_jetson(), is_pi(), pin_clocks(), pin_cpu() (+9 more)

### Community 15 - "Cross-Season Data Splitting"
Cohesion: 0.17
Nodes (17): compose(), group_cells(), load_rows(), main(), parse_args(), Namespace, Path, Per-season slices of the existing val and test splits, for cross-season evaluati (+9 more)

### Community 16 - "Season/Tag Provenance Mapping"
Cohesion: 0.15
Nodes (17): build_tag_stats(), image_tags(), stem -> [tag, ...] from data/tags.json, or {} when it has not been written., Where season/tag information came from, for report provenance., stem -> season, from the data/metadata.json manifest.      Preferred over the ra, stem -> season, from the Roboflow tags.      A stem tagged both summer and winte, stem -> capture season, from the ingest_log.csv sidecars under images/., stem -> capture season: the manifest first, then the tags, then the sidecars. (+9 more)

### Community 17 - "Edge Benchmark Protocol & Citations"
Cohesion: 0.17
Nodes (16): Benoit-Cattin, Velasco-Montero & Fernández-Berni 2020, Thermal Throttling on CPU Edge Devices, DeepEdgeBench (Baller, Jindal, Chadha & Gerndt, IC2E 2021), End-to-end latency definition (e2e_ms), Tail latency definition (e2e_p90, MLPerf SingleStream convention), Between-pass dispersion definition (e2e_sd), Energy definition (mJ/frame, module-rail figure), Hoefler & Belli, Scientific Benchmarking of Parallel Computing Systems (SC'15), MLPerf Inference (Reddi et al., ISCA 2020, arXiv:1911.02549) (+8 more)

### Community 18 - "K-Fold Recipe & Nadeau-Bengio Correction"
Cohesion: 0.15
Nodes (16): Percentile bootstrap interval on fold mean, K-fold cross-validation config of the baseline recipe, Nadeau-Bengio overlap correction (rho=0.25), Nadeau & Bengio 2003, Inference for the Generalization Error, Paired within-fold contrasts (head, split), Recipe resolved from train.yaml, never copied, Single-split noise floor context (0.032 mAP50-95), LOSO recipe resolved from train.yaml (tuning-leak removed) (+8 more)

### Community 19 - "Benchmark Sweep Defects & Fixes"
Cohesion: 0.14
Nodes (15): train.py W&B/MLflow callback bug fix (commit 0f2b012), Benchmarking workflow (on-target-board), --require-power-mode flag preventing mis-configured sweeps, Pi 5 requirements matching Orin NX stack environment, Pi 5 earlier Ultralytics 8.4.145 environment requirements, Control measurement on training-box RTX 2080 Ti, Precision-on-CPU-formats caveat, Orin NX not in comparable operating state defect (+7 more)

### Community 20 - "Edge Benchmark Board Reports"
Cohesion: 0.27
Nodes (12): best.pt baseline-recipe checkpoint (md5 7dc03b7f...), Pooled baseline checkpoint as paired control, OpenVINO INT8 latency regression on Orin Nano (352 ms), Edge benchmark report: NVIDIA Jetson Orin Nano, TensorRT FP16 best-latency row on Orin Nano (86.18 fps_e2e), OpenVINO INT8 latency regression on Orin NX (238.7 ms), Edge benchmark report: NVIDIA Jetson Orin NX, TensorRT FP16 best-latency row on Orin NX (98.09 fps_e2e) (+4 more)

### Community 21 - "Training Workflow Overview (README)"
Cohesion: 0.18
Nodes (12): Baseline training workflow (train/train.py), Cross-season validation workflow (season_val.py), K-fold cross-validation workflow, Licensing: code AGPL-3.0, dataset CC BY 4.0, LOSO validation workflow, RoadSight training code readme, Hyperparameter tuning workflow (tune_wandb.py, W&B sweeps), Capture-site out-of-scope decision for LOSO (+4 more)

### Community 22 - "Baseline Sweep Readiness & Selection Docs"
Cohesion: 0.18
Nodes (11): baseline_report.md (referenced), Cost estimate for full 17-run sweep (3-6 hours), model_selection.md (model selection decision doc, referenced), model_zoo_table.py (referenced, uncommitted deletion), Baseline benchmark readiness assessment (2026-09-04), Configured 17-run baseline sweep (yolo26/yolo11/yolov8/rtdetr), Validation pipeline chain: baseline benchmark -> k-fold -> LOSO -> edge benchmark, Edge benchmark procedure (+3 more)

### Community 23 - "LOSO Results & Figures"
Cohesion: 0.22
Nodes (11): Cross-season evaluation configuration (season.yaml), Pooled all-season checkpoint evaluated per-season (not LOSO), Figure: pooled vs LOSO mAP50/mAP50-95 by season (bar chart), Figure: plain vs matched vs val mAP50-95 by season (bar chart), Leave-One-Season-Out (LOSO) Evaluation, mAP50-95 Metric, Matched Variant (distribution-matched LOSO holdout), Plain Variant (LOSO holdout, unadjusted) (+3 more)

### Community 24 - "Benchmark Harness Acceptance Criteria"
Cohesion: 0.20
Nodes (10): bench.py benchmark harness, Board setup protocol (clock pinning, quiet board, idle-load gate), Reading the mAP column: two NMS paths caveat, Checks before quoting a benchmark report (bench.md §5.1), Per-board report output: .json/.md/.log, Sweep resume via result/<board>.partial.jsonl signature, Limitations to state in the paper, Resolved: cross-board mAP discrepancy was an NMS-path confound (+2 more)

### Community 25 - "Markdown Table Rendering"
Cohesion: 0.20
Nodes (10): add_table_figures(), _markdown_table(), _md_escape(), _md_escape_plain(), Escape a cell value for Markdown, and map the unicode we actually emit.      A c, Neutralise the two characters that would break a pipe table., Write a pipe table beside the PNG/JSON, for the paper to be authored from., Render a table as PNG + companion JSON + a Markdown pipe table.      Three artef (+2 more)

### Community 26 - "YOLO Label Parsing"
Cohesion: 0.20
Nodes (8): class_abbrev_map(), Instance, parse_label_file(), Image filename for a label stem, so issues can be traced back to Roboflow., One annotated object: a YOLO bounding box in normalized coordinates., Parse one YOLO label file into instances plus any per-row issues found.      Exa, Short axis/table labels: roundabout -> R, t_intersection -> T.      Class names, source_image_name()

### Community 27 - "CPU Usage Sampling"
Cohesion: 0.28
Nodes (6): cpu_times(), CpuWitness, (total, idle) jiffies across all cores, from /proc/stat., This process's own user+system jiffies, including reaped children., How busy the board was, and how much of that was somebody else.      `foreign_pc, self_cpu_jiffies()

### Community 28 - "Season Montage & Geography Stats"
Cohesion: 0.25
Nodes (8): build_geography_stats(), _normalise_overrides(), MONTAGE_FRAMES in either shape -> [((row, col), frame_ref), ...].      Accepts t, Fill the season grid: `n_rows` frames per column, one per (row, column).      Th, Cross-tabulate capture site and flight altitude against splits and classes., _select_montage_grid(), load_metadata(), Read data/metadata.json into {stem: record}, or {} when it is absent.      Absen

### Community 29 - "Board State Shell Commands"
Cohesion: 0.29
Nodes (6): board_name(), device_state(), Command stdout, or '' if it is missing, fails or hangs., Power mode, clocks and temperatures. Read before and after, so a long sweep, read(), sh()

### Community 30 - "LOSO Seasonal Domain-Shift Findings"
Cohesion: 0.38
Nodes (7): LOSO Paired Bar Chart (mAP50 vs mAP50-95, Pooled vs LOSO by Season), Leave-One-Season-Out (LOSO) Cross-Validation, mAP@50-95 Metric, mAP@50 Metric, Pooled Training (model trained including the target season), Seasonal Domain Shift Degrades Detector Generalization, Winter shows the largest pooled-to-LOSO performance drop (mAP50: 0.727 to 0.253; mAP50-95: 0.394 to 0.076), larger than summer (0.830->0.413; 0.491->0.210) or autumn (0.718->0.617; 0.370->0.289)

### Community 31 - "Dataset Split Fingerprinting"
Cohesion: 0.33
Nodes (6): dataset_fingerprint(), The image directory a yaml's `split` key resolves to.      Resolved the way Ultr, Sorted image paths for a split; `limit` takes an evenly spread subset.      Even, A digest of the images and labels a split actually contains.      signature() ha, split_dir(), split_images()

### Community 32 - "Board Idle-Load Gate"
Cohesion: 0.33
Nodes (6): ensure_quiet(), idle_load(), proc_cpu(), {pid: (name, jiffies)} for every process, sampled from /proc., Board-wide CPU use over a short window, plus who is responsible.      Per-proces, Refuse to time a board that something else is already using.

### Community 33 - "Baseline Benchmark Report Metrics"
Cohesion: 0.40
Nodes (5): RoadSight Baseline Benchmark Report, run/recipe/*/eval.json (source data), baseline_report.py (report generator), Inference (ms) metric (per-model architecture latency), mAP50 / mAP50-95 metrics

### Community 34 - "Latency Percentile Statistics"
Cohesion: 0.50
Nodes (4): percentile(), Linear-interpolated percentile of an unsorted list.      Written out rather than, mean / sd / min / p50 / p90 / p95 / max, all in the input's units., stats()

### Community 35 - "Benchmark Run Signature/Precision Kwargs"
Cohesion: 0.50
Nodes (4): precision_kwargs(), What makes two runs the same experiment.      A partial file that does not match, The benchmark() keyword that selects `bits`, on either API generation., signature()

### Community 36 - "Annotation Frame Quality Scoring"
Cohesion: 0.50
Nodes (4): _clipped_edge_count(), _exemplar_score(), How well one frame shows `class_id`: the area of its clearest box.      Area alo, Number of frame edges an annotation touches within a 2% guard band.

### Community 37 - "YOLO26 MuSGD/ProgLoss Notes"
Cohesion: 0.50
Nodes (4): optimizer: MuSGD for yolo26 — learning-rate side effects, ProgLoss ramp retargeting tested and rejected (2026-08-21), YOLO26 family (MuSGD optimizer, ProgLoss ramp), yolo26n — deployed model variant

## Knowledge Gaps
- **54 isolated node(s):** `wandb_sync.sh script`, `Raspberry Pi 5 Test-Split Data Config`, `One-arm k-fold design (K checkpoints scored on one common held-out test set)`, `Site-grouped, stratified fold splitting to prevent near-duplicate leakage`, `Dietterich (1998) — Approximate Statistical Tests for Comparing Learning Algorithms` (+49 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **16 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `_apply_style()` connect `Cross-Season Evaluation Figures` to `Dataset Stats Figures`, `Dataset Analysis Report`?**
  _High betweenness centrality (0.296) - this node is a cross-community bridge._
- **Why does `score()` connect `LOSO Training Runner` to `K-Fold Training Runner`, `Cross-Season Evaluation Figures`?**
  _High betweenness centrality (0.253) - this node is a cross-community bridge._
- **Why does `K-fold cross-validation baseline arm (kfold/README.md)` connect `K-Fold Validation Literature & Rationale` to `K-Fold Training Runner`, `Baseline Model-Zoo Report`?**
  _High betweenness centrality (0.240) - this node is a cross-community bridge._
- **What connects `Ultralytics colours its output; the value regexes need it plain.`, `Command stdout, or '' if it is missing, fails or hangs.`, `Versions of everything that can move a latency number.` to the rest of the system?**
  _330 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Dataset Preparation (Roboflow)` be split into smaller, more focused modules?**
  _Cohesion score 0.051929824561403506 - nodes in this community are weakly interconnected._
- **Should `K-Fold Split Construction` be split into smaller, more focused modules?**
  _Cohesion score 0.055288461538461536 - nodes in this community are weakly interconnected._
- **Should `K-Fold Training Runner` be split into smaller, more focused modules?**
  _Cohesion score 0.06292517006802721 - nodes in this community are weakly interconnected._