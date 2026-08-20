# Graph Report - /media/ubuntu/ssd/github/roadsight/codebase  (2026-08-20)

## Corpus Check
- 15 files · ~0 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 450 nodes · 807 edges · 20 communities
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 21 edges (avg confidence: 0.83)
- Token cost: 70,000 input · 8,895 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Roboflow Dataset Ingestion|Roboflow Dataset Ingestion]]
- [[_COMMUNITY_Baseline Training Diagnostics|Baseline Training Diagnostics]]
- [[_COMMUNITY_K-Fold Split Generation|K-Fold Split Generation]]
- [[_COMMUNITY_Project Setup & HPO Theory|Project Setup & HPO Theory]]
- [[_COMMUNITY_Image GPS Telemetry|Image GPS Telemetry]]
- [[_COMMUNITY_Training Results Summary|Training Results Summary]]
- [[_COMMUNITY_Dataset Analysis Figures|Dataset Analysis Figures]]
- [[_COMMUNITY_Overview Figure Rendering|Overview Figure Rendering]]
- [[_COMMUNITY_Analysis Report Generation|Analysis Report Generation]]
- [[_COMMUNITY_Image Property Analysis|Image Property Analysis]]
- [[_COMMUNITY_Candidate Figure Generation|Candidate Figure Generation]]
- [[_COMMUNITY_Season & Tag Statistics|Season & Tag Statistics]]
- [[_COMMUNITY_Training Run Logging|Training Run Logging]]
- [[_COMMUNITY_Sample Montage & Geography|Sample Montage & Geography]]
- [[_COMMUNITY_Dataset Class Taxonomy|Dataset Class Taxonomy]]
- [[_COMMUNITY_Altitude vs Scale Analysis|Altitude vs Scale Analysis]]
- [[_COMMUNITY_Class Co-occurrence Analysis|Class Co-occurrence Analysis]]
- [[_COMMUNITY_Markdown Report Generation|Markdown Report Generation]]
- [[_COMMUNITY_Hyperparameter Tuner|Hyperparameter Tuner]]
- [[_COMMUNITY_Exemplar Scoring|Exemplar Scoring]]

## God Nodes (most connected - your core abstractions)
1. `main()` - 26 edges
2. `build_report()` - 22 edges
3. `generate_figures()` - 20 edges
4. `add_sample_montage()` - 15 edges
5. `tune.yaml — YOLO26 Tuning Configuration` - 15 edges
6. `class_name()` - 13 edges
7. `_save()` - 11 edges
8. `add_altitude_scale()` - 11 edges
9. `add_scale_ecdf()` - 11 edges
10. `download_roboflow_export()` - 11 edges

## Surprising Connections (you probably didn't know these)
- `add_altitude_scale()` --calls--> `load_metadata()`  [INFERRED]
  codebase/dataset_analysis.py → codebase/image_metadata.py
- `season_map_from_metadata()` --calls--> `load_metadata()`  [INFERRED]
  codebase/dataset_analysis.py → codebase/image_metadata.py
- `stratified_split()` --calls--> `class_counts()`  [INFERRED]
  codebase/dataset_prepare.py → codebase/image_metadata.py
- `main()` --calls--> `cluster_locations()`  [INFERRED]
  codebase/dataset_prepare.py → codebase/image_metadata.py
- `main()` --calls--> `resolve_telemetry()`  [INFERRED]
  codebase/dataset_prepare.py → codebase/image_metadata.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Ultralytics Tuner Genetic Algorithm Mechanism and Its Citations** — codebase_tune_search_space, codebase_tune_eshelman1993, codebase_tune_beyer_schwefel2002, codebase_tune_beyer1995, codebase_tune_fitness_map5095, codebase_tune_int_param_snapping [EXTRACTED 1.00]
- **NMS-Free One2One/One2Many Training Mechanism** — codebase_train_baseline_one2one_head, codebase_train_baseline_one2many_head, codebase_train_baseline_e2edetectloss, codebase_train_baseline_detect_forward, codebase_train_baseline_recall_deficit_finding [INFERRED 0.85]
- **Optimizer Selection and MuSGD Correction Flow** — codebase_train_baseline_yolo26, codebase_train_baseline_basetrainer_build_optimizer, codebase_train_baseline_musgd_optimizer, codebase_train_baseline_adamw_optimizer, codebase_train_baseline_cv3_regex [INFERRED 0.80]
- **RT-DETR Resolution Mismatch and Correction Flow** — codebase_train_baseline_rt_detr, codebase_train_baseline_rtdetrdataset_build_transforms, codebase_train_baseline_v8_transforms, codebase_train_baseline_overrides_rtdetr, codebase_train_baseline_rtdetr_1280px_issue [INFERRED 0.85]

## Communities (20 total, 0 thin omitted)

### Community 0 - "Roboflow Dataset Ingestion"
Cohesion: 0.06
Nodes (69): backfill_images(), build_image_index(), build_label_index(), build_roboflow_label_index(), copy_sample(), _deviation_delta(), download_from_roboflow(), download_roboflow_export() (+61 more)

### Community 1 - "Baseline Training Diagnostics"
Cohesion: 0.06
Nodes (45): AdamW Optimizer, Baseline Training Protocol, BaseTrainer.build_optimizer, batch_actual Logging Correction, BboxLoss, Capacity Does Not Help Finding, close_mosaic Setting, close_mosaic Hurts RoadSight (Large-Object Rationale) (+37 more)

### Community 2 - "K-Fold Split Generation"
Cohesion: 0.10
Nodes (32): class_counts(), Counter, {class_id: n_boxes} for a YOLO label file.      The per-class counterpart to lab, assign_folds(), build_composition(), build_groups(), link(), load_rows() (+24 more)

### Community 3 - "Project Setup & HPO Theory"
Cohesion: 0.06
Nodes (33): Baseline Training Workflow, Dataset YAML Path Contract, Hardcoded Absolute Path Portability Issue, K-Fold Train then Merge Workflow, RoadSight Training Code Guide, tune_wandb.py Sweep Runner, ultralytics dependency, wandb>=0.28.1 dependency (+25 more)

### Community 4 - "Image GPS Telemetry"
Cohesion: 0.12
Nodes (29): alt_band(), _attr(), _cached_telemetry(), _captured_at(), cluster_locations(), haversine_m(), image_records(), image_telemetry() (+21 more)

### Community 5 - "Training Results Summary"
Cohesion: 0.12
Nodes (27): baseline_table(), best_run_per_model(), collect_runs(), _current_classes(), _epoch_record(), _fitness(), load_summary(), main() (+19 more)

### Community 6 - "Dataset Analysis Figures"
Cohesion: 0.11
Nodes (27): add_center_prior_by_class(), add_instances_per_frame(), add_scale_by_class_season(), add_scale_ecdf(), _apply_style(), class_color(), class_short_label(), _clear_legend() (+19 more)

### Community 7 - "Overview Figure Rendering"
Cohesion: 0.19
Nodes (22): arrow(), body_lines(), build_scene(), check_fits(), _chrome(), esc(), est_width(), export_pdf() (+14 more)

### Community 8 - "Analysis Report Generation"
Cohesion: 0.14
Nodes (20): add_table_figures(), _esc(), generate_html_report(), _img_data_uri(), _latex_table(), load_classes_from_yaml(), main(), Write the full annotation-issue list as CSV.      The summary in dataset_analysi (+12 more)

### Community 9 - "Image Property Analysis"
Cohesion: 0.13
Nodes (18): analyze_image_properties(), _aspect_label(), _band_share(), build_report(), calc_stats(), list_images(), list_labels(), _mode_color_space() (+10 more)

### Community 10 - "Candidate Figure Generation"
Cohesion: 0.26
Nodes (19): add_status_banner(), altitude_scale(), apply_style(), clustered_median_interval(), cross_season_transfer(), deployment_pareto(), is_measured(), load_altitude_boxes() (+11 more)

### Community 11 - "Season & Tag Statistics"
Cohesion: 0.15
Nodes (17): build_tag_stats(), image_tags(), stem -> [tag, ...] from data/tags.json, or {} when it has not been written., Where season/tag information came from, for report provenance., stem -> season, from the data/metadata.json manifest.      Preferred over the ra, stem -> season, from the Roboflow tags.      A stem tagged both summer and winte, stem -> capture season, from the ingest_log.csv sidecars under images/., stem -> capture season: the manifest first, then the tags, then the sidecars. (+9 more)

### Community 12 - "Training Run Logging"
Cohesion: 0.15
Nodes (16): _is_oom(), _log_config(), _log_finals(), _log_one2many(), _log_per_class(), Re-validate an end-to-end model through its one2many head, for the NMS-free abla, Drop whatever the last attempt left on the GPU so a retry starts from a clean al, True for CUDA memory exhaustion, however torch or a CUDA library chose to surfac (+8 more)

### Community 13 - "Sample Montage & Geography"
Cohesion: 0.17
Nodes (15): add_sample_montage(), build_geography_stats(), class_name(), _labelled_frames(), _load_display(), _normalise_overrides(), Load an image as a 0-1 float array for display, preserving colour.      RGB is k, Every frame that carries at least one box, with its season and class mix.      R (+7 more)

### Community 14 - "Dataset Class Taxonomy"
Cohesion: 0.19
Nodes (14): Per-Class Structure Finding, roundabout Class, t_intersection Class, x_intersection Class, 3-Class Junction Taxonomy, data.yaml (Dataset Config), RoadSight Dataset (Roboflow), Roboflow Project Metadata (polesight/roadsight v8) (+6 more)

### Community 15 - "Altitude vs Scale Analysis"
Cohesion: 0.22
Nodes (8): add_altitude_scale(), _clustered_median_interval(), Instance, parse_label_file(), Median and 95% interval from an image-cluster bootstrap.      Boxes in one image, Figure 3(c): flight altitude against apparent bounding-box scale.      The compa, One annotated object: a YOLO bounding box in normalized coordinates., Parse one YOLO label file into instances plus any per-row issues found.      Exa

### Community 16 - "Class Co-occurrence Analysis"
Cohesion: 0.29
Nodes (8): add_class_cooccurrence_by_season(), class_abbrev_legend(), class_abbrev_map(), Every number the three retired combination figures carried, unplotted.      The, Plot exact frame-level class sets overall and within each season.      Rows reta, Short axis/table labels: roundabout -> R, t_intersection -> T.      Class names, `R = roundabout, T = t_intersection, X = x_intersection`., _venn_statistics()

### Community 17 - "Markdown Report Generation"
Cohesion: 0.29
Nodes (7): generate_markdown_report(), _md_table(), _paper_rel(), Render a GitHub-flavoured Markdown table., Path relative to the paper repo root — what \\includegraphics needs., Write the whole analysis as Markdown, with relative paths to every artefact., _stat_row()

### Community 18 - "Hyperparameter Tuner"
Cohesion: 0.33
Nodes (3): ConfigTuner, Tuner that snaps declared hyperparameters to integers.      Ultralytics' Tuner i, Tuner

### Community 19 - "Exemplar Scoring"
Cohesion: 0.50
Nodes (4): _clipped_edge_count(), _exemplar_score(), How well one frame shows `class_id`: the area of its clearest box.      Area alo, Number of frame edges an annotation touches within a 2% guard band.

## Knowledge Gaps
- **31 isolated node(s):** `wandb>=0.28.1 dependency`, `Full Search Space (opt-in, 24 genes)`, `Eshelman & Schaffer 1993, BLX-alpha Crossover`, `Beyer & Schwefel 2002, Evolution Strategies`, `Beyer 1995, Self-Adaptation Step-Size Theory` (+26 more)
  These have ≤1 connection - possible missing edges or undocumented components.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `load_metadata()` connect `Sample Montage & Geography` to `Season & Tag Statistics`, `Image GPS Telemetry`, `Altitude vs Scale Analysis`?**
  _High betweenness centrality (0.203) - this node is a cross-community bridge._
- **Why does `main()` connect `Roboflow Dataset Ingestion` to `Image GPS Telemetry`?**
  _High betweenness centrality (0.114) - this node is a cross-community bridge._
- **Why does `class_counts()` connect `K-Fold Split Generation` to `Roboflow Dataset Ingestion`, `Image GPS Telemetry`?**
  _High betweenness centrality (0.101) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `main()` (e.g. with `cluster_locations()` and `resolve_telemetry()`) actually correct?**
  _`main()` has 4 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Load class names from data.yaml.`, `Compact row key for a single-column montage (R, T, X, ...).`, `Image filename for a label stem, so issues can be traced back to Roboflow.` to the rest of the system?**
  _176 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Roboflow Dataset Ingestion` be split into smaller, more focused modules?**
  _Cohesion score 0.056338028169014086 - nodes in this community are weakly interconnected._
- **Should `Baseline Training Diagnostics` be split into smaller, more focused modules?**
  _Cohesion score 0.06262626262626263 - nodes in this community are weakly interconnected._