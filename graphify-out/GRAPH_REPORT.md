# Graph Report - roadsight_dataset  (2026-11-17)

## Corpus Check
- Large corpus: 3046 files · ~363,886 words. Semantic extraction will be expensive (many Claude tokens). Consider running on a subfolder.

## Summary
- 1756 nodes · 2673 edges · 66 communities (59 shown, 7 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 75 edges (avg confidence: 0.84)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- K-fold run config (fold 0)
- K-fold run config (fold 1)
- K-fold run config (fold 2)
- K-fold run config (fold 3)
- K-fold run config (fold 4)
- Dataset preparation (Roboflow)
- K-fold statistics
- Website JS libraries
- Class naming and literature
- K-fold and LOSO training
- Per-fold training and eval
- LOSO figures
- LOSO config
- K-fold config
- RTX 4500 k-fold config
- Prediction scripts
- Dataset analysis report
- Class counts and LOSO split
- Training hyperparameters
- K-fold split assignment
- Dataset figures
- Image metadata and sites
- Season config
- Image property analysis
- Edge benchmark runner
- Misc 25
- Misc 26
- Misc 27
- Misc 28
- Misc 29
- Misc 30
- Misc 31
- Misc 32
- Misc 33
- Misc 34
- Misc 35
- Misc 36
- Misc 37
- Misc 38
- Misc 39
- Misc 40
- Misc 41
- Misc 42
- Misc 43
- Misc 44
- Misc 45
- Misc 46
- Misc 47
- Misc 48
- Misc 49
- Misc 50
- Misc 51
- Misc 52
- Misc 53
- Misc 54
- Misc 55
- Misc 56
- Misc 57
- Misc 58
- Misc 59
- Misc 60
- Misc 61
- Misc 62
- Misc 63
- Misc 65

## God Nodes (most connected - your core abstractions)
1. `main()` - 26 edges
2. `build_report()` - 26 edges
3. `main()` - 26 edges
4. `generate_figures()` - 22 edges
5. `parameters` - 18 edges
6. `worker()` - 14 edges
7. `class_counts()` - 14 edges
8. `common` - 14 edges
9. `class_name()` - 13 edges
10. `add_class_cooccurrence_by_season()` - 13 edges

## Surprising Connections (you probably didn't know these)
- `Early dataset stats: 702 images, 4 classes, 960x640 JPEG` --conceptually_related_to--> `RoadSight dataset (1416 UAV frames, 62 sites, 3 seasons, 3133 boxes)`  [INFERRED]
  codebase/.figure/dataset/dataset_analysis_report.html → README.md
- `RoadSight README` --references--> `Jetson Orin Nano benchmark`  [EXTRACTED]
  README.md → codebase/bench/result/orin-nano.md
- `RoadSight README` --references--> `Raspberry Pi 5 benchmark`  [EXTRACTED]
  README.md → codebase/bench/result/raspberry-pi-5.md
- `RoadSight README` --references--> `K-fold results yolo26n`  [EXTRACTED]
  README.md → codebase/kfold/result/kfold_results.md
- `RoadSight README` --references--> `Paired k-fold yolo26n vs rtdetr-l`  [EXTRACTED]
  README.md → codebase/kfold/result/paired_yolo26n_vs_rtdetr-l.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **RoadSight evaluation suite** — codebase_result_baseline_baseline_report_model_zoo, codebase_kfold_result_kfold_results_kfold_cv, codebase_loso_result_loso_table_loso_results_loso, codebase_bench_result_orin_nx_edge_benchmark [EXTRACTED 0.95]

## Communities (66 total, 7 thin omitted)

### Community 0 - "K-fold run config (fold 0)"
Cohesion: 0.02
Nodes (116): agnostic_nms, amp, angle, augment, auto_augment, batch, bgr, box (+108 more)

### Community 1 - "K-fold run config (fold 1)"
Cohesion: 0.02
Nodes (116): agnostic_nms, amp, angle, augment, auto_augment, batch, bgr, box (+108 more)

### Community 2 - "K-fold run config (fold 2)"
Cohesion: 0.02
Nodes (116): agnostic_nms, amp, angle, augment, auto_augment, batch, bgr, box (+108 more)

### Community 3 - "K-fold run config (fold 3)"
Cohesion: 0.02
Nodes (116): agnostic_nms, amp, angle, augment, auto_augment, batch, bgr, box (+108 more)

### Community 4 - "K-fold run config (fold 4)"
Cohesion: 0.02
Nodes (116): agnostic_nms, amp, angle, augment, auto_augment, batch, bgr, box (+108 more)

### Community 5 - "Dataset preparation (Roboflow)"
Cohesion: 0.05
Nodes (36): backfill_images(), build_image_index(), build_label_index(), build_roboflow_label_index(), copy_sample(), download_from_roboflow(), download_roboflow_export(), fetch_project_images() (+28 more)

### Community 6 - "K-fold statistics"
Cohesion: 0.06
Nodes (31): aggregate(), _grouped(), analyse(), _batch_actual(), _betainc(), _bootstrap_ci(), _by_fold_first(), _ci() (+23 more)

### Community 7 - "Website JS libraries"
Cohesion: 0.08
Nodes (49): n(), s(), a(), Ac(), Al(), bc(), bl(), c() (+41 more)

### Community 8 - "Class naming and literature"
Cohesion: 0.05
Nodes (46): Class balance draft, Roundabout-only image list, AASHTO Green Book intersection classification, Intersection class naming literature review, Erramaline et al. 2022 intersection type classification, Class naming: T/X by shape, defined by leg count (AASHTO Green Book), NCHRP Report 672 roundabouts (Rodegerdts et al. 2010), Dataset analysis report (early 702-image) (+38 more)

### Community 9 - "K-fold and LOSO training"
Cohesion: 0.07
Nodes (19): aggregate(), discover_folds(), _domain_confounds(), eval_fold(), figure_variants(), fold_facts(), load_config(), _load_reports() (+11 more)

### Community 10 - "Per-fold training and eval"
Cohesion: 0.08
Nodes (21): eval_fold(), _run(), train_fold(), _run(), train_fold(), _eval_checkpoint(), eval_existing(), _find_checkpoint() (+13 more)

### Community 11 - "LOSO figures"
Cohesion: 0.08
Nodes (21): _apply_style(), figure_paired(), aggregate(), _bar_labels(), cell_facts(), discover_cells(), evaluate(), figure_by_season() (+13 more)

### Community 12 - "LOSO config"
Cohesion: 0.05
Nodes (39): analysis, alpha, rho, seed_aggregation, common, device, loso_dir, min_batch (+31 more)

### Community 13 - "K-fold config"
Cohesion: 0.05
Nodes (38): alpha, bootstrap, context, result_dir, rho, mAP50, mAP50-95, resamples (+30 more)

### Community 14 - "RTX 4500 k-fold config"
Cohesion: 0.05
Nodes (38): analysis, alpha, bootstrap, context, contrasts, result_dir, rho, mAP50 (+30 more)

### Community 15 - "Prediction scripts"
Cohesion: 0.12
Nodes (10): generate_summary_report(), run_predictions(), log_epoch_metrics(), train(), log_epoch_metrics(), train(), clear_gpu_memory(), set_cuda_env() (+2 more)

### Community 16 - "Dataset analysis report"
Cohesion: 0.07
Nodes (16): add_table_figures(), _aspect_label(), generate_markdown_report(), load_classes_from_yaml(), main(), _markdown_table(), _md_escape(), _md_escape_plain() (+8 more)

### Community 17 - "Class counts and LOSO split"
Cohesion: 0.09
Nodes (15): class_counts(), carve_val(), classes_block(), compose(), load_class_names(), load_rows(), main(), parse_args() (+7 more)

### Community 18 - "Training hyperparameters"
Cohesion: 0.06
Nodes (35): common, batch, cache, close_mosaic, data, device, epochs, eval_splits (+27 more)

### Community 19 - "K-fold split assignment"
Cohesion: 0.09
Nodes (17): _deviation_delta(), cost_increase(), assign_folds(), cost_increase(), build_composition(), build_groups(), link(), load_rows() (+9 more)

### Community 20 - "Dataset figures"
Cohesion: 0.12
Nodes (16): add_altitude_scale(), add_center_prior_by_class(), add_instances_per_frame(), add_scale_by_class_season(), add_scale_ecdf(), class_abbrev_legend(), class_color(), class_name() (+8 more)

### Community 21 - "Image metadata and sites"
Cohesion: 0.11
Nodes (15): alt_band(), _attr(), _cached_telemetry(), _captured_at(), cluster_locations(), haversine_m(), image_records(), image_telemetry() (+7 more)

### Community 22 - "Season config"
Cohesion: 0.06
Nodes (30): common, device, include_pooled, paper_dir, pooled_data, primary_head, project, season_dir (+22 more)

### Community 23 - "Image property analysis"
Cohesion: 0.10
Nodes (13): analyze_image_properties(), _band_share(), build_report(), build_tag_stats(), calc_stats(), list_images(), list_labels(), _mode_color_space() (+5 more)

### Community 24 - "Edge benchmark runner"
Cohesion: 0.13
Nodes (12): clock_lock(), clock_summary(), device_state(), ensure_clocks(), gpu_devfreq(), is_jetson(), is_pi(), pin_clocks() (+4 more)

### Community 25 - "Misc 25"
Cohesion: 0.10
Nodes (12): add_sample_montage(), _clipped_edge_count(), _exemplar_score(), Instance, _labelled_frames(), _load_display(), _normalise_overrides(), parse_label_file() (+4 more)

### Community 26 - "Misc 26"
Cohesion: 0.10
Nodes (13): backend_device(), board_slug(), data_for_split(), export_table(), flatten(), label(), load_partial(), main() (+5 more)

### Community 27 - "Misc 27"
Cohesion: 0.15
Nodes (8): compose(), group_cells(), load_rows(), main(), parse_args(), verify(), write_cell(), write_reports()

### Community 28 - "Misc 28"
Cohesion: 0.17
Nodes (6): analyze_dataset_pool(), clear_gpu_memory(), create_kfold_splits(), train_kfold(), analyze_dataset_pool(), create_kfold_splits()

### Community 29 - "Misc 29"
Cohesion: 0.13
Nodes (8): build_geography_stats(), image_tags(), season_map(), season_map_from_metadata(), season_map_from_sidecars(), season_map_from_tags(), tag_source(), load_metadata()

### Community 30 - "Misc 30"
Cohesion: 0.16
Nodes (6): create_annotation_grid(), load_image_and_annotations(), main(), plot_image_with_annotations(), analyze_bounding_boxes(), calc_stats()

### Community 31 - "Misc 31"
Cohesion: 0.22
Nodes (9): _batch_actual(), caveats(), _fmt3(), load(), load_yolo26_heads(), main(), models(), render() (+1 more)

### Community 32 - "Misc 32"
Cohesion: 0.14
Nodes (5): CpuWitness, main_rail(), measure_latency(), PowerSampler, timed_pass()

### Community 33 - "Misc 33"
Cohesion: 0.27
Nodes (7): analyze_set(), count_annotated_images(), count_files(), count_unannotated_images(), main(), print_tree(), _count_top_level()

### Community 34 - "Misc 34"
Cohesion: 0.18
Nodes (5): cpu_times(), ensure_quiet(), idle_load(), proc_cpu(), self_cpu_jiffies()

### Community 35 - "Misc 35"
Cohesion: 0.18
Nodes (10): names, nc, path, roboflow, project, version, workspace, test (+2 more)

### Community 36 - "Misc 36"
Cohesion: 0.18
Nodes (10): names, nc, path, roboflow, project, version, workspace, test (+2 more)

### Community 37 - "Misc 37"
Cohesion: 0.18
Nodes (10): names, nc, path, roboflow, project, version, workspace, test (+2 more)

### Community 38 - "Misc 38"
Cohesion: 0.20
Nodes (4): load_frames(), precision_kwargs(), strip_ansi(), worker()

### Community 39 - "Misc 39"
Cohesion: 0.22
Nodes (4): dataset_fingerprint(), signature(), split_dir(), split_images()

### Community 40 - "Misc 40"
Cohesion: 0.25
Nodes (3): add_class_cooccurrence_by_season(), class_abbrev_map(), _venn_statistics()

### Community 41 - "Misc 41"
Cohesion: 0.22
Nodes (9): values, values, values, values, parameters, batch, fliplr, mixup (+1 more)

### Community 42 - "Misc 42"
Cohesion: 0.25
Nodes (4): board_name(), find_power_rails(), read(), software()

### Community 43 - "Misc 43"
Cohesion: 0.25
Nodes (7): early_terminate, min_iter, type, method, metric, goal, name

### Community 44 - "Misc 44"
Cohesion: 0.38
Nodes (5): _esc(), generate_html_report(), stat_card(), stat_row(), _img_data_uri()

### Community 46 - "Misc 46"
Cohesion: 0.33
Nodes (3): cooldown(), hottest_c(), resolve_cooldown()

### Community 51 - "Misc 51"
Cohesion: 0.50
Nodes (4): distribution, max, min, box

### Community 52 - "Misc 52"
Cohesion: 0.50
Nodes (4): distribution, max, min, cls

### Community 53 - "Misc 53"
Cohesion: 0.50
Nodes (4): distribution, max, min, degrees

### Community 54 - "Misc 54"
Cohesion: 0.50
Nodes (4): distribution, max, min, dfl

### Community 55 - "Misc 55"
Cohesion: 0.50
Nodes (4): distribution, max, min, lr0

### Community 56 - "Misc 56"
Cohesion: 0.50
Nodes (4): distribution, max, min, lrf

### Community 57 - "Misc 57"
Cohesion: 0.50
Nodes (4): distribution, max, min, momentum

### Community 58 - "Misc 58"
Cohesion: 0.50
Nodes (4): perspective, distribution, max, min

### Community 59 - "Misc 59"
Cohesion: 0.50
Nodes (4): scale, distribution, max, min

### Community 60 - "Misc 60"
Cohesion: 0.50
Nodes (4): shear, distribution, max, min

### Community 61 - "Misc 61"
Cohesion: 0.50
Nodes (4): translate, distribution, max, min

### Community 62 - "Misc 62"
Cohesion: 0.50
Nodes (4): warmup_momentum, distribution, max, min

### Community 63 - "Misc 63"
Cohesion: 0.50
Nodes (4): weight_decay, distribution, max, min

## Knowledge Gaps
- **12 isolated node(s):** `Class balance draft`, `Intersection class naming literature review`, `Dataset analysis report (early 702-image)`, `Pi 5 requirements`, `K-fold analysis report (legacy 2-class)` (+7 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1161 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **7 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `main()` connect `Misc 26` to `Misc 34`, `Misc 38`, `Misc 39`, `Misc 42`, `Misc 46`, `Prediction scripts`, `Edge benchmark runner`, `Misc 27`, `Misc 31`?**
  _High betweenness centrality (0.006) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `build_report()` (e.g. with `.add()` and `.sorted_log()`) actually correct?**
  _`build_report()` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Class balance draft`, `Intersection class naming literature review`, `Dataset analysis report (early 702-image)` to the rest of the system?**
  _12 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `K-fold run config (fold 0)` be split into smaller, more focused modules?**
  _Cohesion score 0.017094017094017096 - nodes in this community are weakly interconnected._
- **Why does `build_report()` connect `Image property analysis` to `Dataset analysis report`, `Misc 25`, `Dataset figures`, `Misc 29`?**
  _High betweenness centrality (0.006) - this node is a cross-community bridge._
- **Should `K-fold run config (fold 1)` be split into smaller, more focused modules?**
  _Cohesion score 0.017094017094017096 - nodes in this community are weakly interconnected._
- **Why does `generate_figures()` connect `Dataset figures` to `Dataset analysis report`, `Misc 25`, `Misc 40`, `LOSO figures`?**
  _High betweenness centrality (0.005) - this node is a cross-community bridge._