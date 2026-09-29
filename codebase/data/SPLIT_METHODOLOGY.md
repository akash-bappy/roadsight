# Dataset split methodology

How `codebase/dataset_prepare.py` partitions RoadSight into train/valid/test, what
guarantees that partition carries, and the literature the design answers to. Written to
be the source for the paper's methods section.

Last built **2026-08-19** from Roboflow version **8** (`data/data.yaml`,
`metadata.json` → `generated`): 1416 images, all in the splits, 3 classes (`roundabout`,
`t_intersection`, `x_intersection`), 62 capture sites, 0 sites spanning a split.

| Split | Images | Labelled | Background | Share |
|---|---|---|---|---|
| train | 977 | 879 | 98 | 69.0% |
| valid | 210 | 190 | 20 | 14.8% |
| test | 229 | 200 | 29 | 16.2% |

---

## 1. The problem: a random split would be dishonest

RoadSight is drone imagery. The aircraft orbits a junction and captures tens of frames
of the *same physical intersection* from slightly different angles. Under a random
split those near-duplicate frames land on both sides of the train/test line, and a
detector is then scored on scenes it has effectively already memorised.

This is not hypothetical here. Before capture sites were grouped, **17 of 20 known
sites spanned more than one split**. It also manufactured spurious class structure: one
site contributed 60 of its 72 frames as `roundabout` + `x_intersection` co-occurrences,
so a model could exploit a layout rather than learn a class.

The effect is well documented. Ignoring spatial dependence during cross-validation
results "in serious underestimation of predictive error" (Roberts et al., 2017), and in aerial
imagery specifically, randomly sampled holdouts overestimated CNN performance **by up
to 28%** relative to spatially blocked validation (Kattenborn et al., 2022).

## 2. The method as implemented

`stratified_split()` in `dataset_prepare.py`. Three constraints at once.

### 2.1 Structural disjointness — no capture site spans a split

GPS coordinates are read from each image's DJI XMP packet and clustered at a **75 m**
radius by `image_metadata.cluster_locations()`. Every image of one cluster is an
indivisible group. Images with no resolvable location become singleton groups, so they
still split freely rather than all landing together.

The coordinates are then **withheld from the manifest**: `metadata.json` carries
`location_id` and no lat/lon (`image_metadata.WITHHELD_FIELDS`, declared in the file's
own `withheld_fields` key). The cluster id is what the leakage audit and any external
check need; the position is not, and dropping it is the data-minimisation call recorded
in the paper's privacy appendix. Coordinates do still exist in
`images/**/ingest_log.csv` and `.draft/telemetry_cache.json`, neither of which is part
of the released dataset, and the released JPEGs carry no EXIF/XMP (§4.1).

### 2.2 Stratification — season × foreground/background, by image

Strata are (season, `fg`/`bg`), where `bg` is an empty label file (a negative sample).
Stratifying on both jointly is deliberate: a season-blind split put winter at 34% of
test against 27% of the data, and season and background are correlated, so fixing one
still lets the other drift.

### 2.3 Stratification — per class, by instance

Images are not boxes. Balancing images alone left nothing resisting a class landing
lopsidedly, which matters because the paper reports **per-class AP**. Because a
detection image carries several classes at once, this is *multi-label* stratification
(Sechidis et al., 2011), not the single-label kind.

### 2.4 How the three are reconciled

They cannot all hold exactly — a site spans several strata and cannot be divided — so
assignment is greedy and scored rather than sliced:

1. Groups are ordered **largest first** (ties broken by a seeded shuffle, then by key,
   so the result is fully reproducible). Largest-first matters because the biggest site
   is ~5.9% of the dataset (83 of 1416 images) against a 15% test target; placed late it would overshoot
   with nothing left to compensate.
2. Each group goes to the split whose cost rises least. Cost is a chi-square-like sum
   of squared deviations from each key's final target, `Σ (placed − wanted)² / wanted`,
   computed by `_deviation_delta()` and applied twice — once over image strata, once
   over class instances.
3. The two halves are each normalised by their own grand total, then blended by
   `CLASS_BALANCE_WEIGHT` (default **0.5**). Normalisation is required because the
   deviation sum scales with its units and instances outnumber images several-fold;
   unnormalised, the class term would swamp the season control.

Dividing by the target is what makes strata comparable: a raw shortfall lets a
367-image stratum drown out a 13-image one, while a purely relative one drags the
overall ratio off 70:15:15. The squared form penalises a split already past its target,
so the global ratio falls out of the per-key objective without a second rule.

### 2.5 Parameters

| Parameter | Value | Where |
|---|---|---|
| Train : valid : test | 0.70 : 0.15 : 0.15 | `TRAIN_RATIO` / `VAL_RATIO` / `TEST_RATIO` |
| Class-balance weight | 0.5 | `CLASS_BALANCE_WEIGHT` |
| Seed | 42 | `SEED` |
| Location cluster radius | 75 m | `image_metadata.LOCATION_RADIUS_M` |

The larger validation and test shares are deliberate: per-season, per-class AP at
80:10:10 would rest on roughly twenty instances a cell.

The location cluster radius is justified in the paper's data-split appendix
(`wacv/sec/appendix.tex`, "Why a 75 m radius"): there is no standard blocking
distance, 75 m contains the oblique orbit flown around one junction at the median
altitude, and the choice errs generous because merging two junctions only coarsens
the partition whereas dividing one defeats the leakage control. Keep the two in
step if the constant changes.

Exact 70:15:15 is unreachable under grouping and should not be expected — the largest
indivisible site alone is ~5.9% of the data.

## 3. Measured effect of the class-balance term

A controlled A/B on the **1186-image** dataset that preceded version 7 — same images,
same seed, same grouping, only `CLASS_BALANCE_WEIGHT` differs:

| Class | Instances | `W=0.0` train/valid/test | `W=0.5` train/valid/test |
|---|---|---|---|
| 0 `roundabout` | 378 | 68% / 16% / 16% | **70% / 15% / 15%** |
| 1 `t_intersection` | 1368 | 72% / 16% / **12%** | **70% / 15% / 15%** |
| 2 `x_intersection` | 865 | 71% / 14% / 14% | **70% / 15% / 15%** |

Worst per-class deviation from target: **2.5% → 0.2%**. Site leakage: none in both.
Overall image ratio: 70.1/14.8/15.2 → 69.5/14.9/15.6. The season strata were essentially
unchanged (summer and winter identical; only autumn/fg shifted), confirming the class
term did not buy its balance out of the season control.

The production build at version 8 (1416 images, `W=0.5`) reproduces it. Version 8
re-triaged junction boxes relative to version 7 (`t_intersection` 1566 → 1464,
`x_intersection` 924 → 1293 instances), and the per-class balance held through the
relabel:

| Class | Instances | train | valid | test |
|---|---|---|---|---|
| 0 `roundabout` | 376 | 264 (70%) | 56 (15%) | 56 (15%) |
| 1 `t_intersection` | 1464 | 1028 (70%) | 218 (15%) | 218 (15%) |
| 2 `x_intersection` | 1293 | 909 (70%) | 191 (15%) | 193 (15%) |

Season balance at the same build, in images:

| Season | train | valid | test | total |
|---|---|---|---|---|
| summer | 294 | 63 | 63 | 420 |
| winter | 266 | 57 | 63 | 386 |
| autumn | 417 | 90 | 103 | 610 |

No stratum is unrepresented and no class is missing from a split, so neither warning in
`stratified_split()` fires at this build.

## 4. Leakage guarantees, and how each is enforced

| Guarantee | Mechanism | Failure mode |
|---|---|---|
| No capture site spans splits | `split_leakage()` checked at the end of `dataset_prepare.main()` | **raises `SystemExit`** — not a warning |
| No augmented variant of one photo in two splits | Versions are generated with `RAW_VERSION_SETTINGS` (zero augmentation, zero preprocessing) | — |
| Same, detected after the fact | `build_roboflow_label_index()` aborts on a duplicate stem after un-mangling Roboflow filenames | `SystemExit` with a "version has AUGMENTATION enabled" message |
| No duplicate source image | `build_image_index()` aborts on a duplicate stem | `SystemExit` |
| Export's own split never leaks in | `build_roboflow_label_index()` flattens all three export split folders into one stem-keyed dict; `strip_export_images()` deletes the export's images | — |

**Roboflow's own train/valid/test assignment is discarded entirely.** Only labels are
taken from the export, paired against the untouched originals in `images/sorted`. The
Roboflow split cannot be set through the API in any case — `generate_version()` accepts
only `augmentation` and `preprocessing` (verified, roboflow 1.4.0) — and Roboflow has
no access to the GPS clusters, so any split it produced would reintroduce site leakage.

### 4.1 The audit's blind spot — read this before trusting it

`split_leakage()` only inspects images whose `location_id` is known; it skips
`"unknown"`. Images with no resolved location are simultaneously (a) free to be placed
in any split, and (b) invisible to the audit. **Location coverage is therefore itself a
leakage control**, not just a metadata nicety.

This bit once already. Only 394 of the 1186 split images carry an XMP packet in the
ingested copy; another 490 are recoverable only from `.draft/telemetry_cache.json`. That
cache was being read only when the original DJI file was still on disk — and after
`dataset_ingest.py --move`, none are. Located images silently fell 884 → 394 and sites
56 → 20, pushing 792 images into `unknown`. Fixed 2026-08-13 in
`image_metadata.resolve_telemetry()`, which now takes the cached reading when the
original is gone. **If `metadata.json` ever reports far fewer than 56 locations, treat
the split's grouping as suspect.**

Since 2026-09-29 the released copies in `data/` carry no XMP at all
(`strip_jpeg_metadata()` removes it at copy time, pixels untouched), so the cache is now
the only record of telemetry for images whose originals are gone. `resolve_telemetry()`
caches every reading, direct or fallback, for that reason; the 394 readings that used to
come from the `data/` copies were seeded into it from the pre-strip files, and a
`--metadata-only` rebuild reproduces the same 1114 located images and 62 sites.

## 5. Season provenance

Seasons are `summer`, `winter`, `autumn` (`SEASONS` in `dataset_prepare.py`, imported
by `dataset_analysis.py` so the two can never disagree). Two sources, in order:

1. **`user_metadata.season`** on the Roboflow image — an explicit per-image assertion.
2. **Image tags** — a season picked out of a tag vocabulary that also holds `bg`,
   `crosswalk` and `issue`, so it is an *inference*. Used only as a fallback.

Measured 2026-08-13, at the version 7 build: `user_metadata.season` covers all 1416 project images and the tags
cover 1592 (the surplus are project images no split contains). At the version 7 build
**all 1416 split images take their season from `user_metadata`, 0 from the tag fallback,
0 from neither**. The two sources agreed on every stem where both spoke, so the
precedence never overrides an existing season — it only fills gaps.

The fallback is kept rather than deleted: on the preceding 1186-image build 8 images had
no metadata and were resolved from tags, and images uploaded without the field would be
stranded as `untagged` without it. Both blocks are persisted to `data/tags.json`
(`seasons` and `tags`) so a `--source local` run needs no credentials.

A stem that resolves to two seasons becomes `untagged` rather than being guessed at.
`report_season_provenance()` prints the per-source counts every run; a drop in the
`user_metadata` count is the signal that something changed upstream.

**Season and site are entangled.** Because a site is indivisible, a junction shot in
only one season contributes to that season's stratum alone. This is why grouping can
leave a small stratum unrepresented: on the 1186-image build `autumn/bg` (n=13) reached
only two of the three splits. Version 8 has n=44 and it reaches all three
(25/5/14), so the warning no longer fires — but it is printed, never suppressed, and a
future thin stratum will surface the same way.

## 6. Known limitations

1. **One fixed test split.** Site-grouped K=5 cross-validation now exists
   (`kfold/`, same grouping and strata, corrected Nadeau–Bengio interval; results in
   `kfold/result/kfold_results.md`), but every fold is scored on this document's single
   229-image test split, so test-set sampling variance is not captured. Per-season,
   per-class cells on that split remain thin.
2. **Season is stratified here, held out elsewhere.** This split supports *"performs
   consistently across the seasons represented in training"*. The unseen-season claim
   comes from leave-one-season-out (`loso/`, `loso/result_loso/table_loso_results.md`),
   which regroups all images by season. Capture site is out of scope across seasons
   there: 13 of 62 sites recur in more than one season and stay in the held-out set.
3. **302 images have no location** even after the cache fix, so they are placed as
   singletons and are outside the leakage audit (see §4.1).
4. **Exact 70:15:15 is unreachable** under grouping — the build above lands at
   69.0/14.8/16.2.

## 7. Reproducing

```bash
# Full rebuild: download labels, re-split, copy, write metadata
python codebase/dataset_prepare.py

# Preview without touching anything
python codebase/dataset_prepare.py --dry-run

# After editing annotations in the Roboflow UI (undetectable otherwise)
python codebase/dataset_prepare.py --force-generate

# Refresh seasons/tags/metadata WITHOUT re-splitting
python codebase/dataset_prepare.py --metadata-only

# Per-class, per-season, per-split report
python codebase/dataset_analysis.py
```

`--metadata-only` reads the split from disk (`split_from_disk()`) and does not
reshuffle. A full run reassigns **every** image, so any previously trained model's
val/test numbers stop describing the dataset — retrain before quoting a metric.

## 8. References

| # | Reference | Tier |
|---|---|---|
| 1 | Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929. DOI 10.1111/ecog.02881 | Peer-reviewed |
| 2 | Kattenborn, T., Schiefer, F., Frey, J., Feilhauer, H., Mahecha, M. D., & Dormann, C. F. (2022). Spatially autocorrelated training and validation samples inflate performance assessment of convolutional neural networks. *ISPRS Open Journal of Photogrammetry and Remote Sensing*, 5, 100018. | Peer-reviewed |
| 3 | Karasiak, N., Dejoux, J.-F., Monteil, C., & Sheeren, D. (2022). Spatial dependence between training and test sets: another pitfall of classification accuracy assessment in remote sensing. *Machine Learning*, 111, 2715–2740. DOI 10.1007/s10994-021-05972-1 | Peer-reviewed |
| 4 | Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804. | Peer-reviewed |
| 5 | Sechidis, K., Tsoumakas, G., & Vlahavas, I. (2011). On the Stratification of Multi-Label Data. *ECML PKDD*, LNCS 6913. | Peer-reviewed |
| 6 | Szymański, P., & Kajdanowicz, T. (2017). A Network Perspective on Stratification of Multi-Label Data. *PMLR* 74. | Workshop |
| 7 | Patil, P., Jain, A., & Krishnan, A. (2026). Beyond the Performance Illusion: Structure-Aware Stratified Partitioning and Curriculum Distributionally Robust Optimization for Spatially Correlated Domains. arXiv:2607.02055. | **Preprint — not peer-reviewed** |

**How each is used.** [1] is the foundation for block/grouped cross-validation and
justifies §2.1. [2] and [3] quantify the inflation in remote sensing, [2] being the
closest published domain to drone imagery. [4] frames leakage as a reproducibility
problem across 294 papers in 17 fields. [5] and [6] are the established treatment of
multi-label stratification and justify §2.3. [7] is the closest analogue to the combined
method — its Structure-Aware Stratified Partitioning enforces the same two principles
(indivisible "atomic units" sharing a metadata key, plus preserved class distribution)
and, on VisDrone with Ultralytics YOLOv8n (its Table 1, both rows plain ERM training),
reports val/test mAP of 38.0/29.1 under a random split against 30.6/29.2 under its
structured partitioning. **It is a preprint; cite it as
supporting evidence, never as sole authority.**

Note on [7]: the grouped split scores *lower* on validation. That is the intended
outcome — it removes an illusion rather than improving a model. Expect the same here.
