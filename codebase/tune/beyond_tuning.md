# Beyond hyperparameter tuning: literature-grounded next steps

`result.md` closes out one question: *can a smarter hyperparameter search find
a better configuration than trial 89?* Four independent methods (GA, TPE,
Ray+ASHA, a local exhaustive grid) and two screening designs all say no. This
document asks a different question -- *is there anything other than
hyperparameter search that could move test accuracy on this dataset?* -- via a
literature search (arXiv, ScienceDirect, Springer, Ultralytics/community
sources) cross-checked against this dataset's own measured properties, not
generic advice. Two of the five candidates a first pass at the literature
suggests turn out to be wrong for this specific dataset once checked against
its actual bounding-box statistics (§2) -- that check is why this document
exists rather than a plain list of techniques.

---

## 1. What the literature says about datasets this size

Searched: small-object-detection surveys (2025-2026), YOLO/small-dataset
fine-tuning guidance, few-shot aerial detection reviews, domain-specific
(DOTA/VisDrone) pretraining comparisons, semi-supervised pseudo-labeling
surveys, and test-time/weight-averaging ensembling literature. Consistent
themes, most relevant first:

1. **Domain-specific pretraining beats generic ImageNet/COCO pretraining for
   aerial imagery.** Pretraining on DOTA (and similar remote-sensing corpora)
   before fine-tuning "consistently achieves higher F1 scores across all
   classes" than ImageNet/COCO pretraining alone -- a direct measurement of
   the aerial domain gap this project's nadir/oblique drone imagery also sits
   on the wrong side of relative to COCO's ground-level photos.
2. **Native/higher resolution beats aggressive downscaling for datasets with
   real spatial detail to preserve.** Community and literature consensus:
   "for small datasets with small objects, native higher resolution or custom
   tiling approaches generally outperform aggressive letterbox downscaling,"
   and this project's own `tune.yaml` already flags that imgsz 640 letterboxes
   960x640 source images down to 640x427, "throwing away a third of the linear
   resolution" -- and explicitly defers the decision rather than searching it.
3. **Semi-supervised pseudo-labeling (teacher-student) is the standard answer
   to "small labeled set, want more accuracy" when unlabeled data from the
   same distribution exists.** A teacher trained on the labeled set produces
   pseudo-labels for unlabeled images; a student trains on both. This is the
   literature's most consistently recommended lever specifically for the
   "small labeled + larger unlabeled pool" situation -- conditional on that
   pool actually existing (§2.4).
4. **SAHI (tiled inference/training) and a P2 detection head both address
   *tiny* objects specifically** -- COCO's own small-object threshold is
   <32x32px, and SAHI papers report gains "for small, distant" targets
   occupying "typically 32x32 pixels or fewer." Whether either applies here is
   an empirical question about this dataset's actual box sizes, not a general
   one (§2.1 answers it: no).
5. **Test-time augmentation + Weighted Boxes Fusion, and stochastic weight
   averaging (SWA) over the final training epochs**, are essentially free
   (no architecture change, no new data) and have measured, replicated gains
   elsewhere: TTA moved one reported benchmark's mAP 0.504->0.516 (small-object
   AP 0.351->0.361) with WBF as the recommended box-merging strategy over NMS;
   SWA is reported to bring "1.0 AP improvement... without any inference cost"
   across several detector families, and specifically +3.46% for a YOLOv3
   variant against a matched-epoch SGD baseline.
6. **Class-imbalance reweighting/oversampling** is the standard fix when a
   weak class is also a rare one -- but that premise needs checking per
   dataset, not assumed (§2.2 shows it does not hold here).

---

## 2. Checked against this dataset's own measured properties

Generic advice is only as good as whether this dataset's actual numbers
support the premise it depends on. Four checks, run directly against
`data/train/labels/*.txt` and the project's own recorded per-class results:

### 2.1 Box sizes rule out SAHI and a P2 head

    n = 2,201 instances
    mean box: 17.6% x 22.0% of frame  (mean area 5.22% of frame, median 2.28%)
    at native 960x640: mean box area ~32,070 px^2, equivalent side ~179 px
    fraction of boxes under the 32x32px "small object" threshold: 0.00%

SAHI and a P2 detection branch exist to preserve detail for objects that
collapse to a handful of pixels at standard input sizes -- COCO's own
small-object cutoff, and the regime the SAHI/P2 papers found in §1 explicitly
target ("32x32 pixels or fewer," "4x4 pixels" for a P2 branch). Every single
instance in this dataset is larger than that, most by an order of magnitude:
these are road-junction footprints filling a sixth to a fifth of the frame on
a side, not distant cars or pedestrians. Tiling would split large,
already-detectable objects across tile boundaries for no benefit, and a P2
branch adds compute to resolve detail these targets do not lack. **Neither
technique is indicated here** -- this is worth stating plainly precisely
because both are the first things a generic "small object detection" search
surfaces, and both would be a wrong prescription for this dataset if applied
without checking box sizes first.

### 2.2a UPDATE 2026-09-10 -- TTA is a dead end here, and the confusion-matrix check refutes §2.2/§3.3's T/X-confusion hypothesis

Both cheap, zero-retrain checks below cost four `model.val()` calls (~1 min
total, GPU 0) on the already-verified trial-89 checkpoint
(`run/tune-optuna/RoadSight-optuna-yolo26n-musgd-screened/verify/train/weights/best.pt`,
sha256 `4877c33c4...31b51e`, the same one `verify.json` reports).

**TTA (`augment=True`) is not available for this model.** Ultralytics logs
`Model does not support 'augment=True', reverting to single-scale prediction`
for every batch, and both val/test numbers come back bit-identical to the
non-augmented baseline (0.7720/0.4233 val, 0.7669/0.4397 test -- an exact
match to `verify.json`, which is also a clean sanity check that this script's
eval matches the recorded protocol). YOLO26's end-to-end / NMS-free head
architecture appears not to support Ultralytics' built-in multi-scale+flip TTA
merge path. **Cheapest item on the list, tried, dead end via the built-in
flag** -- a hand-rolled TTA (run inference on flipped/scaled copies yourself,
merge with Weighted Boxes Fusion rather than Ultralytics' internal merge)
is still possible but is no longer the free, zero-code-change win it looked
like; it now costs roughly what item 5 (WBF) always cost.

**The T/X confusion hypothesis in §2.2 and §3.3 (original text below) does NOT
hold up against the actual confusion matrix.** Test-split confusion matrix,
non-TTA, same checkpoint (rows predicted, columns true):

    true class:         roundabout   t_intersection   x_intersection
    pred roundabout          54             0               0
    pred t_intersection       0           140               1
    pred x_intersection       0             8             139
    pred background (missed)  2            70              53
    (column totals: 56, 218, 193 -- match the known test instance counts exactly)

Cross-class confusion between `t_intersection` and `x_intersection` is small:
only 8/218 (3.7%) true `t_intersection` predicted as `x_intersection`, and
1/193 (0.5%) the other way. **The dominant failure mode for both weak classes
is missed detections, not misclassification**: 70/218 (32%) of
`t_intersection` and 53/193 (27%) of `x_intersection` instances were not
detected at all (fell in the background row), against only 2/56 (3.6%) for
`roundabout`. Whatever makes `t_intersection`/`x_intersection` hard, it is
overwhelmingly a **recall/localization problem, not a T-vs-X classification
problem** -- the model rarely mistakes one for the other; it frequently fails
to find either at all, or localizes it too loosely to count.

**Revised direction for item 4 below**: a confusion-matrix-driven
classification fix (e.g. hard-negative mining between T and X) is not
well-motivated by this evidence. What IS worth checking: whether the missed
70/53 instances are low-confidence near-misses (a confidence-threshold or
IoU-quality problem, potentially addressable by resolution or box-regression
loss weight, both of which are unsearched -- `imgsz`, `box` gain) or genuine
complete failures (a harder underlying visibility problem -- occlusion,
partial-frame junctions, oblique angle). That is the next cheap diagnostic,
not yet run: inspect the actual missed instances' images and confidence
scores rather than assume the mechanism.

Full run artifacts: `tune/result/tta-check/tta_check.json`,
`tune/result/tta-check/test-baseline/confusion_matrix*.png`.

### 2.2b Follow-up diagnostic: the "missed" instances mostly aren't misses -- they're under-confident correct detections

§2.2a's confusion matrix uses a fixed display confidence (~0.25) to decide
what counts as a detection. To tell a threshold artifact apart from a genuine
failure, every test-split GT instance was matched against the model's raw
predictions at `conf=0.001` (i.e. keep everything, no threshold) and bucketed
by the best same-class IoU and that detection's actual confidence
(`tune/result/tta-check/miss_diagnostic.json`, no retraining -- one
`model.predict()` pass over 229 images):

    class            total  clean  low_conf  poor_loc  wrong_cls  true_miss
    roundabout         56     47        8         1          0         0
    t_intersection    218    117       69       20          0        12
    x_intersection    193    112       52       13          2        14

    clean          = right class, IoU>=0.5, conf>=0.25 (what the display/
                     confusion-matrix threshold counts as a hit)
    low_conf       = right class, IoU>=0.5, conf<0.25 -- THE BOX IS CORRECT,
                     the model is just not confident in it
    poor_loc       = right class, IoU 0.1-0.5 -- found it, box is too loose
    wrong_cls      = a different class matched better
    true_miss      = nothing overlaps the GT box at any confidence

**Genuine non-detection is rare** (12/218 = 5.5% for `t_intersection`,
14/193 = 7.3% for `x_intersection`, both close to `roundabout`'s 0%). Of the
70 `t_intersection` and 53 `x_intersection` instances the confusion matrix in
§2.2a counted as "missed," **69 and 52 of them respectively are cases where the
model drew the correct box in the correct place and simply assigned it low
confidence** -- some strikingly low (0.0016, 0.0017, 0.0047 in the examples
saved to `miss_diagnostic.json`). `roundabout` shows the same pattern at a much
smaller scale (8/56, 14%) and at visibly higher confidence in its low-conf
examples.

**This reframes, rather than restores, the original T/X-confusion hypothesis.**
Explicit label-swapping is still rare (2/193 the wrong way, §2.2a). What is
real is *systematic under-confidence specifically on the two visually similar
junction classes* -- consistent with softmax competition between two classes
that look alike (a T missing an arm to occlusion/angle resembles an X missing
one) suppressing both classes' confidence even when the box is spatially
correct, rather than causing an outright wrong label. `roundabout`'s
distinctive, rotation-invariant circular footprint has no visually competing
class in this dataset and is detected both accurately and confidently.

**Because mAP is confidence-rank-based, this under-confidence is exactly what
depresses `t_intersection`/`x_intersection` mAP50-95** even though a "found
it" box exists: a correct detection buried at confidence 0.002 sits at the
very bottom of that class's confidence-sorted precision-recall curve, where
accumulated false positives from earlier (higher-confidence, incorrect)
detections have already pulled precision down -- it contributes little to the
AP integral compared to the same box at, say, confidence 0.6. This is a
different, more specific, and more actionable mechanism than either the
original T/X-misclassification guess or a "the model can't find these" guess.

**Two testable, ranked implications:**

1. **Deployment-time, zero training cost:** a lower confidence threshold at
   inference recovers most of these as *usable* detections immediately (no
   retraining, applies to the checkpoint that already exists) -- worth a
   precision/recall trade-off check at conf 0.05-0.10 rather than the
   ~0.25 default, specifically for `t_intersection`/`x_intersection`. This
   does not raise the mAP metric itself (mAP already integrates over all
   confidences), but it directly improves what a deployed system with a fixed
   operating threshold would actually output.
2. **Training-time, for an actual mAP gain:** something in training should
   push the model to be more confident when it is already spatially correct
   on these two classes -- candidates include the `cls`/`box` loss gains
   (both already in `tune.yaml`'s `space` but never isolated as a per-class
   diagnostic target), label smoothing, or a longer/adjusted schedule
   specifically evaluated on per-class confidence calibration rather than the
   pooled mAP every stage so far optimized against. `poor_loc` (20/218, 13/193)
   also supports the native-resolution lever (item 2 below) independently --
   these are cases where the box was found but not tight, which is exactly
   what preserving more source resolution would be expected to help.

Diagnostic script and per-instance examples: `tune/result/tta-check/miss_diagnostic.json`.

---

### 2.2 Class weakness is NOT explained by class imbalance

    train instances:  roundabout 264   t_intersection 1,028   x_intersection 909
    test mAP50-95:     roundabout 0.670   t_intersection 0.286   x_intersection 0.363
                        (tuned checkpoint, stage2b.md Stage 3 per-class table)

`t_intersection` is the WEAKEST class on accuracy despite having the MOST
training instances (1,028, essentially 4x `roundabout`'s 264), and
`roundabout` is the STRONGEST despite being the rarest. This is the opposite
of what a class-imbalance story predicts, so oversampling or loss-reweighting
`t_intersection` -- the standard fix, and the one a class-count-only glance
would suggest -- is very unlikely to be the mechanism. The more likely
explanation is genuine visual confusability: this dataset's own documented
capture geometry (`tune.yaml`: gimbal pitch -60 to -65 deg, flight yaw
spanning the full +/-180 deg) means a T-junction photographed obliquely, with
one arm foreshortened or tree-occluded, can present very similarly to an
X-junction missing an arm. That is a hypothesis, not yet a measurement -- the
concrete next step is a confusion matrix specifically between these two
classes (§3.3), not a reweighting pass.

### 2.3 Resolution is a real, unexplored, non-searched lever

`tune.yaml`'s own `imgsz` entry already states the gap and defers it:
"source images are 960x640, so 640 letterboxes to 640x427 and throws away a
third of the linear resolution... Decide before tuning, not during -- it is
not searchable." None of the four search methods in `result.md` varied
`imgsz` -- it was fixed at 640 throughout every screen, every search, and the
final verify. This is the single largest unexamined lever in the whole
campaign, and it costs one controlled comparison, not a search, to check.

### 2.4 No evidence of an unlabeled pool for semi-supervised learning

The dataset is a versioned Roboflow export (`data/data.yaml`:
`roboflow: {workspace: polesight, project: roadsight, version: 8}`) of 1,626
labeled images total (977/420/229). Nothing in this repository indicates
additional unlabeled frames from the same drone flights exist outside that
export. Semi-supervised pseudo-labeling (§1 item 3) is the literature's
strongest lever for this exact regime, but only if that premise holds -- **this
is a question for you, not something derivable from the repo**: do the
original DJI flights that produced this dataset have more captured frames
than were ever annotated and exported to Roboflow? If yes, this becomes the
highest-expected-value item on this list by a wide margin, ahead of
everything below.

---

## 3. Ranked, concrete recommendations

1. **Ask about raw flight footage (§2.4) before anything else.** If
   unlabeled frames from these flights exist, semi-supervised pseudo-labeling
   is the literature's best-supported answer to "small labeled dataset, want
   real accuracy gains" and dominates every item below in expected value.

2. **Native/higher resolution training** -- `imgsz: 960` (or the closest value
   that fits GPU memory) instead of 640, one controlled run, holding
   everything else at trial 89's tuned recipe. Directly closes the gap
   `tune.yaml` itself flagged and no search method touched. Cheapest
   high-plausibility item on this list precisely because the project already
   named it as a real gap rather than this document guessing one.

3. **Aerial/remote-sensing-pretrained backbone instead of plain
   COCO-pretrained weights.** Literature comparison in §1 shows domain-specific
   (DOTA-family) pretraining beating COCO/ImageNet pretraining on aerial
   imagery consistently. Concretely: look for a YOLO26-compatible checkpoint
   pretrained on DOTA/iSAID/VisDrone (or fine-tune YOLO26n on one of those
   public aerial corpora first, then fine-tune again on RoadSight's 977
   images) rather than starting from `yolo26n.pt`'s stock COCO weights. This
   is untried in this project -- every stage so far starts from the COCO
   checkpoint.

4. **Attack the `t_intersection`/`x_intersection` RECALL problem** -- revised
   per §2.2a's measured confusion matrix, which refutes this item's original
   classification-confusion framing (T-vs-X misclassification is only 3.7%/0.5%
   of instances; 32%/27% are missed entirely, which `roundabout` at 3.6% is
   not). Concretely:
   - Inspect the actual missed instances (images + confidence scores, not just
     the aggregate matrix) to tell apart a confidence/IoU-quality problem
     (detected but discarded or too loose) from a genuine visibility failure
     (occlusion, partial frame, extreme oblique angle) -- not yet done, and the
     right next diagnostic before spending any training budget here.
   - If it is a resolution/localization-quality problem: item 2 (native
     `imgsz`) and a wider `box` loss-gain sweep are the two unsearched levers
     that would plausibly help -- both directly affect box-regression
     precision, which is what mAP50-95's strict IoU sweep penalizes for a
     "found but loose" box.
   - If it is a genuine visibility failure: `degrees`/`translate` are still
     the two most consistently-supported factors across every screen
     (`pb_screening.md` §9, §12), so a wider rotation/perspective augmentation
     pass evaluated on per-class recall (not the pooled metric every stage so
     far optimized) remains plausible -- just not for the reason (T/X
     confusion) originally stated here.

5. **Test-time augmentation + Weighted Boxes Fusion at inference.** Zero
   retraining cost -- applies to whatever checkpoint is already selected.
   Literature gains are modest but real (§1 item 5) and this is close to a
   free roll: if it doesn't help on this dataset, nothing is lost, and it can
   be measured on the same held-out test split already established.

6. **Stochastic weight averaging (SWA) on the final production retrain.** A
   few extra epochs at a lowered, constant/cyclical learning rate, averaging
   the resulting weights. Reported to add ~1 AP on other detector families at
   zero inference cost. Cheap to try once on the final selected configuration
   (trial 89 or whatever native-resolution/aerial-pretrained variant wins
   items 2-3).

**Explicitly not recommended, with the evidence that rules each out:**
- **SAHI / tiled train-inference** and **a P2 detection head** -- this
  dataset's targets average ~179px on a side at native resolution and 0% are
  under the 32x32px threshold these techniques exist to address (§2.1). They
  solve a problem this dataset does not have.
- **Class-count-based reweighting/oversampling for `t_intersection`** -- it is
  already the most-represented class and still the weakest; the data
  contradicts an imbalance story (§2.2).
- **A fifth hyperparameter search method** (already covered in `result.md`
  §5) -- four independent methods and two screening designs agree there is
  nothing left to find there.

---

## 4. How to test these, with or without k-fold

**With k-fold** (recommended for any of items 2-4 above, which change
training): evaluate as a single controlled ON/OFF arm through the *same*
5-fold, paired-within-fold protocol `stage2b.md`'s Stage 3b already used to
get a statistically resolvable answer at this dataset's noise floor -- e.g.
`arm_eval.py`-style scoring of "trial 89 at imgsz 960" vs. "trial 89 at imgsz
640" on identical folds, then a paired t-test on the 5 deltas. That protocol
is this project's own demonstrated way to detect an effect this size; a single
train-and-check-test-split comparison (no k-fold) has a 0.032 noise floor and
already failed to resolve an effect nearly this size once (`result.md` §4).

**Without k-fold** (fine for items 5-6, which don't change what was trained):
apply once to the already-selected final checkpoint and compare against it
directly on val/test -- these are deterministic post-hoc transforms
(TTA/WBF) or a cheap continuation of the same training run (SWA), not new
things to select among, so the winner's-curse concern that makes k-fold
necessary elsewhere does not apply in the same way. Still report against the
0.032 test noise floor rather than treating any single-run delta as proven.

---

## Sources

- Small object detection surveys: [ScienceDirect 2025](https://www.sciencedirect.com/science/article/pii/S2667305325000870) · [arXiv:2503.20516](https://arxiv.org/abs/2503.20516) · [MDPI 2025](https://www.mdpi.com/2076-3417/15/22/11882) · [Springer aerial survey](https://link.springer.com/article/10.1007/s10462-025-11150-9)
- YOLO/small-dataset fine-tuning: [Ultralytics fine-tuning guide](https://docs.ultralytics.com/guides/finetuning-guide) · [Ultralytics community: downsampling vs tiling](https://community.ultralytics.com/t/improving-object-detection-accuracy-downsampling-vs-tiling-in-yolo-models/1458) · [ultralytics/ultralytics #20258](https://github.com/ultralytics/ultralytics/issues/20258)
- Few-shot / scarce-data aerial detection: [ScienceDirect few-shot aerial review](https://www.sciencedirect.com/science/article/abs/pii/S157401372500036X) · [Object Detection in Aerial Images in Scarce Data Regimes, arXiv:2310.10433](https://arxiv.org/pdf/2310.10433)
- Domain-specific pretraining: [DroneFINE, arXiv:2607.00338](https://arxiv.org/html/2607.00338) · [DOTA aerial survey](https://www.sciencedirect.com/science/article/pii/S1569843224005648)
- Semi-supervised pseudo-labeling: [Semi-supervised OD for remote sensing, arXiv:2310.05498](https://arxiv.org/pdf/2310.05498) · [SSOD survey, PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12788260/)
- SAHI: [Slicing Aided Hyper Inference, arXiv:2202.06934](https://arxiv.org/abs/2202.06934) · [LearnOpenCV explainer](https://learnopencv.com/slicing-aided-hyper-inference/)
- P2 detection head: [Edge-Constrained UAV P2 Enhancement, arXiv:2606.09081](https://arxiv.org/pdf/2606.09081) · [PARE-YOLO, Scientific Reports](https://www.nature.com/articles/s41598-025-88857-w)
- TTA / Weighted Boxes Fusion: [Weighted Boxes Fusion, arXiv:1910.13302](https://arxiv.org/pdf/1910.13302) · [Ultralytics TTA docs](https://docs.ultralytics.com/yolov5/tutorials/test-time-augmentation)
- Stochastic Weight Averaging: [SWA Object Detection, arXiv:2012.12645](https://arxiv.org/pdf/2012.12645) · [Trainable Weight Averaging, arXiv:2205.13104](https://arxiv.org/pdf/2205.13104)
