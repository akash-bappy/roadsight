# K-fold cross-validation — baseline arm

**Scope: model comparison, not tuning.** This directory cross-validates the **baseline
recipe** — each model on its own published recipe, resolved from `train.yaml`.
Hyperparameter search remains out of scope. What it produces is the thing the
single-split benchmark cannot: headline numbers with honest error bars, and paired
comparisons between models trained on identical folds.

Three kinds of result live here, and they are not interchangeable:

| | Design | Supports |
|---|---|---|
| **One-arm** | `kfold_train.py` → `result/kfold_results.md` | A mean with a corrected CI. No comparison. |
| **Within-checkpoint paired** | `head`, `split` contrasts | Two *readings* of one checkpoint (NMS vs NMS-free; val vs test). |
| **Between-arm paired** | `kfold_analysis.py --compare` | Two *models* on identical folds. The only design that supports "X vs Y". |

| File | Role |
|---|---|
| `kfold_split.py` | Builds the folds — site-grouped, stratified, symlinked, leakage-verified. |
| `kfold_train.py` | Trains the baseline recipe on every fold. Recipe is **read from `train.yaml`**, not copied. |
| `kfold_analysis.py` | Statistics **and** results in one script. No GPU. Writes `result/`. |
| `kfold.yaml` | Config: folds, recipe source, the two allowed overrides, analysis settings. |
| `result/` | Generated JSON + Markdown + CSV. The JSON is the source of record. A non-default arm writes to `result/<stem>/` so it cannot overwrite the primary arm's tables. |
| `cv_protocol_report.md` | Protocol comparison against the Ultralytics reference guide, and the derivations. |

```bash
python kfold_train.py --dry-run      # resolve and print the recipe, train nothing
python kfold_train.py                # 5 folds x 100 epochs, then analyse
python kfold_train.py --folds 0,3    # resume a killed sweep
python kfold_analysis.py             # re-analyse what is on disk, no GPU

# a second ARM -- its own family/variant, its own project tree
python kfold_train.py --family rtdetr --variant l \
    --project run/kfold-rtdetr-l --device 0

# paired comparison between two arms
python kfold_analysis.py --compare run/kfold-baseline run/kfold-rtdetr-l \
    --names yolo26n rtdetr-l --heads one2many default
```

### Adding an arm — the three things that bite

1. **The model wrapper is per family and is not optional.** `YOLO('rtdetr-l.pt')` resolves
   on this Ultralytics version but trains a DETR with `DetectionTrainer`'s loss and raises
   nothing. `resolve_recipe` imports `train.py`'s `WRAPPERS` and fails on an unknown family.
2. **Give the arm its own `--project`.** Two arms in one tree are aggregated together as if
   they were one configuration.
3. **Recipes differ between families, legitimately.** rtdetr trains at `mosaic: 0.0`
   because `RTDETRDataset.build_transforms` leaves the mosaic canvas unscaled and training
   silently runs at 1280. So a cross-family comparison is *each model on its own best-known
   recipe*, not a controlled augmentation study. Say so in the paper — `train.yaml` says
   the same.

### `optimizer: auto` silently ignores `lr0`

Worth knowing before you try to change a learning rate. Under `optimizer: auto`,
`build_optimizer` fits its own LR and **ignores `lr0` and `momentum` entirely**. The rtdetr
arm ran with `lr0: 0.01` in `args.yaml` and an actual peak LR of `0.001393`. To change the
LR you must also name the optimizer, which is a larger recipe change than it looks.

---

## Why this run exists

The baseline benchmark (`result/baseline/baseline_report.md`) reports 17 models on **one**
70:15:15 partition. yolo26n comes out at mAP50 .779 / mAP50-95 .433 — a point, with no
interval. The split-to-split standard deviation measured across that sweep was **0.032
mAP50-95**, which is larger than most of the gaps in the table. So the benchmark can rank
broadly but cannot resolve finely, and its headline number cannot be quoted with
confidence.

This experiment trains the *same* recipe on five site-grouped folds and reports mean, sd
and a confidence interval. The benchmark table keeps its job (breadth across 17 models);
this adds depth for the one model the paper actually deploys.

---

## The three designs, and what each costs

### 1. Single split — what the benchmark table does

**Pros.** One training run per model, so all 17 models fit in one sweep. Directly
comparable across models. The test set is genuinely untouched.

**Cons.** No error bar at all. The number depends on which images happened to land in
test, and the 0.032 spread means most between-model gaps are not resolvable. A reviewer
asking "is .779 vs .762 a real difference?" gets no answer.

**Keep it** — for the breadth table. Do not let it carry the headline claim alone.

### 2. K-fold with a fixed held-out test — what this directory does

Each of the K models trains on K−1 folds; **all K are scored on the same 229 test images**,
which sit in no fold.

**Pros.**
- Produces the error bar the single split cannot.
- **The spread means exactly one thing.** Because every checkpoint is scored on the *same*
  unseen images, the K values are samples of a single quantity. Their sd is the sensitivity
  of the training procedure to *which images it trained on* — not a mixture of model noise
  and "fold 3 happened to be harder", which is what ordinary out-of-fold CV conflates.
- Leakage-controlled by construction (see below), so the interval is not inflated by
  near-duplicate images.
- Per-class intervals fall out for free, and so do the two paired contrasts below.
- Separates data variance (`by_fold`) from optimisation variance (`by_seed`) instead of
  reporting one number for two questions.

**Cons.**
- **5× the compute per model.** Affordable for yolo26n (2.50 M params, ~45 min/fold);
  not affordable for all 17. This is a depth instrument, not a benchmark instrument.
- **Not standard K-fold, and will be misread.** Textbook CV concatenates out-of-fold
  predictions. A reader who skims *"5-fold cross-validation, 0.43 ± 0.01"* will assume OOF.
  The caption has to say otherwise.
- **229 test images is a small denominator.** Test-set noise sits underneath the fold sd
  and is not separated from it.
- **One arm compares nothing.** By design, and stated as a limitation rather than hidden.

### 3. Standard out-of-fold K-fold — the textbook / Ultralytics form

**Pros.** Every image gets used for evaluation. No held-out split to reserve. Universally
recognised, needs no caption.

**Cons.**
- It yields **one pooled number and no natural error bar** — the OOF score is a single
  concatenated evaluation, so there is nothing to take a standard deviation over.
- If you instead take the spread of the K *per-fold val* scores, that spread mixes model
  noise with fold difficulty, and fold difficulty is large here: across the arms measured
  in `tune/result/arms/arms.jsonl`, fold 3 scores 0.327–0.367 while the other four sit at
  0.381–0.423.
- It spends the test split, leaving nothing genuinely untouched for a final estimate.

**Rejected** for this study, but say so in the paper rather than leaving the choice
implicit.

---

## Leakage control — the part that is a contribution

`kfold_split.py` does not use `sklearn.model_selection.KFold`. The imagery is aerial nadir
capture of road junctions across three seasons, so **multiple frames of the same junction
are near-duplicates**. A random split puts some in train and some in val, and the val score
then measures memorisation — the canonical structured-data leakage failure (Roberts et al.
2017).

Instead:

- **Capture site is an indivisible group.** Unlocated images are singleton groups, so they
  stay free to distribute rather than all clumping together.
- **`verify_disjoint()` raises** if any site reaches two folds. Enforced, not assumed:
  **0 of the known capture sites span a fold boundary**.
- **Stratification is in the objective**, not a post-hoc diagnostic: `_deviation_delta`
  balances (season × foreground/background) image counts and per-class instance counts
  jointly, at w = 0.5, each term scaled by its own total so instances cannot dominate
  images.
- Achieved composition is written out — `data/folds/kfold_report.md` and
  `wacv/fig/dataset/table_kfold_composition.md` — including warnings for any empty
  stratum × fold cell, because an empty cell silently drops a term from any average taken
  over folds.

This is worth a paragraph in the paper. It is the difference between a number and a
believable number.

---

## The correction — and why it applies to a one-arm result

This is the part that is easy to get wrong, because it is usually taught as a two-arm
technique.

**The K fold scores are not independent draws.** Two things correlate them:

1. **Overlapping training sets.** At K = 5 any two folds' training sets share
   (K−2)/(K−1) = **75%** of their images, so two folds' models are far more alike than two
   models trained on independent samples.
2. **A shared evaluation set.** All K checkpoints are scored on the same 229 test images,
   so an image that happens to be hard is hard for every fold at once.

So the ordinary interval `mean ± t · s/√K` is **too narrow**, and a paper quoting it is
overconfident. Nadeau & Bengio (2003) — whose paper is titled *Inference for the
Generalization Error*, i.e. exactly this problem and not only the two-arm case — replace
1/K with (1/K + ρ) in the variance of the mean:

```
CI = mean ± t(K−1, 1−α/2) · s · sqrt(1/K + ρ)      ρ = n_val / n_train
```

For these folds ρ = 237.4 / 949.6 = **0.25**, which makes the corrected interval
**√(0.45/0.2) = 1.50×** wider than the naive one. `kfold_analysis.py` reports both, plus a
percentile bootstrap as a check on the normality assumption that five points cannot
support.

Two honesty notes the output carries in its own text:

- The correction models channel 1. **Channel 2 is not modelled**, so the corrected interval
  is better than naive and still, strictly, narrower than the truth.
- ρ = 0.25 is correct for **K = 5 and nothing else**. Rebuild the folds at a different K
  and it must be recomputed. `kfold.yaml` says so where the value lives.

---

## What *is* comparable at one arm

Two paired contrasts are reported, and neither needs a second training run, because both
compare **two readings of the same checkpoint**. The fold is a genuine block, so
differencing within fold is the correct design.

| Contrast | What it is | Why it is in scope |
|---|---|---|
| `head` | one2many (NMS) vs one2one (NMS-free), same weights scored twice | The NMS/NMS-free trade the paper already discusses, now with an error bar instead of a single-split gap. |
| `split` | fold-val minus test, per fold | The optimism of the selection statistic — a direct, quantified overfitting readout. |

Both get the same correction, a sign test with its attainable floor stated, and — when not
significant — the minimum effect the design *could* have resolved, so "no difference" stays
separable from "could not have seen one".

At K = 5 the sign test's smallest attainable two-sided *p* is 2·(½)⁵ = **0.0625**. It can
never reach 0.05. The output says so rather than letting a reader discover it.

---

## The recipe is read, not copied

`kfold_train.py` does **not** hold a copy of the training arguments. It reads
`train/train.yaml` and resolves the recipe the way `train.py` does — `common` minus the keys
`train.py` consumes, then the family overrides on top (`train/train.py:335-337`):

```
yolo26n.pt · batch 16 · MuSGD · epochs 100 · patience 100 · mosaic 0.5 · close_mosaic 0
```

A copied block would be right on the day it was written and silently wrong the first time
`train.yaml` changed, and a k-fold run against a drifted recipe produces a number that means
nothing and looks exactly like a number that means something.

`kfold.yaml`'s `overrides` block is the only deviation, and it is **checked**: anything
touching a recipe-critical key (optimizer, schedule, augmentation, resolution…) aborts the
run. Only runtime keys pass — currently `plots`, `cache`, `save_json`, `verbose`, none of
which change a metric. `--allow-recipe-drift` overrides deliberately and records the fact.

Verify before committing GPU time:

```bash
python kfold_train.py --dry-run
```

---

## What goes where in the paper

| Paper element | Source | Note |
|---|---|---|
| Dataset / splitting | `kfold_split.py`, `data/folds/kfold_report.md`, `wacv/fig/dataset/table_kfold_composition.md` | State the grouping rule and the 0-sites-spanning verification. Explain why random `KFold` was rejected. |
| Benchmark table (17 models) | `result/baseline/baseline_report.md` | Unchanged. Breadth, one split. Say it is one split. |
| **Headline number** | `result/kfold_results.md` | Mean ± sd **and the corrected 95% CI**, test split, `one2many`. Quote the interval when comparing to any other system. |
| Caption on that table | — | *"Each of the K models is trained on K−1 folds and evaluated on a single held-out test set common to all folds; the reported standard deviation is the sensitivity of the training procedure to the training partition, not out-of-fold dispersion."* Without this the table is misread. |
| Per-class results | `result/kfold_results.md` | Report intervals; do not rank on them — class instance counts are far smaller than the pooled test set. |
| NMS vs NMS-free | `head` contrast | Paired, corrected, with a CI. |
| Overfitting discussion | `split` contrast | The per-fold val−test gap, quantified. |
| Limitations | `result/kfold_results.md` §Scope | One arm, no comparison; K = 5 is low; 229 test images; the correction's unmodelled channel. State all four. |

### The sentence to write, and the one to avoid

> **Write:** "Cross-validated over five site-grouped folds, yolo26n reaches mAP50-95 of
> *m* (95% CI [*a*, *b*]) on a held-out test split common to all folds."

> **Avoid:** anything comparing two configurations. This design cannot support it, and the
> paired contrasts above are not an exception — they compare two *readings*, never two
> *recipes*.

---

## References

- Nadeau & Bengio (2003). Inference for the Generalization Error. *Machine Learning* 52(3), 239–281.
- Bouckaert & Frank (2004). Evaluating the Replicability of Significance Tests for Comparing Learning Algorithms. *PAKDD*.
- Roberts et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40(8).
- Ultralytics, *K-Fold Cross Validation* guide — <https://docs.ultralytics.com/guides/kfold-cross-validation/>
