# Protocol comparison: this implementation vs the Ultralytics K-fold guide

Scope note: this study cross-validates the **baseline recipe only**. Hyperparameter tuning
is out of scope, so there is no second arm and no comparative claim. An earlier revision of
this document compared a tuned-vs-untuned paired design; that material is gone along with
the script it described. What remains here is the protocol comparison and the statistical
derivations, both of which still apply.

See [`README.md`](README.md) for the design trade-offs and what goes in the paper. This
file is the reference: what the Ultralytics guide does, where this implementation departs,
and why.

Reference: <https://docs.ultralytics.com/guides/kfold-cross-validation/>

---

## 1. Side by side

| Axis | Ultralytics guide | This implementation |
|---|---|---|
| Splitter | `KFold(n_splits=5, shuffle=True, random_state=20)` | Greedy scored assignment, largest-group-first, seeded tie-break (`kfold_split.py`) |
| Grouping | **None** — images of one scene can straddle train and val | Capture site indivisible; `verify_disjoint()` **raises** on any site reaching two folds |
| Stratification | **Not in the splitter.** Post-hoc only: a val/train class-ratio table (`ratio = val_totals / (train_totals + 1e-7)`) you eyeball | **In the objective.** `_deviation_delta` balances (season × fg/bg) image counts and per-class instance counts jointly at w = 0.5, each scaled by its own total |
| Materialisation | `{split}_train.txt` / `{split}_val.txt` path lists + per-fold yaml | Relative symlink trees; `fold_i/` is a drop-in replacement for `data/` |
| Test split | Held out — "leaving the test split untouched" | Held out — 229 images in no fold, and **every fold's checkpoint is scored on it** |
| Evaluated on | The fold's own val | Held-out test (headline) **and** fold-val, the latter flagged `selection_statistic: true` |
| Heads | One | Both YOLO26 heads per fold, fresh model reload per pass |
| Aggregation | **None.** Stops at `results[k] = model.metrics` | Mean, sd, corrected CI, naive CI, bootstrap, per class, per head, by-fold / by-seed |
| Statistics | None | Nadeau–Bengio corrected *t*, paired within-fold contrasts, exact sign test with its floor, MDE |
| Composition record | `kfold_label_distribution.csv` | `kfold_report.md` + `.json` in the fold tree, plus the paper's composition table, with empty-cell warnings |

**What the guide is.** A clear, runnable tutorial. It is honest about its own scope — it
says k-fold earns its cost on "small, noisy, or highly variable" datasets and that "for
large, diverse datasets, a well-constructed train/val/test split is usually sufficient".
It does not claim to be an evaluation protocol, and should not be cited as one.

**The one idea worth taking.** The per-fold label-distribution check. `kfold_report.md`
already does a stricter version — per-fold images, groups, background count, season split,
per-class instances, plus a stratum × fold matrix with warnings.

---

## 2. Why random `KFold` is wrong for this dataset

The dataset is aerial nadir imagery of road junctions captured across summer, winter and
autumn. **Several frames of the same junction are near-duplicates.** `KFold(shuffle=True)`
assigns images independently, so a junction's frames are split across train and val, and
the val score partly measures memorisation rather than generalisation. This is the standard
structured-data leakage failure (Roberts et al. 2017).

`kfold_split.py` makes the capture site the unit of assignment, and enforces it:

```python
spanning = {site: sorted(f) for site, f in sites.items() if len(f) > 1}
if spanning:
    raise SystemExit(f"site leakage across folds: {spanning}")
```

Raising rather than warning, because a site spanning a boundary is the exact failure the
grouping exists to prevent and a warning would be read past. Verified result: **0 known
capture sites span a fold boundary**, over 1187 pooled images in 5 folds.

Cost of the grouping: fold sizes are not exactly equal (224–244 val images, 18.9%–20.6%),
because groups are indivisible. That is the correct trade and worth one sentence in the
paper.

---

## 3. The design departure worth explaining in the paper

The guide scores each fold's model on **that fold's val set** — ordinary cross-validation.
This implementation scores **all K checkpoints on one common held-out test split**.

That is a different estimator:

| | Ordinary OOF K-fold | This design |
|---|---|---|
| Each model evaluated on | its own fold's val | the same 229 test images |
| The K numbers are | samples of K *different* quantities (each fold has its own difficulty) | samples of **one** quantity |
| Their spread measures | model noise **+** fold difficulty, confounded | sensitivity of the procedure to the training partition |
| Data spent | the test split is consumed | the test split stays untouched by training |

Fold difficulty is not a small term here. Across the arms measured in
`tune/result/arms/arms.jsonl`, fold 3 scores 0.327–0.367 while the other four sit at
0.381–0.423 — a spread several times the size of the effects anyone wants to detect. Under
OOF that variation lands in the reported standard deviation and cannot be separated from
model noise. Under this design it does not appear at all, because every model faces the
same test images.

**The cost:** it is not what "5-fold cross-validation" denotes to most readers, so the
caption must say what was done. See `README.md` for the wording.

---

## 4. The correction, derived

### Why the naive interval is wrong even with one arm

The K fold scores are not independent. Two channels:

1. **Training-set overlap.** At K = 5, two folds' training sets share (K−2)/(K−1) = **75%**
   of their images.
2. **Shared evaluation set.** All K checkpoints see the same 229 test images, so per-image
   difficulty is common to all K scores.

Positive correlation means `Var(mean) > s²/K`, so `mean ± t·s/√K` is too narrow.

### The fix

Nadeau & Bengio (2003), *Inference for the Generalization Error*, replace 1/K with
(1/K + ρ), where ρ = n_test/n_train is the resampling ratio governing the overlap:

```
Var(mean) ≈ (1/K + ρ) · s²
CI        = mean ± t(K−1, 1−α/2) · s · sqrt(1/K + ρ)
```

For these folds, from `data/folds/kfold_report.json` (mean val 237.4, mean train 949.6):

```
ρ          = 237.4 / 949.6      = 0.2500
widening   = sqrt(0.45 / 0.20)  = 1.5000
```

The corrected interval is **50% wider** than the naive one. On a paired difference the same
factor shrinks *t* by 1/1.5 = 0.667, which at K = 5 is routinely the difference between
*p* < 0.05 and *p* > 0.1 — it is not a rounding detail.

### What it does not fix

The correction models channel 1 only. Channel 2 — the shared test set — is unmodelled, so
the corrected interval is an improvement on the naive one and still narrower than the truth.
`kfold_analysis.py` states this in its output rather than implying exactness.

`ρ = 0.25` is correct for **K = 5 and nothing else.** Rebuild the folds at another K and
recompute it; `kfold.yaml` carries the value and the warning together.

### Why the sign test cannot be the fallback

The usual distribution-free escape has a hard floor. With n = 5 blocks the smallest
attainable two-sided *p* is

```
2 · (1/2)^5 = 0.0625
```

achieved only by a clean 5/5 sweep. **At K = 5 a sign test can never reach 0.05.** Quoting
its one-sided 0.03125 instead is choosing a tail to get a number. `sign_test()` returns both
tails and `min_attainable_two_sided_p` beside them so the limit is visible in the output.

### Power, not just significance

At K = 5 most non-significant results are underpowered rather than null, and the two are
routinely conflated. `paired()` returns `mde` — the smallest effect the design could have
resolved — so the report can say *"could only have seen |Δ| > x, observed y"* instead of
"no significant difference". If a future study needs more resolution, repeated CV is the
lever: at s_d = 0.025, 1×5 resolves 0.047, 3×5 resolves 0.030, 5×5 resolves 0.028.

---

## 5. Implementation notes worth keeping

- **The recipe is read from `train.yaml`, never copied.** `resolve_recipe()` reproduces
  `train.py`'s own precedence (`common` minus `_CONSUMED`, then family overrides) and
  imports `train.py`'s sets rather than restating them, so a change there cannot silently
  stop applying here. `--dry-run` prints the resolved arguments.
- **`overrides` is checked against `_RECIPE_CRITICAL`.** Anything touching optimizer,
  schedule, augmentation or resolution aborts the run; only runtime keys pass.
  `--allow-recipe-drift` overrides deliberately and records it.
- **Two data yamls at eval.** Fold yamls have no `test:` key, so routing test through one
  would silently fall back to the fold's val images and produce K numbers comparable to
  nothing. `test` is scored against `data/data.yaml`, `val` against the fold.
- **Fresh model per head.** Toggling `end2end` on the in-memory post-training model and
  re-validating raises `KeyError('feats')`.
- **Batch is recorded per fold.** A fold that quietly OOM-halved is not the same
  configuration, and its score would sit in the sd looking like data variance. The analysis
  warns if the K runs did not all use one batch.
- **Statistics and reporting live in one file.** Splitting "compute the number" from
  "report the number" across two modules is how a project ends up with two definitions of
  one quantity and no way to tell which a table came from.

---

## References

- Nadeau & Bengio (2003). Inference for the Generalization Error. *Machine Learning* 52(3), 239–281.
- Dietterich (1998). Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms. *Neural Computation* 10(7).
- Bouckaert & Frank (2004). Evaluating the Replicability of Significance Tests for Comparing Learning Algorithms. *PAKDD*.
- Roberts et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40(8).
- Ultralytics, *K-Fold Cross Validation* guide — <https://docs.ultralytics.com/guides/kfold-cross-validation/>
