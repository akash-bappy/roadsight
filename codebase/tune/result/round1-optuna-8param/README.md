# Optuna search results — `RoadSight-optuna-yolo11s`

Fold-averaged hyperparameter search, yolo11s, run on CSC Roihu 2026-08-27
(job array `888654`, 8x GH200). Produced by `tune/tune_optuna.py`; see
`../../../roihu/optuna_search.md` for the method and `../../tuning.md` for the prior
genetic-tuner analysis this is a response to.

## Objective

    J(theta) = (1/5) sum_{k=1..5} (1/10) sum_{e=92..101} mAP50-95(theta; fold k, epoch e)

i.e. **the mean over 5 site-grouped folds of the mean mAP50-95 across the final
10 training epochs** (`objective.mode: folds`, `reduce: mean_last_n`,
`last_n: 10`, 101 epochs per fold-train). Both averages exist to fight noise:
the fold mean cuts site-to-site variance (FOLD_STD 0.0196 -> 0.0088 at K=5), the
epoch mean removes the upward bias of Ultralytics' default `best`, which takes a
MAX over epochs and so systematically rewards a lucky epoch. Site-grouped folds
mean no site appears in both train and val within a fold.

## Headline

| | |
|---|---|
| trials | 143 (90 complete, 53 pruned) |
| fold-trains run | 510 (vs 715 unpruned — pruning saved 29%) |
| best objective | **0.43041** (trial 129), 5-fold mean of the mean over the final 10 epochs |
| cost | 50.7 GPU-h ≈ 10,138 BU |

**The search demonstrably worked.** `n_startup_trials: 32` means trials 0-31 are
pure random sampling and 32+ are TPE-guided, which is a natural experiment.
Comparing fold-0 scores (available for *every* trial, pruned or not, so
survivorship cannot bias it):

    random phase  fold-0 mean 0.39303
    TPE phase     fold-0 mean 0.41398   shift +0.02095
    permutation test, 20,000 shuffles:  p = 0.0022

Compare `tuning.md` §2.1, which permutation-tested the stock genetic tuner on
this dataset at **p = 0.503 and p = 0.988** — indistinguishable from a random
reordering of its own trials. Same dataset, same test, opposite outcome.

Note the *first* version of this comparison used COMPLETE trials only and gave
p = 0.0000. That was confounded: pruning was inactive early (24% cut rate) and
active late (46%), so the TPE phase's survivors were a filtered subset. The
fold-0 figure above is the honest one. Do not quote the p = 0.0000.

**Parameter importance is now resolvable**, where §2.3 found no gene with a
detectable effect at 25 genes:

    fanova:  lr0 0.538   degrees 0.237   scale 0.147   warmup_epochs 0.029
             mosaic 0.027   weight_decay 0.012   cls 0.007   box 0.003

**Fold 3 is consistently harder** — 0.3804 against ~0.435 for the other four,
averaged over the top-10 trials. That is site heterogeneity in the k-fold split,
not noise, and it is the largest single term in `fold_std`.

## Files

| file | contents |
|---|---|
| `trials.csv` / `.json` | one row per trial: state, value, per-fold scores, fold_std, duration, all 8 params, and the running fold means the pruner acted on. **Pruned trials included** — they are 37% of the search and precisely the low end; excluding them biases any analysis. Their per-fold scores are reconstructed exactly from the running means (verified to 5e-7). |
| `all_curves.json` | per-epoch mAP50-95 for all 510 fold-trains, 101 epochs each, keyed by trial |
| `study_summary.json` | fANOVA + PedANOVA importances, best trial, value distribution |
| `best_hyperparameters.yaml` | the winning config, ready to train from |
| `journal.log` | the full Optuna study. Self-contained and portable: copy it elsewhere, keep the study name identical, and the search resumes with TPE warm-started from all 143 trials. |
| `best_model/` | trial 129's five fold checkpoints, `trial129_fold{0..4}.pt` |

`*.pt` is gitignored, so `best_model/` exists on disk but is **not** in version
control. Copy it somewhere durable — `/scratch` has a 180-day cleanup.

## A caveat on `best_model/`

None of those five checkpoints trained on the full training split; each saw 4/5
of it. **The result of this search is the configuration, not any one checkpoint.**
For a deployable model run

    python3 tune/tune_optuna.py --verify

which retrains `best_hyperparameters.yaml` once on the full train split and scores
val and test. That number, not 0.43041, is the one to report — the search's own
best value is upward-biased by best-of-N selection over a noisy objective
(expected bias ~0.026 at K=5, N=143; see `../../../roihu/optuna_search.md` §2).

Also note the top five trials span 0.4242-0.4304 against a `fold_std` of
0.021-0.035 — they are **statistically indistinguishable from one another**.
Treat "trial 129 is the best" as "trial 129 is in the top group".

## Reproducing the W&B view

143 runs, one per trial, group `RoadSight-optuna-yolo11s`, project of the same
name. All carry the full 8-parameter config and per-fold score history; the 90
with an `objective` summary key are the completed trials. Runs are written
**offline** on the compute nodes (no egress) and uploaded by
`roihu/wandb_sync.sh` from a login node — W&B is never live during a search.
