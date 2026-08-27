# Tuning results

One directory per search round. Each is self-contained: its `README.md` states
the objective, the result, and the caveats that apply to *that* round's numbers,
so a round can be read, cited, or deleted without reference to the others.

    roundN-<name>/
      README.md      what was searched, what came out, what not to quote
      study/         trials.csv|json, study_summary.json, best_hyperparameters.yaml, journal.log
      curves/        all_curves.json -- per-epoch metric for every fold-train
      model/         checkpoints (gitignored: *.pt)

| round | status | what it establishes |
|---|---|---|
| [`round1-optuna-8param`](round1-optuna-8param/) | **complete** (2026-08-27) | TPE beats random at p = 0.0022 on a fold-averaged objective; `lr0` dominates (fANOVA 0.538). 143 trials, 50.7 GPU-h. |
| [`round2-pb-screening`](round2-pb-screening/) | planned | which of 25 hyperparameters are active, by Plackett-Burman screening |
| [`round3-optuna-screened`](round3-optuna-screened/) | planned | TPE over only the active set from round 2 |

Plan for rounds 2-3: [`../next_steps.md`](../next_steps.md).

## Conventions that hold across rounds

**Pruned trials are kept** in `trials.csv`. They are a third of the search and
precisely its low end; dropping them biases any analysis that reads the file.
Their per-fold scores are reconstructed from the running means the pruner saw.

**`study/journal.log` is the portable study.** Copy it anywhere, keep the study
name identical, and the search resumes with TPE warm-started from every trial.

**Checkpoints are gitignored** (`*.pt`). `model/` exists on disk but not in git,
and `/scratch` has a 180-day cleanup -- copy anything you need to keep.

**Never quote a round's own best value as the model's accuracy.** It is
upward-biased by best-of-N selection over a noisy objective. Run `--verify`,
which retrains on the full train split and scores val and test.
