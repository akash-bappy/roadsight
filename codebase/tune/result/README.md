# Tuning results

One self-contained directory per stage. Each README must state the objective,
configuration, result, artifacts, and caveats that apply to that stage.

    pb-screening/
    tpe-screened/
    final/

| Stage | Status | Purpose |
|---|---|---|
| [`pb-screening`](pb-screening/) | implemented, not run | Screen all 25 candidate hyperparameters with a 32-run Plackett-Burman design. |
| [`tpe-screened`](tpe-screened/) | blocked by PB | Optimise only the active PB factors with TPE and five-fold scoring. |
| [`final`](final/) | blocked by TPE | Replicate the top group, select one configuration, retrain, and evaluate the held-out test split. |

Plan and implementation checklist: [`../todo.md`](../todo.md).

## Conventions

- PB and TPE never use the held-out test split for a decision.
- Pruned TPE trials remain in exported tables; removing them biases analysis.
- A study's own best value is not model accuracy. It is selected from many noisy
  candidates and is upward-biased.
- Checkpoints are gitignored. Every retained checkpoint needs explicit durable
  storage and recorded provenance.
- Only `final/` contains the reportable held-out test result.
