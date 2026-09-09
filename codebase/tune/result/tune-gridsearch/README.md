# Local grid search around trial 89

**Objective.** After three independent global searches (GA, TPE, Ray+ASHA --
`stage2b.md`) all found no configuration beating the tuned recipe by more than
this project's own measurement noise (`todo.md`, FINAL status 2026-09-09), this
runs the "old school" method -- a fixed, exhaustive grid, not an adaptive
sampler -- as a fourth, independent check, and as the concrete instance of
`todo.md`'s Literature-check recommendation #3: "do local RSM around trial 89
rather than another wide search." A grid rather than a quadratic RSM design,
for the same reason and evidence base; see `tune_gridsearch.py`'s docstring for
the full argument.

**Configuration.**

- 3 factors, 3 levels each, 27 points total: `bgr` in {0.0, 0.00088, 0.30},
  `momentum` in {0.85, 0.895, 0.937}, `translate` in {0.0, 0.151, 0.35}. Chosen
  as the three of the seven screened factors with the most convergent evidence
  across GA/TPE/Ray (`tuning.md` §2a-post) -- `translate` is the only factor
  that agrees in sign with the PB screen and all three searches; `momentum` is
  fANOVA's #2 factor; `bgr` is the PB screen's only SME-significant factor and
  the one GA's premature convergence never re-sampled away from 0.
- The other four of the seven screened factors (`lr0`, `flipud`, `degrees`,
  `mosaic`) held fixed at trial 89's exact values
  (`run/tune-optuna/RoadSight-optuna-yolo26n-musgd-screened/selected.yaml`).
- The middle level of each grid factor IS trial 89's exact value, so the centre
  cell of the cube reproduces trial 89.
- Objective identical to the TPE search's: 5-fold mean of the last 10 epochs'
  mAP50-95 (`optuna.objective` in `tune.yaml`), via the same
  `fold_datasets`/`train_one`/`score_curve` `tune_optuna.py` uses.
- Run 2026-09-09, seed 0, deterministic=true, split across both local RTX 6000
  Ada cards (`--shard 0/2` / `--shard 1/2`), ~6 GPU-hours wall (12.2 GPU-hours
  total), 27/27 points complete, no failures.

**Result.**

The centre cell reproduced **0.42349** -- bit-identical to trial 89's recorded
search-seed value, confirming this script's training pipeline matches
`tune_optuna.py`'s exactly. It is also the **best cell in the entire grid**:
no other combination of `bgr`/`momentum`/`translate` beats it, and the
runner-up (0.42304, at `translate: 0.35`) differs by only -0.00045 -- an order
of magnitude below the fold-mean noise floor (0.0088). Full sorted table via
`python tune_gridsearch.py --summarize`.

| bgr | momentum | translate | J | fold_sd |
|---|---|---|---|---|
| 0.0009 | 0.8950 | 0.1508 | **0.42349** | 0.03045 |
| 0.0009 | 0.8950 | 0.3500 | 0.42304 | 0.04319 |
| 0.0000 | 0.8950 | 0.3500 | 0.42167 | 0.03785 |
| 0.0000 | 0.9370 | 0.0000 | 0.41982 | 0.03384 |
| 0.3000 | 0.8500 | 0.1508 | 0.41706 | 0.03492 |
| ... | | | | (23 more rows, all <= 0.4167) |
| 0.3000 | 0.8950 | 0.3500 | 0.40497 | 0.03568 |

**Conclusion.** A fixed, exhaustive local design -- immune to the
sampler-concentration failure mode `tuning.md` §2.1-2.2 documents for the
genetic tuner, and to the uneven exploration `todo.md` §2a-post item 4 measures
for GA/TPE/Ray -- still finds nothing past noise in this neighbourhood. This is
a fourth independent method agreeing with the project's FINAL status: trial 89
is not distinguishable from the optimum this search space can locate at this
project's noise floor, and it does not appear to be a local optimum with a
better point hiding nearby along these three axes either.

**Artifacts.** `grid_results.jsonl` (one record per point: hyp, J, per-fold
scores, fold sd), `points/<point>/fold_*/{args.yaml,results.csv}` (per-fold
training curves; checkpoints deleted after scoring, `--keep-weights` was not
passed). Raw stdout logs (`logs/shard*.log`) are not tracked -- terminal
progress-bar noise, matched by the repo's `*.log` ignore rule.

**Caveats.** Three factors, not seven -- this does not rule out an
improvement along `lr0`/`flipud`/`degrees`/`mosaic` or in their interactions
with the three grid factors, only in the 3-D neighbourhood explored here. The
grid is unpruned and un-replicated (single seed, matching the search seed
trial 89 was selected on), so per `todo.md` Stage 3's own bar, a cell that
*had* cleared the noise floor would still need replication at an independent
seed before being reported as a result -- none did, so that step does not
apply here.
