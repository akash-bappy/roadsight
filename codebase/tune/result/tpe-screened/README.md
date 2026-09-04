# 2. TPE over the screened factor set

Study `RoadSight-optuna-yolo11s-screened`, journal under
`/scratch/project_2020497/tune-optuna/`. Search space is stage 1's active set
([`../pb-screening-v2/active_factors.yaml`](../pb-screening-v2/active_factors.yaml)).
The 229-image test split was never opened; only stage 3 may.

Two submissions against ONE study -- the second resumed the first from its
journal, which is why they share a trial numbering and a best.

| | Run A (job 955966) | Run B (job 964527) | Total |
|---|---|---|---|
| Date | 2026-08-30 | 2026-08-31 | |
| Trials | 115 (75 complete, 40 pruned) | 150 (70 complete, 80 pruned) | **265** (145 / 120) |
| Fold-trains | 420 | 430 | 850 vs 1325 unpruned (**36% saved**) |
| Folds/trial | 3.65 | 2.87 | 3.21 |
| Cost | 41.9 GPU-h ~8,375 BU | 42.6 GPU-h ~8,524 BU | 84.5 GPU-h **~16,899 BU** |
| Best found | **0.42586** (trial 88) | 0.41983 (trial 225) | 0.42586 |
| Failures | 0 | 0 | 0 |

Objective: mean over 5 site-grouped folds of the mean of the last 10 epochs,
mAP50-95. Budget `trials: 250` counted as COMPLETE+PRUNED; 265 is the 16-worker
overshoot -- `MaxTrialsCallback` stops *starting* trials, in-flight ones finish.

## Result

**Trial 88, 0.42586.** Median 0.40144, so best-minus-median is 0.0244 against a
`FOLD_STD/sqrt(5)` = 0.0088 noise floor: the search did separate a winner from
its own middle, which the genetic tuner in [`../../tuning.md`](../../tuning.md)
§2.2 never managed.

    bgr 0.0439   cls 0.3323   degrees 38.36   hsv_v 0.8485
    lr0 0.0012833   momentum 0.7505   translate 0.0018
    folds: 0.4603 0.4266 0.4452 0.3717 0.4256   std 0.0335

fANOVA importance: `lr0` **0.785**, `bgr` 0.113, everything else <= 0.040.

## Four things to read before using this

**Run B bought confirmation, not improvement.** 150 additional trials -- more than
the original budget, ~8,500 BU -- did not beat trial 88. Run B's own best
(0.41983) is 0.0060 *below* it. On an objective this flat that is the expected
outcome, not a malfunction: it is `tuning.md` §2.2's best-of-N behaviour, where
the running maximum stops moving once the space is exhausted. The useful reading
is that the search had already converged at ~115 trials, and 0.42586 should now
be treated as the ceiling of this factor set rather than a point still improving.

**The study value is NOT comparable to the baseline.** The untuned yolo11s
recipe scores **0.44531 mAP50-95 on TEST** (0.43962 on val) --
`result/recipe_eval_table.csv`, mirrored into `run/recipe/yolo11s/eval.json` so
`--verify` can read it. Test scoring *above* val is worth noting: the usual
"val is optimistic" assumption does not hold for this model on this dataset.
That test figure, not the val one, is what stage 3 has to beat. The baseline is a
*best-epoch* score on a *fixed split*. This objective is a
*last-10-epoch mean* over *five site-grouped CV folds*. Both differences push the
same way. Measured on trial 88's own curves, the estimator half is **+0.0090**
(best-epoch mean over folds = 0.4341 vs the 0.4251 recorded here); the data half
-- site-grouped folds hold out whole locations, and fold 3 scores 0.372 against
fold 0's 0.460 -- is unmeasured. Do not report either number as "beat/did not
beat the baseline". Stage 3 `--verify` is the only step that produces a
comparable figure.

**Only `lr0` is a finding.** At 0.785 fANOVA against <=0.113 for the rest, the
other six factors are flat directions and their fitted values are not results:
five of seven sit against a range boundary (`degrees` 38.4 of 45, `hsv_v` 0.849
of 0.9, `momentum` at the 0.70 floor, `translate` at the 0.0 floor, `bgr` near
0). That is TPE drifting where the objective is flat. `bgr` rising from 0.049 to
0.113 between runs, while `degrees` fell from 0.029 to 0.009, is the same
instability `tuning.md` §2.3 diagnoses as false positives trading places.

**It still has not beaten the pre-screen space.** Round 1
(`RoadSight-optuna-yolo11s`, 143 trials over 8 unscreened factors, kept on
scratch) reached **0.43041**. The 0.0046 gap is about half of sigma_5, so the two
are indistinguishable -- but 265 screened trials did not improve on 143
unscreened ones. Round 1's winner used `box` 16.3, `scale` 0.85, `mosaic` 0.156,
far from the `train:` defaults this space pins them at. Consistent with the PB
screen having dropped factors carrying real but sub-resolution effect, exactly
the caveat `todo.md` §1 records.

## Pruning behaved differently between the runs, and it is worth knowing why

Run A saved 27%, run B 38%. `pruner.n_startup_trials: 15` counts *completed*
trials, so at 16-way width the first ~31 trials of run A were unprunable by
construction. Run B inherited 75 completed trials from the journal and pruned
from its first trial onward -- 2.87 folds/trial against 3.65. **At high worker
width the realized saving is a function of how much history the study already
has**, so a cold start costs materially more per trial than a resume.

## Files and state

`trials.csv` / `trials.json` -- all 265 trials, **pruned included** (excluding
them biases the observed search distribution). `study_summary.json` --
importances, best trial, fold scores. `best_hyperparameters.yaml` -- trial 88, in
the filename Tuner writes so downstream provenance checks read it unchanged.

Stage 3 top-5 by value: trials **88, 225, 106, 164, 65** (225 and 164 are run B
entrants -- the extension changed the finalist set even though it did not change
the winner). All five have their 5 fold checkpoints on scratch.

`--finalize` was run with `cleanup: false`, so **nothing has been deleted**: all
145 complete trials keep their weights, 31 GB. Stage 3 `--replicate` needs only
the top 5; running `--finalize` against the real `tune.yaml` (`cleanup: true`,
`keep_top_k: 5`) reclaims the rest.
