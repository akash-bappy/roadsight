**To:** servicedesk@csc.fi
**Subject:** Request for additional GPU billing units — project_2020497 (BISG_RoadSight)

Dear CSC Service Desk,

I would like to request **20,000 additional GPU billing units** for project
**project_2020497 (BISG_RoadSight)**, which uses Roihu's `gpumedium` partition.

**Current status.** Our GPU allocation is 11,000 BU. Please note that the
balance shown by `csc-projects` (492 used / 10,508 remaining) has not yet caught
up with our most recent job: array job **888654**, 8 tasks on `gpumedium`,
**50.7 GPU-hours total, all COMPLETED**, which accounts for approximately
**10,138 BU**. Our effective remaining balance is therefore around **370 BU**,
not 10,508. I wanted to flag this discrepancy explicitly rather than have the
figures appear inconsistent.

**Research context.** The project develops a road-object detector for aerial
drone imagery (977 nadir frames, 3 classes) based on YOLO11s. The completed work
established that hyperparameter tuning on a single validation split is too noisy
to be meaningful on a dataset of this size, and that a cross-validated objective
resolves the problem: our search over 143 trials produced a statistically
significant improvement over random sampling (permutation test, p = 0.0022),
where the framework's default tuner did not (p = 0.50 and p = 0.99).

**What the requested units would fund.** The objective of the next phase is to
determine the optimal training configuration for the detector using a two-stage
experimental design — Plackett–Burman screening to identify which of 25 training
hyperparameters actually affect accuracy, followed by Bayesian (TPE)
optimisation over only those that do — with every candidate configuration scored
by 5-fold site-grouped cross-validation.

| Stage | Compute | GPU BU |
|---|---|---|
| Calibration and smoke tests | — | 500 |
| 1. Plackett–Burman screening, 25 factors, 32 runs × 5 folds | 160 training runs | 3,200 |
| 2. TPE optimisation, 100 trials × 5 folds | 500 training runs | 9,950 |
| 3. Seed replication of top configurations | 25 training runs | 500 |
| 4. Final training and held-out test evaluation | ~10 training runs | 200 |
| **Subtotal** | | **14,350** |
| Contingency (20%) | | 2,870 |
| **Total requested** | | **~17,200** |

I am requesting 20,000 rather than 17,200 to retain margin for a partial second
optimisation round, which would be necessary if the screening stage materially
changes the set of active hyperparameters. I would rather state that openly than
distribute the difference across the stages above.

**Basis for the estimate.** The unit cost is measured rather than projected.
Across the 510 training runs of job 888654 on GH200 nodes, the cost per training
run was **19.9 BU** (5.96 min), confirmed by two independent measurements —
Slurm wall-clock accounting and our own per-trial timing — which agree to within
1%. The 5-fold cross-validation is the largest cost multiplier in the request:
it is what makes one candidate configuration cost five training runs rather than
one, and it is also what makes the results statistically defensible on a dataset
of this size.

I am happy to provide the full cost analysis, job accounting, or search results
if that would be useful.

Best regards,
Akash Shingha
project_2020497 (BISG_RoadSight)
