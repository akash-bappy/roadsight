# 3. Final selection and evaluation

Not yet run. This stage replicates the TPE finalist group, selects one
configuration, retrains it on the full training split, and opens the held-out
test split once. See [`../../todo.md`](../../todo.md#3-final-selection-and-evaluation).

Three steps, once stage 2 has finished:

    python tune/tune_optuna.py --replicate            # GPU. Top-5 configs at a second seed.
    python tune/tune_optuna.py --replication-table    # CPU. Rebuild the selection table.
    python tune/tune_optuna.py --verify --params run/tune-optuna/<study>/selected.yaml

The selection rule is predeclared: the mean over both seeds, ties to the smaller
pooled standard deviation -- not the best single run of the ten. `--verify` takes
the selected configuration explicitly, because after replication the selected one
and the study maximum are not guaranteed to be the same configuration.
