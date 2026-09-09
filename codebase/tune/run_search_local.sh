#!/usr/bin/env bash
# Local stand-in for roihu/tune_optuna.sbatch's respawn loop.
#
#   codebase/tune/run_search_local.sh <worker-id> <gpu-id> [max-generations]
#
# tune.yaml's `optuna.worker.trials_per_process` (25) makes each process exit
# after that many trials so Ultralytics' module-level state (plot caches, LOGGER
# handlers) cannot accumulate across a whole study. On Roihu an sbatch loop
# respawns it; locally nothing does, so the worker would stop at 25 trials and
# look finished. This loop is that missing piece.
#
# The exit-code contract is tune_optuna.py's, not this script's:
#   0  -> recycled after trials_per_process; start a fresh process
#   3  -> EXIT_DONE, the global `trials` budget is met; stop
#   *  -> a real failure; stop and leave the logs alone
set -u
W=${1:?worker id}; G=${2:?gpu id}; MAXGEN=${3:-12}
cd "$(dirname "$0")/../.." || exit 1
LOG=codebase/run/tune-optuna/logs
mkdir -p "$LOG"
for gen in $(seq 1 "$MAXGEN"); do
  echo "[runner] worker $W gpu $G generation $gen $(date -Is)"
  CUDA_VISIBLE_DEVICES=$G .venv/bin/python codebase/tune/tune_optuna.py --worker "$W" \
      >> "$LOG/worker$W.log" 2>&1
  rc=$?
  echo "[runner] worker $W generation $gen exited rc=$rc"
  case $rc in
    3) echo "[runner] worker $W: global budget met, stopping"; exit 0 ;;
    0) ;;                       # recycled, loop again
    *) echo "[runner] worker $W: FAILED rc=$rc -- stopping, see $LOG/worker$W.log"; exit "$rc" ;;
  esac
done
echo "[runner] worker $W: hit the $MAXGEN-generation cap without EXIT_DONE"
exit 1
