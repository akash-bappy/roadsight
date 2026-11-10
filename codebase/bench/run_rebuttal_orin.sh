#!/usr/bin/env bash
# Rebuttal R1.5: our own Jetson Orin NX measurement of RT-DETR-l (the paper cites third-party
# TensorRT figures). Run ON the Orin NX, after the board setup in codebase/readme.md:
#
#   sudo nvpmodel -m 0          # MAXN SUPER, as the paper's edge table
#   cd ~/roadsight/codebase/bench && bash run_rebuttal_orin.sh
#
# Needs bench/rtdetr-l.pt: the Table 3 RT-DETR-l checkpoint (run/recipe/rtdetr-l/rtdetr-l/
# weights/best.pt on the RTX 6000, git-ignored; copy it over). Checked by sha256 below.
#
# What it runs (bench.py pins the clocks itself and asks for sudo):
#   1. anchor: YOLO26n (bench/best.pt), TensorRT FP16. The paper's edge table measured
#      10.195 ms end to end on this board; this checks today's board state matches.
#   2. RT-DETR-l, Table 3 checkpoint: PyTorch FP32 and TensorRT FP32/FP16/INT8.
#   3. summary.md: end-to-end latency, FPS, power, test mAP, the 30 FPS criterion, ratio to YOLO26n.
# Results go to result/rebuttal-orin-nx/ (the paper's result/orin-nx.json is not touched).
# Re-running resumes: pairs that already have a row are skipped (bench.py --no-resume to redo).
# Expect 1 to 2 h, mostly TensorRT engine builds; INT8 calibration on RT-DETR may fail, which is
# recorded as a row, not fatal.
#
#   FORCE=1 bash run_rebuttal_orin.sh      # skip the board / power-mode checks
set -euo pipefail
cd "$(dirname "$0")"
OUT=result/rebuttal-orin-nx
RTDETR=rtdetr-l.pt
RTDETR_SHA=9990918ae7feb34f2941fcc535941d08c4203ef340bb690d6e56d62ba0dae3c7
YOLO_SHA=72ac7da2012bbd808c0e86db226f76c30cf6dccc48d54bfb8f0b9d1af43cf6fc
PY=${PY:-python3}
die() { echo "ERROR: $*" >&2; exit 1; }

# ---- preflight
model=$(tr -d '\0' </proc/device-tree/model 2>/dev/null || echo unknown)
echo "Board: $model"
if [[ "${FORCE:-0}" != 1 ]]; then
  [[ "$model" == *"Orin NX"* ]] || die "not an Orin NX ($model); FORCE=1 to run anyway"
  mode=$(nvpmodel -q 2>/dev/null | head -1 || true)
  echo "Power mode: $mode"
  [[ "$mode" == *MAXN* ]] || die "power mode is not MAXN (paper: MAXN SUPER). Run: sudo nvpmodel -m 0"
fi
[[ -f $RTDETR ]] || die "missing bench/$RTDETR (copy run/recipe/rtdetr-l/rtdetr-l/weights/best.pt here)"
echo "$RTDETR_SHA  $RTDETR" | sha256sum -c --quiet || die "$RTDETR is not the Table 3 RT-DETR-l checkpoint"
echo "$YOLO_SHA  best.pt" | sha256sum -c --quiet || die "best.pt is not the paper's edge checkpoint"
n=$(ls ../data/test/images | wc -l); [[ $n == 229 ]] || die "../data/test/images has $n images, expected 229"
$PY -c "import tensorrt, ultralytics; print('tensorrt', tensorrt.__version__, '| ultralytics', ultralytics.__version__)" \
  || die "tensorrt/ultralytics not importable with $PY"
mkdir -p "$OUT"
{ date -u; echo "$model"; nvpmodel -q 2>/dev/null || true; $PY -m pip freeze 2>/dev/null; } > "$OUT/env.txt"

# ---- 1. anchor (YOLO26n, TensorRT FP16)
$PY bench.py --model best.pt --formats engine --precisions 16 --out "$OUT/anchor-yolo26n" \
  2>&1 | tee -a "$OUT/run.log"

# ---- 2. RT-DETR-l
$PY bench.py --model "$RTDETR" --formats - engine --precisions 32 16 8 --timeout 7200 \
  --out "$OUT/rtdetr-l" 2>&1 | tee -a "$OUT/run.log"

# ---- 3. summary
$PY rebuttal_summary.py "$OUT" | tee "$OUT/summary.md"
tar czf "rebuttal-orin-nx-$(date +%Y%m%d).tar.gz" --exclude='*.engine' --exclude='*.onnx' --exclude='*.cache' \
  -C result rebuttal-orin-nx
echo "done: $OUT/summary.md and bench/rebuttal-orin-nx-*.tar.gz (copy back, or git add $OUT)"
