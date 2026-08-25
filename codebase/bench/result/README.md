# Superseded results

Every file in this directory dated 2026-08-24 was produced by the previous
version of `bench.py` and must not be quoted. Two defects, neither visible in the
output at the time:

1. **The boards were not in comparable states.** The Orin Nano is recorded at
   9.58 ms on TensorRT and the Orin NX at 19.86 ms, which is backwards. Splitting
   the rows by the processor each backend actually uses separates perfectly:
   every GPU backend (TensorRT, TorchScript) favours the Nano and every CPU
   backend (ONNX, MNN, TensorFlow) favours the NX, as those two CPUs' clocks
   predict. A healthy CPU beside a slow GPU is a GPU clock symptom, but no power
   mode, clock state or thermal reading was recorded, so the run cannot be
   rescued after the fact. Supporting evidence that the NX was not in steady
   state: NCNN there returns 214.79, 67.03 and 252.78 ms for a byte-identical
   model.

2. **The precision columns are not precisions.** Ultralytics drops a flag a
   format does not declare in its `valid_args`, silently; NCNN accepts only
   `half`, ExecuTorch and TensorFlow GraphDef accept neither. The proof is in
   these files: for every format except TensorRT, the FP32, FP16 and INT8 rows
   carry identical mAP *and* identical export size, so one artifact was measured
   three times under three labels. Because the three passes always ran in the
   order FP32, FP16, INT8 in a single process, position in the sweep was read as
   a quantization result: on the Pi the INT8 pass is 30 to 55 percent faster than
   the FP32 pass for artifacts that are provably the same file. `NCNN INT8`
   69.40 ms is that artifact, and it reached the abstract as 14.41 FPS.

The current `bench.py` records the board state, refuses a precision the exporter
did not apply, hashes each export to catch a flag that applied and changed
nothing, isolates every pair in its own process, and shuffles pair order across
`--repeat` passes. It writes `<board>.json` and `<board>.md`; the JSON is the
source of record and keeps every individual pass beside the summary. Re-run each
board under a fixed power mode with settled clocks and take the paper's numbers
from those reports, not from the files listed above.
