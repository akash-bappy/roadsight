# Provenance of the withdrawn 2026-08 sweeps

**Status.** The current source of record is the 2026-09-18/19 sweep:
`orin-nano.*`, `orin-nx.*` and `raspberry-pi-5.*`, all three from checkpoint
`model_md5 7dc03b7f...` under the fixed protocol. Quote those. This document
explains why the earlier files in this directory were withdrawn, and is kept so
the withdrawal stays auditable rather than silent.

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

## The 2026-08-25 / 08-26 re-runs are also incomplete

`orin-nx.*` and `raspberry-pi-5.*` were produced by the fixed protocol and are
sound as far as they go, but two defects found on 2026-09-16 limit what they
cover, and both are now fixed in `bench.py`:

1. **They are FP32-only.** Each holds 63 rows -- 21 formats x *one* precision x 3
   repeats -- although `settings.precisions` records `[FP32, FP16, INT8]`.
   `export_table()` read Ultralytics' `export_formats()` by column position, and
   on the 8.4.125/8.4.127 releases those boards ran, that bound `valid_args` to
   the wrong column, so every FP16 and INT8 pair was filtered out as unsupported
   and the sweep degraded to FP32 with a `skip` line as its only trace. The
   columns are now read by name and a precision that survives for no format at
   all aborts the run.
2. **The Orin NX is missing its CPU backends.** `benchmark()` asserts each
   format's capability flag against the device it is given, so `--device cuda:0`
   refused OpenVINO and ExecuTorch outright (`inference not supported on GPU`,
   24 times in `orin-nx.log`) -- the same two formats the Pi measured
   successfully. The NX and Pi tables therefore cover different sets of
   backends. Each pair now runs on the device its format can actually use.

So as of 2026-09-16 the precision axis of the paper's edge table was unmeasured
on every board, and the Orin Nano had never been run under the fixed protocol at
all. That sweep was carried out on 2026-09-18/19 and its reports replace
everything described here.

**Added 2026-09-16: the 2026-08-25 and 2026-08-26 re-runs are superseded too.**
`orin-nx.json` and `raspberry-pi-5.json` were produced by the fixed protocol but still
carry two defects of their own, and both are visible in the files: every row is FP32
because `export_table()` mis-read `valid_args` and silently dropped all 20-odd FP16 and
INT8 pairs, and the Jetson sweep never attempted OpenVINO, LiteRT or ExecuTorch because
`--device cuda:0` makes `benchmark()` refuse CPU-only formats outright. At the time of writing `orin-nano.md` was
still the withdrawn 2026-08-24 single-pass file with no JSON at all. All three boards
were re-run under the current script on 2026-09-18/19; those reports, not these, are
quotable.

**The checkpoint changed too.** Every file here carries `model_md5 c9048a71...`, which is
`run/tune/`'s trial 27 -- a tuned checkpoint from the genetic search, outside the chain
`loso.yaml` defines (baseline benchmark -> k-fold -> LOSO -> edge benchmark). `bench/best.pt`
is now the baseline recipe resolved from `train/train.yaml`, the same arm k-fold and LOSO
validate, trained 2026-09-16 and carrying `model_md5 7dc03b7f...` (test mAP50-95 0.4523
one2many, against the k-fold mean 0.4487 [0.4193, 0.4782]). A report whose `model_md5` is
not `7dc03b7f...` is measuring the other model.

The current `bench.py` records the board state, refuses a precision the exporter
did not apply, hashes each export to catch a flag that applied and changed
nothing, isolates every pair in its own process, and shuffles pair order across
`--repeat` passes. It writes `<board>.json` and `<board>.md`; the JSON is the
source of record and keeps every individual pass beside the summary.

Each board was then re-run under a fixed power mode with settled clocks:
Orin NX 2026-09-18 20:53 UTC, Orin Nano 2026-09-18 22:33 UTC, Raspberry Pi 5
2026-09-19 00:42 UTC. Take the paper's numbers from those three reports, not from
the files described above.

**One limitation carries into the new sweep.** All three ran one export and one
validation per pair -- no warmup, no repeats -- so no latency figure has a
variance. `--repeat` exists and shuffles pair order across passes; it was not
used. The NCNN instability documented above (214.79, 67.03 and 252.78 ms for a
byte-identical model) is exactly what repeats would catch, so treat the ordering
as sound and any individual millisecond as approximate until a repeated sweep
says otherwise.
