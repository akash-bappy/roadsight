# Edge benchmark: measurement protocol and its justification

This document is the methods record for `bench.py`. It states what the harness
measures, how, why each choice was made, and what the resulting numbers may and
may not be used to claim. It is written to be transcribed into the paper's
Methods section and to let a reader reproduce the sweep on their own boards.

**Scope.** One trained detector (`best.pt`, a YOLO model on the RoadSight
3-class intersection dataset) evaluated across export formats and numeric
precisions on three single-board computers: Raspberry Pi 5, NVIDIA Jetson Orin
Nano, NVIDIA Jetson Orin NX.

---

## 1. What question the benchmark answers

> For a roadside intersection detector, which (board, export format, precision)
> configurations meet a real-time latency budget, at what accuracy cost, and at
> what energy cost per frame?

Three consequences follow from the wording, and they drive the whole design:

- **"latency"** must be the latency a deployment actually pays — the whole path
  from a frame in hand to boxes out — not the network's forward pass alone.
- **"meet a budget"** is a claim about the *distribution*, not the mean. A
  detector that averages 30 ms but spends 5% of frames at 90 ms does not meet a
  33 ms budget.
- **"energy cost"** is what makes a 25 W board and a 40 W board comparable at
  all. Without it, the comparison silently rewards whichever board was allowed
  to draw more.

---

## 2. Threats to validity, and the control for each

This table is the core of the document. Each row is a way the comparison could
be wrong, and the specific mechanism in `bench.py` that closes it.

| # | Threat | Control |
|---|---|---|
| 1 | Latency excludes pre/post-processing, overstating achievable FPS | End-to-end wall clock around each `predict()` call; components (preprocess / inference / NMS) recorded beside it |
| 2 | A single measurement cannot separate a real difference from noise | `--repeats` independent timed passes; between-pass standard deviation reported as `e2e_sd` |
| 3 | Cold caches and unramped clocks inflate early measurements | `--warmup` frames (default 50) pushed through and discarded before any timing |
| 4 | Tail latency hidden behind a mean | p50 / p90 / p95 reported per pass; p90 follows the MLPerf single-stream convention |
| 5 | Thermal drift biases later formats in a fixed sweep order | `--cooldown-temp` gate (default `auto` = idle + 3 °C) before every pair *and* every pass; temperature recorded after each pass |
| 6 | Power draw differs between boards and is unaccounted | INA3221 module rails sampled during each timed pass, integrated to mJ/frame and FPS/W |
| 7 | The three boards may not hold the same dataset | SHA-256 over every image and label of the scored split, recorded in each report |
| 8 | The three boards may not run the same software, and cannot be made to (a Jetson's stack comes from JetPack, a Pi's from upstream PyPI) | Every board's exact package versions are recorded in `software` and the report's `Stack:` line, so a difference is named rather than assumed away |
| 9 | An exporter silently ignores a precision flag | `precision_requested` vs `precision_applied`, the latter read from TensorRT's own build log |
| 10 | A format is credited to the wrong device | `backend_device()` records where the row really executed, not what was requested |
| 11 | INT8 calibrated on the images it is then scored on | `--calib-split` (default `train`); hard exit if it equals `--split` |
| 12 | The run mutates its own dependencies mid-sweep | `YOLO_AUTOINSTALL=false` in every worker |
| 13 | One format's crash destroys the whole sweep | One subprocess per (format, precision) pair, with a timeout |
| 14 | Two different sweeps merged into one table | `signature()` over model hash, dataset hash and every setting; mismatched partials are archived, never merged |
| 15 | Storage speed confounded with compute speed | Timing frames decoded into memory once, before any pass |
| 16 | Two different NMS paths mixed in one accuracy column | `nms_path` and `output_shape` recorded per row from the exporter's own output; accuracy table carries the warning (§6) |

Threats 1–8 and 16 are new in this version. 9–15 were already present and are
retained. Threat 16 was found by investigating §6 and is the one that had already
produced a wrong table.

---

## 3. Operational definitions

Precision about what each number means, because the same word is used for
different quantities elsewhere in the literature.

**End-to-end latency (`e2e_ms`).** Wall-clock milliseconds around one
`model.predict(frame)` call at batch 1, where `frame` is an already-decoded
`numpy` array in memory. Includes letterbox/normalise, the forward pass, and
non-maximum suppression. Excludes image decode and any capture, display or
network cost. Reported as the mean of `--repeats` pass means.

**Between-pass dispersion (`e2e_sd`).** Standard deviation of the pass means,
not of individual frames. This is the quantity that answers "is the difference
between these two formats real?", and it is deliberately not the within-pass
deviation, which is smaller and would overstate confidence.

**Tail latency (`e2e_p90`).** The worst pass's 90th-percentile frame latency.
Taking the worst rather than the average of the passes is the conservative
choice for a real-time claim.

**Component breakdown.** `pre_ms` / `infer_ms` / `nms_ms` are means of
Ultralytics' own per-call `speed` dict over the timed frames. They sum to
slightly less than `e2e_ms`; the remainder is framework dispatch overhead, and
reporting both makes that overhead visible instead of hiding it.

**Operating point (`--conf`, default 0.25).** The confidence threshold the
*timed* passes run at. Accuracy is scored separately at `conf=0.001` because
that is what the mAP protocol fixes. Timing at 0.001 would charge deployment for
an NMS no deployment performs; scoring at 0.25 would not be a comparable mAP.
The two numbers in each row therefore come from two passes with different
thresholds, and this is intentional.

**Energy (`mJ/frame`).** Rail power integrated rectangularly over the real
inter-sample interval during a timed pass, divided by frames in that pass. The
headline rail is `VDD_IN` — the whole Jetson module. **This is a module-rail
figure and is not comparable to a wall-socket figure.** The Pi 5 exposes no such
rail and reports the column empty with the reason attached; measuring it
requires an external USB meter (an FNIRSI FNB48P or equivalent), and until that
is done the Pi has no energy row.

**Accuracy.** mAP50 and mAP50-95 from one Ultralytics validation pass over the
full scored split at `conf=0.001`, batch 1. One pass is sufficient because
detection accuracy on a fixed split is deterministic given a fixed model and
preprocessing — unlike latency, it has no run-to-run distribution to sample.

---

## 4. The protocol, in order

For each (format, precision) pair, in a dedicated subprocess:

1. Wait for the hottest thermal zone to fall to `--cooldown-temp`, up to
   `--cooldown-max` seconds. The default `auto` reads the board's idle
   temperature *before any load* and adds `--cooldown-margin` (3 °C). A fixed
   threshold is not portable: an Orin NX idles near 58 °C, so a 52 °C gate can
   never be satisfied and every pair simply waits out the timeout and then runs
   hot anyway — an hour wasted per sweep for no control at all.
2. Export the model to the target format at the target precision, via
   Ultralytics `benchmark()`. INT8 calibration images are drawn from
   `--calib-split`.
3. Validate on the scored split at `conf=0.001` → mAP50, mAP50-95, precision,
   recall, and the validator's own speed breakdown.
4. Warm up: `--warmup` frames through `predict()`, discarded.
5. Repeat `--repeats` times: cool down, then time one pass over
   `--latency-frames` in-memory frames while sampling the power rails.
6. Emit one JSON row carrying every pass individually, plus the aggregates.

Frames for the timed passes are taken **evenly spread** across the scored split
rather than as the first N. The images are named in capture order, so the first
N of a road dataset can be a single scene under a single lighting condition.

### Why the thermal gate is not optional — measured

A single ONNX-on-CPU pair on the Orin NX, three passes, cooldown attempted
between each:

| Pass | Entry temp | Mean end-to-end |
|---|---|---|
| 1 | 65.8 °C | 86.4 ms |
| 2 | 57.4 °C | 104.4 ms |
| 3 | 56.9 °C | 130.7 ms |

Mean 107.2 ms, **between-pass sd 22.3 ms, p90 179.2 ms**. The same pair under the
old single-pass protocol reported 78.4 ms and no dispersion — a 27%
underestimate of the mean, with nothing in the record to suggest the number was
unstable. A CPU-bound format on this hardware drifts by more than 50% across
three consecutive passes. Any claim that one format beats another by less than
~20 ms on a CPU backend is unsupportable without this dispersion figure.

### Expected runtime

Roughly 2–4 minutes per (format, precision) pair at the defaults, dominated by
export, the accuracy pass and the cooldown waits; TensorRT INT8 engine builds are
substantially longer. A full sweep is a few hours per board. `--timeout` defaults
to 3600 s per pair and resume is on by default, so an interrupted sweep continues
where it stopped.

### Running the three-board comparison

```bash
# Same command on all three boards. Each runs its own natural stack (a
# Jetson's from JetPack, a Pi's from upstream PyPI); the report records what
# that stack was rather than requiring it to match the others.
python bench.py
```

Before the first board, fix the variables the harness cannot set for you:

- Maximum power mode on each board (`sudo nvpmodel -m 0` on Jetson) and record
  which mode that is — they differ by device and belong in the paper's platform
  table.
- A fixed CPU governor on all three (`performance`), so the Pi's default
  `ondemand` is not compared against the Jetsons' `schedutil`.
- Identical dataset copies. The harness will tell you if they differ; it cannot
  fix them.
- Note the ambient temperature and whether active cooling was fitted.

---

## 5. Literature basis

**MLPerf Inference** (Reddi et al., *ISCA 2020*, arXiv:1911.02549) defines the
**SingleStream** scenario — batch size 1, one sample per query, queries issued
sequentially — and reports it as a **90th-percentile latency**, not a mean. This
harness adopts the scenario and the percentile. It does not adopt MLPerf's
minimum run length (600 s, tens of thousands of queries), which a 229-image
domain split cannot support; `--repeats` × `--latency-frames` is the honest
substitute and its size is recorded in every report. MLPerf also fixes accuracy
targets for optimised models at **99% (or 99.9%) of the FP32 reference**, which
is the natural criterion against which to judge the INT8 rows here.

**Hoefler & Belli** (*SC '15*), "Scientific Benchmarking of Parallel Computing
Systems", is the source of the reporting discipline: report a measure of
variability rather than a bare mean, state what was held fixed, and do not claim
a difference that has not been shown to exceed the measurement noise. `e2e_sd`
exists to make that check possible for a reader.

**Benoit-Cattin, Velasco-Montero & Fernández-Berni** (2020, arXiv:2010.06291),
"Impact of Thermal Throttling on Long-Term Visual Inference in a CPU-based Edge
Device", measured CNN workloads on a Raspberry Pi 4B across 80 model/framework/OS
configurations: throttling onset within seconds, throughput varying by up to
**27.7%** with ambient between 22 °C and 36 °C, and active cooling improving
throughput by up to ~90%. This is the justification for threat #5 and for the
cooldown gate. It is also why ambient temperature and cooling belong in the
paper's platform table.

**MLPerf Tiny** (Banbury et al., *NeurIPS Datasets & Benchmarks 2021*,
arXiv:2106.07597) established energy as a co-equal metric with latency and
accuracy for embedded inference, and set the precedent that the measurement
harness itself must be described. Section 3's energy definition follows that
precedent, including the explicit statement of the measurement boundary.

**DeepEdgeBench** (Baller, Jindal, Chadha & Gerndt, *IC2E 2021*,
arXiv:2108.09457) is the structural model for a multi-device edge comparison:
heterogeneous boards, one method for measuring power, inference time and
accuracy, designed to extend to further devices.

**Suchý & Turčaník** (*Scientific Reports*, 2026, DOI
10.1038/s41598-026-46453-6) is the closest prior work: Raspberry Pi 5 and Jetson
Orin NX, YOLOv8l and RT-DETR-l, across PyTorch / TFLite / TensorRT / NCNN / MNN /
PaddlePaddle / Edge TPU / HailoRT, reporting mAP, FPS, power and FPS/W with a
hardware USB meter. **It must be cited and differentiated.** The differentiators
available to this work are the third board (Orin Nano, a different TDP point in
the same family), the domain-specific model and dataset rather than COCO, and
the protocol-integrity controls in §2 that it does not report.

---

## 6. Resolved — the cross-board mAP discrepancy was an NMS-path confound

**Investigated and closed on 21 Sep 2026.** It was never a hardware, numerical or
dataset effect.

`best.pt` is an **end2end model** (`model.end2end is True`): its NMS can be
compiled into the exported graph. Formats that support that branch export it.
Formats that do not — NCNN and ExecuTorch — log `does not support end2end
models, disabling end2end branch` and fall back to the raw detection head, which
Ultralytics then post-processes with its own NMS at `conf=0.001`.

The two paths do not score the same, and the difference is systematic:

| NMS path | Output shape | Recall | mAP50-95 |
|---|---|---|---|
| In-graph end2end NMS | `(1, 300, 6)` | 0.717–0.721 | **0.4298** |
| Raw head + Ultralytics NMS @ conf=0.001 | `(1, 7, 8400)` | 0.748–0.754 | **0.4520** |

The in-graph NMS truncates low-confidence detections that the mAP protocol wants
kept, costing ≈0.035 recall and ≈0.022 mAP50-95. Recall partitions the two
clusters perfectly across all three boards and every format.

The apparent board effect was coincidence of configuration: on both Jetsons most
formats exported the end2end branch, while **on the Pi 5 no format did** — every
Pi row carries the raw-head signature (P ≈ 0.870, R ≈ 0.748). The Jetsons'
NCNN and ExecuTorch rows sit in the Pi's cluster, which is what gave the effect
away.

**Consequences for the paper.**

1. **A mAP is comparable only to another mAP on the same `nms_path`.** `bench.py`
   now records `nms_path` and `output_shape` on every row, derived from the
   exporter's own output rather than inferred from the score, and the accuracy
   table in every report carries the warning. Mixing the two paths in one column
   is the error that was nearly published.
2. **This is a finding, not only a confound.** In-graph NMS is a real deployment
   trade-off: postprocess drops from ≈1.4 ms to ≈0.4 ms, and recall drops with
   it. That belongs in the paper as a measured trade-off, reported deliberately,
   with both configurations labelled.
3. **The accuracy table should fix one path across all boards and formats.** For
   a comparable mAP column, the raw-head path at `conf=0.001` is the standard
   protocol. For a deployment-latency table, the end2end path is what a
   deployment actually ships. Report both; never average them.
4. The earlier hypothesis that the Ultralytics version (8.4.126 / 8.4.129 vs
   8.4.145) caused the split is **not the mechanism**, though it remains the
   likely reason the Pi exported no end2end branch. The versions are recorded in
   every report's `software` field for exactly this reason -- not pinned across
   boards (§2, threat 8), since a Jetson and a Pi cannot honestly run the same
   ones.

**Reproduction of the diagnostic.** An FP32-only re-run on the Orin NX on
21 Sep 2026 reproduced the 18 Sep sweep to four decimal places on all ten
successful formats — zero delta on every row — confirming that the harness is
deterministic and that the spread is a property of the export configuration, not
of run-to-run variation.

---

## 7. Limitations to state in the paper

Write these down rather than waiting for a reviewer to find them:

1. **Latency excludes image decode and capture.** The measurement starts from a
   decoded frame in memory. A camera pipeline adds a real cost this table does
   not carry.
2. **Sample size is bounded by the domain split.** `--repeats` × 
   `--latency-frames` is far below MLPerf's minimum query count. p90 is
   well-supported at the defaults; p99 is not reported for that reason.
3. **Energy is module-rail on Jetson and unmeasured on the Pi.** The two are not
   interchangeable, and no cross-board energy comparison is possible until the
   Pi is instrumented externally.
4. **Boards run at different TDPs** (Orin Nano 25 W, Orin NX 40 W). This is a
   product comparison at each board's maximum configuration, not an
   architectural comparison at matched power. FPS/W is the metric that makes it
   meaningful.
5. **Accuracy comes from one validation pass.** Defensible because it is
   deterministic, but it means an accuracy difference has no error bar.
6. **INT8 calibration is re-derived per board.** The exporter selects calibration
   images itself, so the Orin NX and Orin Nano built different quantisations from
   the same nominal split and reported mAP 0.3806 and 0.3897. Until the
   calibration image list is pinned explicitly, INT8 accuracy carries a
   board-dependent component that is an artefact, not a property of the
   hardware.
7. **Single model, single dataset, three boards.** No claim generalises beyond
   this detector on this domain.
8. **Two NMS paths coexist in the format matrix.** NCNN and ExecuTorch cannot
   export this checkpoint's in-graph NMS, so their accuracy is measured on a
   different post-processing path from the rest (§6). This is recorded per row
   and must be stated, not averaged away.

---

## 8. What the paper reports

- **Table 1 — Platforms.** Board, SoC, RAM, power mode/TDP, cooling, ambient,
  OS, JetPack/L4T, each board's own stack versions.
- **Table 2 — Main results.** Per (board, format, precision): size, peak RSS,
  mAP50, mAP50-95, mAP retention vs FP32, `pre/infer/nms/e2e` ms, `e2e_sd`,
  p90, FPS, W, mJ/frame, FPS/W, passes.
- **Figure 1 — Pareto front.** End-to-end latency against mAP50-95; colour by
  board, shape by precision. The paper's central figure.
- **Figure 2 — Energy.** mJ/frame by configuration, grouped by board.
- **Figure 3 — Thermal trace.** Temperature across the sweep, per board.
- **Reproducibility appendix.** Model MD5, dataset SHA-256, each board's
  recorded software stack, power modes, governors, and the exact command lines.

For IEEE IV's double-blind requirement, note that the JSON reports embed
absolute home-directory paths (`/home/jetson/…`, `/home/pi/…`). Strip or
anonymise them before any supplementary upload.

---

## 9. Reproducibility checklist

- [ ] All three boards at maximum power mode, mode recorded
- [ ] CPU governor fixed to the same value on all three
- [ ] Ambient temperature and cooling recorded
- [ ] Each board's `software` field recorded and compared by eye across reports
- [ ] Dataset SHA-256 identical across the three reports
- [ ] Model MD5 identical across the three reports
- [ ] Every mAP comparison made within one `nms_path`, never across (§6)
- [ ] The end2end / raw-head trade-off reported deliberately, both labelled
- [ ] Pi 5 energy instrumented externally, or the energy comparison scoped to the
      two Jetsons
- [ ] `--repeats` ≥ 3 and `e2e_sd` inspected before any "X is faster than Y"
      claim
