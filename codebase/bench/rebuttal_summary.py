"""Summarise run_rebuttal_orin.sh (R1.5: RT-DETR-l on our own Orin NX) as Markdown.

    python3 rebuttal_summary.py result/rebuttal-orin-nx      # stdlib only; runs on the board
"""
import json
import sys
from pathlib import Path

PAPER_YOLO26N_TRT16_MS = 10.195   # result/orin-nx.json, TensorRT FP16, end to end
TABLE3_RTDETR_L = 0.465           # test mAP50-95, Table 3
FPS_MIN = 30


def report(d):
    js = [p for p in sorted(Path(d).glob('*.json'))]
    return json.loads(js[0].read_text()) if js else None


def f(x, nd=3):
    return '' if x is None else (f'{x:.{nd}f}' if isinstance(x, (int, float)) else str(x))


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'result/rebuttal-orin-nx')
    anchor, rt = report(out / 'anchor-yolo26n'), report(out / 'rtdetr-l')
    if rt is None:
        raise SystemExit(f'no RT-DETR-l report under {out}/rtdetr-l')
    a_ms = None
    if anchor:
        for r in anchor['rows']:
            if (r.get('Format') == 'TensorRT' and r.get('precision_requested') == 'FP16'
                    and (r.get('latency') or {}).get('end_to_end_ms_mean')):
                a_ms = r['latency']['end_to_end_ms_mean']
    sw, st = rt.get('software', {}), rt.get('device_state', {})
    print('# R1.5: RT-DETR-l on our Jetson Orin NX\n')
    print(f'- Board: {rt.get("board")}; date {rt.get("date")}')
    before = st.get('before', st) if isinstance(st, dict) else {}
    print(f'- Power mode: {before.get("power_mode", "?")}; clocks: {(rt.get("clocks") or {}).get("summary", "?")}')
    print(f'- Stack: ultralytics {sw.get("ultralytics")}, torch {sw.get("torch")}, tensorrt {sw.get("tensorrt")}, '
          f'python {sw.get("python")}')
    print(f'- Protocol: {rt.get("settings", {}).get("protocol", "")}')
    print(f'- Checkpoint: Table 3 RT-DETR-l (md5 {rt.get("model_md5")}); test split sha256 '
          f'{rt.get("dataset", {}).get("sha256", "")[:12]}\n')
    if a_ms:
        print(f'**Anchor:** YOLO26n TensorRT FP16 today {a_ms:.3f} ms end to end; paper {PAPER_YOLO26N_TRT16_MS} ms '
              f'({100 * (a_ms / PAPER_YOLO26N_TRT16_MS - 1):+.1f}%).\n')
    print('| Format | Precision (applied) | Test mAP50-95 | End-to-end ms (mean ± SD) | p90 ms | FPS | '
          f'>= {FPS_MIN} FPS | Power W | mJ/frame | × YOLO26n FP16 | Status |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for r in rt['rows']:
        lat = r.get('latency') or {}
        ms = lat.get('end_to_end_ms_mean')
        fps = lat.get('fps_end_to_end') or (1000 / ms if ms else None)
        prec = r.get('precision_requested', '') + (f' ({r["precision_applied"]})' if r.get('precision_applied') else '')
        ok = '' if fps is None else ('yes' if fps >= FPS_MIN else 'no')
        ratio = f'{ms / a_ms:.1f}' if ms and a_ms else ''
        status = r.get('Status❔', '') + (f' {r["error"]}' if r.get('error') else '')
        print(f'| {r.get("Format", "")} | {prec} | {r.get("metrics/mAP50-95(B)", "")} | '
              f'{f(ms)} ± {f(lat.get("end_to_end_ms_sd_between_passes"))} | {f(lat.get("end_to_end_p90_ms"))} | '
              f'{f(fps, 1)} | {ok} | {f(lat.get("power_w_mean"), 2)} | {f(lat.get("mj_per_frame"), 0)} | {ratio} | '
              f'{status[:80]} |')
    print(f'\nTable 3 test mAP50-95 of this checkpoint: {TABLE3_RTDETR_L} (FP32/FP16 rows should match within ~0.002; '
          f'INT8 may drop). Latency is end to end (preprocess + inference + postprocess), batch 1, conf 0.25, '
          f'as the paper\'s edge table. RT-DETR has no NMS on any format.')


if __name__ == '__main__':
    main()
