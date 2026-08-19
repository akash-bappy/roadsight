#!/usr/bin/env python3
"""Build the ROADSIGHT overview figure (paper Figure 1).

One scene description, three outputs: `fig/overview.drawio` (editable in
draw.io), `fig/overview.svg`, and `fig/overview.png` (what the paper includes).
Emitting them from one spec is the point -- a diagram maintained as a binary
export drifts from its source the moment anyone touches either one, and the
overview.jpg this replaces is what that looks like after a few releases: it
advertised 2 classes, 1,355 instances and a 70:30:30 split against a release
with 3 classes, 2,868 instances and 69:15:16.

    python codebase/make_overview_figure.py           # drawio + svg + png
    python codebase/make_overview_figure.py --pdf     # ... and a vector PDF

Release counts come from fig/dataset/dataset_analysis_report.json, so the
figure cannot claim a number the release does not have.

TWO PLACEHOLDERS ARE DELIBERATE AND BOTH ARE MARKED ON THE CANVAS:

* Image slots (IMAGE_SLOTS) draw as dashed tiles until real crops are dropped
  in. Point a slot at a file and it is embedded instead.
* Panel 5 reports DUMMY detection results and is stamped ILLUSTRATIVE until
  BENCHMARK_MEASURED is set True, the same watermark contract
  generate_figure_candidates.py uses for its unmeasured candidates. Do not
  submit while that stamp is on the figure.

Canvas is authored at 497 pt wide -- the exact width of a two-column WACV
float -- so the figure places at scale 1.0 and its 6-8 pt type reaches the page
at 6-8 pt. Author it larger and \\includegraphics shrinks the type with it.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "paper" / "fig" / "dataset" / "dataset_analysis_report.json"
OUT_DIR = ROOT / "paper" / "fig"

# Drop real crops in here (any path readable from the repo root) and they are
# embedded in place of the dashed placeholder tiles. Keys are slot names used
# in build_scene(); a value of None leaves the placeholder.
IMAGE_SLOTS: dict[str, Path | None] = {
    "season_summer": None,
    "season_winter": None,
    "season_autumn": None,
    "preprocess_raw": None,
    "preprocess_release": None,
    "annotated": None,
}

# Flip to True ONLY when panel 5 carries measured numbers; it removes the
# ILLUSTRATIVE stamp. BENCHMARK rows are (label, mAP-ish height 0-1, latency).
BENCHMARK_MEASURED = False
# Labels are short because a slot is ~16 pt wide; the caption names the
# families in full.
BENCHMARK = [("11n", 0.62), ("11s", 0.71), ("11m", 0.74), ("DETR", 0.68)]

# --- canvas ---------------------------------------------------------------
W, H = 497.0, 184.0
PANEL_N, PANEL_GAP = 5, 7.0
PANEL_TOP, PANEL_H = 5.0, 141.0
PANEL_W = (W - (PANEL_N - 1) * PANEL_GAP) / PANEL_N
HEADER_H = 13.0
FOOTER_Y, FOOTER_H = 156.0, 17.0

# --- palette --------------------------------------------------------------
# Colour means class identity here and nowhere else, which is why the seasons
# and the splits below are drawn in neutral tints rather than in hues.
SURFACE = "#fcfcfb"
PANEL_FILL = "#ffffff"
HEADER_FILL = "#eceae2"
FOOTER_FILL = "#e3ecf9"
TILE_FILL = "#f1efe8"
BORDER = "#c3c2b7"
INK = "#0b0b0b"
MUTED = "#52514e"
FAINT = "#898781"
ARROW = "#7d7b74"
BAR = "#3987e5"
BAR_SOFT = "#a9c9f2"
SPLIT_TINTS = ("#2a78d6", "#7fb0e8", "#cfe0f7")
WARN = "#c2410c"
WARN_FILL = "#fdece1"
CLASS_COLORS = {"R": "#2a78d6", "T": "#1baf7a", "X": "#eda100"}

FONT = "Helvetica, Arial, sans-serif"
FS_HEAD, FS_BODY, FS_CHIP, FS_TINY = 7.8, 6.4, 6.0, 5.4
LINE_H = 8.8


# ===== SCENE PRIMITIVES =====
#
# Both renderers consume this list, so the .drawio and the raster export cannot
# disagree about what the figure contains.

def rect(x, y, w, h, fill, stroke=None, rx=2.5, sw=0.6, dashed=False):
    return ("rect", dict(x=x, y=y, w=w, h=h, fill=fill, stroke=stroke, rx=rx,
                         sw=sw, dashed=dashed))


def text(x, y, s, size=FS_BODY, color=INK, weight="normal", anchor="start"):
    return ("text", dict(x=x, y=y, s=s, size=size, color=color, weight=weight,
                         anchor=anchor))


def arrow(x, y, length=8.0):
    return ("arrow", dict(x=x, y=y, length=length))


def image(x, y, w, h, path):
    return ("image", dict(x=x, y=y, w=w, h=h, path=path))


def tile(x, y, w, h, label, slot):
    """An image slot: the real crop if one is configured, else a marked stub."""
    path = IMAGE_SLOTS.get(slot)
    if path is not None and Path(path).exists():
        return [image(x, y, w, h, Path(path))]
    return [
        rect(x, y, w, h, TILE_FILL, FAINT, rx=2.0, sw=0.5, dashed=True),
        # Bottom-aligned, not centred: the annotation panel draws example
        # boxes over its tile and a centred label lands underneath them.
        text(x + w / 2, y + h - 3.0, label, FS_TINY, FAINT, anchor="middle"),
    ]


def load_numbers():
    report = json.loads(REPORT.read_text())
    overview, splits = report["dataset_overview"], report["splits"]
    classes, seasons = report["class_distribution"], report["tags"]["per_season"]
    n = lambda v: f"{v:,}"
    return {
        "frames": n(overview["total_images"]),
        "labelled": n(overview["images_with_annotations"]),
        "background": n(overview["background_images"]),
        "instances": n(overview["total_annotations"]),
        "per_class": {"R": classes["roundabout"]["count"],
                      "T": classes["t_intersection"]["count"],
                      "X": classes["x_intersection"]["count"]},
        "splits": [("train", splits["train"]["images"]),
                   ("valid", splits["valid"]["images"]),
                   ("test", splits["test"]["images"])],
        "pooled": n(splits["train"]["images"] + splits["valid"]["images"]),
        "seasons": [(s.title(), seasons[s]["images"])
                    for s in ("summer", "winter", "autumn")],
    }


# Helvetica averages about 0.52 em over mixed-case text. That is enough to
# catch a string that will not fit its panel, which is the failure this figure
# is most prone to: a panel is 94 pt wide and the strings are hand-written.
EST_CHAR_W = 0.52
_OVERFLOWS: list[str] = []


def est_width(s, size):
    return len(s) * size * EST_CHAR_W


def check_fits(s, size, available, where):
    if est_width(s, size) > available:
        _OVERFLOWS.append(f"{where}: {s!r} ≈ {est_width(s, size):.0f} pt "
                          f"in {available:.0f} pt")


def panel_x(i):
    return i * (PANEL_W + PANEL_GAP)


def panel_frame(ops, i, title):
    x = panel_x(i)
    ops.append(rect(x, PANEL_TOP, PANEL_W, PANEL_H, PANEL_FILL, BORDER))
    ops.append(rect(x, PANEL_TOP, PANEL_W, HEADER_H, HEADER_FILL, rx=2.5))
    ops.append(text(x + 5, PANEL_TOP + 9.0, title, FS_HEAD, INK, "bold"))
    if i < PANEL_N - 1:
        ops.append(arrow(x + PANEL_W + 0.8, PANEL_TOP + PANEL_H / 2, PANEL_GAP - 1.6))
    return x, PANEL_TOP + HEADER_H + 6.0


def body_lines(ops, x, y, lines, size=FS_BODY, color=INK, where="panel"):
    for line in lines:
        check_fits(line, size, PANEL_W - 10, where)
        ops.append(text(x + 5, y, line, size, color))
        y += LINE_H
    return y


def build_scene(num):
    ops = [rect(0, 0, W, H, SURFACE, rx=0)]

    # --- 1. Acquisition: one image slot per capture season ---------------
    x, y = panel_frame(ops, 0, "1  Acquisition")
    for (season, frames), slot in zip(num["seasons"],
                                      ("season_summer", "season_winter",
                                       "season_autumn")):
        ops.extend(tile(x + 5, y, 40.0, 26.0, season.lower(), slot))
        ops.append(text(x + 49, y + 11.0, season, FS_CHIP, INK, "bold"))
        ops.append(text(x + 49, y + 19.5, f"{frames} frames", FS_CHIP, MUTED))
        y += 29.5
    body_lines(ops, x, y + 3.0,
               ["DJI Phantom 4 RTK", "5472 × 3648, ≈ 75 m", "62 sites, Finland"],
               where="acquisition")

    # --- 2. Preprocessing: raw frame to release frame --------------------
    x, y = panel_frame(ops, 1, "2  Preprocessing")
    ops.extend(tile(x + 5, y, 36.0, 24.0, "raw", "preprocess_raw"))
    ops.append(arrow(x + 43.0, y + 12.0, 8.0))
    ops.extend(tile(x + 54.0, y, 36.0, 24.0, "960×640", "preprocess_release"))
    ops.append(text(x + 5, y + 33.0, "5472 × 3648", FS_TINY, FAINT))
    ops.append(text(x + 54.0, y + 33.0, "960 × 640 (3:2)", FS_TINY, FAINT))
    body_lines(ops, x, y + 45.0,
               ["screen unusable frames,", "keep empty ones as",
                "background negatives", "Lanczos rescale, q75",
                "GPS dropped at release"], where="preprocess")

    # --- 3. Annotation: one frame with class-coloured boxes on it --------
    x, y = panel_frame(ops, 2, "3  Annotation")
    ops.extend(tile(x + 5, y, PANEL_W - 10, 44.0, "annotated frame", "annotated"))
    # Three boxes in the class colours, so the key is learned on a picture
    # rather than from a legend: identity is never carried by colour alone,
    # the letter sits on every box.
    for (key, bx, by, bw, bh) in (("R", 9.0, 5.0, 26.0, 17.0),
                                  ("T", 40.0, 22.0, 20.0, 15.0),
                                  ("X", 62.0, 8.0, 18.0, 14.0)):
        ops.append(rect(x + bx, y + by, bw, bh, "none", CLASS_COLORS[key],
                        rx=1.5, sw=1.1))
        ops.append(text(x + bx + 1.8, y + by + 6.0, key, FS_TINY,
                        CLASS_COLORS[key], "bold"))
    cy = y + 50.0
    for key, name in (("R", "roundabout"), ("T", "t_intersection"),
                      ("X", "x_intersection")):
        ops.append(rect(x + 5, cy, 7.0, 7.0, CLASS_COLORS[key], rx=1.5))
        ops.append(text(x + 15.5, cy + 5.8, f"{key}  {name}", FS_CHIP, INK))
        cy += 9.6
    body_lines(ops, x, cy + 9.0,
               ["Roboflow · 2-pass review", "normalized YOLO boxes",
                "+ crossing / lane tags"], where="annotation")

    # --- 4. Release: the split as one stacked bar ------------------------
    x, y = panel_frame(ops, 3, "4  Release")
    body_lines(ops, x, y,
               [f"{num['frames']} frames", f"{num['labelled']} labelled",
                f"{num['background']} background",
                f"{num['instances']} instances"], where="release")
    bar_y = y + 38.0
    bar_w = PANEL_W - 10
    total = sum(v for _, v in num["splits"])
    bx = x + 5
    for (name, value), tint in zip(num["splits"], SPLIT_TINTS):
        seg = bar_w * value / total
        ops.append(rect(bx, bar_y, seg, 11.0, tint, rx=1.0))
        bx += seg
    # Legend stacked, not strung along one row: three "train 974" chips need
    # ~32 pt each and the panel gives 28.
    ly = bar_y + 20.0
    for (name, value), tint in zip(num["splits"], SPLIT_TINTS):
        ops.append(rect(x + 5, ly - 5.0, 6.0, 6.0, tint, rx=1.0))
        ops.append(text(x + 14.0, ly, f"{name} {value}", FS_TINY, MUTED))
        ly += 8.2
    cy = ly + 3.0
    cx = x + 5
    for key in ("R", "T", "X"):
        ops.append(rect(cx, cy, 7.0, 7.0, CLASS_COLORS[key], rx=1.5))
        ops.append(text(cx + 9.5, cy + 5.8, f"{num['per_class'][key]:,}",
                        FS_CHIP, INK))
        cx += 30.0
    body_lines(ops, x, cy + 19.0,
               ["site-grouped partition", f"5-fold CV, {num['pooled']} pooled"],
               where="release")

    # --- 5. Benchmark: DUMMY numbers, stamped as such --------------------
    x, y = panel_frame(ops, 4, "5  Benchmark")
    chart_h, base = 42.0, None
    base = y + chart_h
    slot_w = (PANEL_W - 12) / len(BENCHMARK)
    for i, (label, value) in enumerate(BENCHMARK):
        bh = chart_h * value
        bx = x + 6 + i * slot_w
        ops.append(rect(bx, base - bh, slot_w - 4.0, bh,
                        BAR if value == max(v for _, v in BENCHMARK) else BAR_SOFT,
                        rx=1.0))
        ops.append(text(bx + (slot_w - 4.0) / 2, base - bh - 2.0, f"{value:.2f}",
                        FS_TINY, MUTED, anchor="middle"))
        ops.append(text(bx + (slot_w - 4.0) / 2, base + 6.0, label, FS_TINY, INK,
                        anchor="middle"))
    ops.append(text(x + 5, y - 1.0, "mAP@50:95", FS_TINY, MUTED))
    lines_y = base + 16.0
    lines_y = body_lines(ops, x, lines_y,
                         ["YOLO11 n/s/m, RT-DETR", "640², edge latency"],
                         where="benchmark")
    if not BENCHMARK_MEASURED:
        ops.append(rect(x + 4, PANEL_TOP + PANEL_H - 25.0, PANEL_W - 8, 20.0,
                        WARN_FILL, WARN, rx=2.0, sw=0.6, dashed=True))
        ops.append(text(x + PANEL_W / 2, PANEL_TOP + PANEL_H - 16.0, "ILLUSTRATIVE",
                        FS_CHIP, WARN, "bold", anchor="middle"))
        ops.append(text(x + PANEL_W / 2, PANEL_TOP + PANEL_H - 8.5,
                        "placeholder numbers", FS_TINY, WARN, anchor="middle"))

    # --- footer -----------------------------------------------------------
    ops.append(rect(0, FOOTER_Y, W, FOOTER_H, FOOTER_FILL, rx=0))
    ops.append(text(W / 2, FOOTER_Y + 11.0,
                    "No capture site appears in more than one split or fold, so "
                    "every score is measured at locations never seen in training.",
                    FS_BODY, MUTED, anchor="middle"))
    return ops


# ===== SVG =====

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_svg(ops):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" '
           f'xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}pt" '
           f'height="{H}pt" viewBox="0 0 {W} {H}">']
    for kind, o in ops:
        if kind == "rect":
            dash = ' stroke-dasharray="2.2 1.8"' if o["dashed"] else ""
            out.append(f'<rect x="{o["x"]:.2f}" y="{o["y"]:.2f}" '
                       f'width="{o["w"]:.2f}" height="{o["h"]:.2f}" '
                       f'rx="{o["rx"]}" ry="{o["rx"]}" fill="{o["fill"]}" '
                       f'stroke="{o["stroke"] or "none"}" '
                       f'stroke-width="{o["sw"]}"{dash}/>')
        elif kind == "text":
            out.append(f'<text x="{o["x"]:.2f}" y="{o["y"]:.2f}" '
                       f'font-family="{FONT}" font-size="{o["size"]}" '
                       f'fill="{o["color"]}" font-weight="{o["weight"]}" '
                       f'text-anchor="{o["anchor"]}">{esc(o["s"])}</text>')
        elif kind == "arrow":
            x, y, ln = o["x"], o["y"], o["length"]
            out.append(f'<path d="M {x:.2f} {y:.2f} L {x + ln - 2.6:.2f} {y:.2f}" '
                       f'stroke="{ARROW}" stroke-width="1.3" fill="none"/>'
                       f'<path d="M {x + ln:.2f} {y:.2f} '
                       f'L {x + ln - 3.4:.2f} {y - 2.4:.2f} '
                       f'L {x + ln - 3.4:.2f} {y + 2.4:.2f} Z" fill="{ARROW}"/>')
        elif kind == "image":
            data = base64.b64encode(Path(o["path"]).read_bytes()).decode()
            suffix = Path(o["path"]).suffix.lower()
            mime = "image/png" if suffix == ".png" else "image/jpeg"
            out.append(f'<image x="{o["x"]:.2f}" y="{o["y"]:.2f}" '
                       f'width="{o["w"]:.2f}" height="{o["h"]:.2f}" '
                       f'preserveAspectRatio="xMidYMid slice" '
                       f'xlink:href="data:{mime};base64,{data}"/>')
    out.append("</svg>")
    return "\n".join(out)


# ===== DRAWIO =====

def render_drawio(ops):
    mxfile = ET.Element("mxfile", {"host": "roadsight", "type": "device"})
    diagram = ET.SubElement(mxfile, "diagram", {"name": "overview", "id": "overview"})
    model = ET.SubElement(diagram, "mxGraphModel", {
        "dx": "900", "dy": "700", "grid": "1", "gridSize": "5", "page": "1",
        "pageWidth": f"{W:.0f}", "pageHeight": f"{H:.0f}", "background": SURFACE,
        "math": "0", "shadow": "0"})
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", {"id": "0"})
    ET.SubElement(root, "mxCell", {"id": "1", "parent": "0"})

    def add(cid, value, style, x, y, w, h):
        cell = ET.SubElement(root, "mxCell", {
            "id": cid, "value": value, "style": style, "vertex": "1", "parent": "1"})
        ET.SubElement(cell, "mxGeometry", {
            "x": f"{x:.2f}", "y": f"{y:.2f}", "width": f"{w:.2f}",
            "height": f"{h:.2f}", "as": "geometry"})

    for i, (kind, o) in enumerate(ops):
        if kind == "rect":
            style = (f"rounded={1 if o['rx'] else 0};arcSize=12;html=1;"
                     f"fillColor={o['fill'] if o['fill'] != 'none' else 'none'};"
                     f"strokeColor={o['stroke'] or 'none'};strokeWidth={o['sw']};")
            if o["dashed"]:
                style += "dashed=1;dashPattern=2 2;"
            add(f"r{i}", "", style, o["x"], o["y"], o["w"], o["h"])
        elif kind == "text":
            align = {"start": "left", "middle": "center"}[o["anchor"]]
            # Text is placed by its baseline in the scene and by its box in
            # mxGraph, so the cell is hung a line above the baseline.
            width = 200.0 if o["anchor"] == "start" else 240.0
            x = o["x"] if o["anchor"] == "start" else o["x"] - width / 2
            style = (f"text;html=1;align={align};verticalAlign=middle;"
                     f"fillColor=none;strokeColor=none;fontSize={o['size']};"
                     f"fontColor={o['color']};fontFamily=Helvetica;"
                     f"{'fontStyle=1;' if o['weight'] == 'bold' else ''}")
            add(f"t{i}", o["s"], style, x, o["y"] - o["size"] - 1.0, width,
                o["size"] + 3.0)
        elif kind == "arrow":
            edge = ET.SubElement(root, "mxCell", {
                "id": f"a{i}", "style": f"endArrow=block;endFill=1;endSize=4;"
                                        f"html=1;strokeColor={ARROW};strokeWidth=1.3;",
                "edge": "1", "parent": "1"})
            geo = ET.SubElement(edge, "mxGeometry", {"relative": "1", "as": "geometry"})
            ET.SubElement(geo, "mxPoint", {
                "x": f"{o['x']:.2f}", "y": f"{o['y']:.2f}", "as": "sourcePoint"})
            ET.SubElement(geo, "mxPoint", {
                "x": f"{o['x'] + o['length']:.2f}", "y": f"{o['y']:.2f}",
                "as": "targetPoint"})
        elif kind == "image":
            data = base64.b64encode(Path(o["path"]).read_bytes()).decode()
            suffix = Path(o["path"]).suffix.lower()
            mime = "image/png" if suffix == ".png" else "image/jpeg"
            add(f"i{i}", "", f"shape=image;imageAspect=0;aspect=fixed;"
                             f"image=data:{mime},{data};", o["x"], o["y"],
                o["w"], o["h"])

    ET.indent(mxfile, space="  ")
    return ET.tostring(mxfile, encoding="unicode")


# ===== EXPORT =====

def _chrome(args, tmp):
    subprocess.run(["google-chrome", "--headless=new", "--disable-gpu",
                    "--no-sandbox", f"--user-data-dir={tmp}/profile", *args],
                   check=True, capture_output=True, timeout=240)


def _page_html(svg_text_content):
    # overflow:hidden plus --hide-scrollbars because a fractional CSS size
    # (497 pt is 662.67 px) makes Chrome believe the page overflows by a
    # subpixel and paint scrollbars over the artwork.
    return (f"<!doctype html><meta charset='utf-8'>"
            f"<style>@page{{size:{W}pt {H}pt;margin:0}}"
            f"html,body{{margin:0;padding:0;overflow:hidden;"
            f"background:{SURFACE}}}"
            f"svg{{display:block;width:{W}pt;height:{H}pt}}</style>"
            + svg_text_content)


def export_raster(svg_path, png_path, scale=4):
    """PNG through headless Chrome, at `scale` times CSS size.

    No Inkscape or rsvg on this machine, and Chrome is the renderer that
    already agrees with the SVG. 497 pt is 662.7 CSS px, so scale 4 lands about
    2650 px across a 6.9 in float: roughly 385 DPI, above the 300 DPI floor for
    print and well above what the page needs on screen.
    """
    css_w, css_h = math.ceil(W * 4 / 3), math.ceil(H * 4 / 3)
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "overview.html"
        page.write_text(_page_html(svg_path.read_text()))
        _chrome([f"--force-device-scale-factor={scale}", "--hide-scrollbars",
                 f"--window-size={css_w},{css_h}",
                 f"--screenshot={png_path}", page.as_uri()], tmp)


def export_pdf(svg_path, pdf_path):
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "overview.html"
        page.write_text(_page_html(svg_path.read_text()))
        _chrome(["--no-pdf-header-footer", f"--print-to-pdf={pdf_path}",
                 page.as_uri()], tmp)


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--pdf", action="store_true", help="also write a vector PDF")
    parser.add_argument("--scale", type=int, default=4,
                        help="PNG scale factor over CSS size (default 4, ≈385 DPI)")
    args = parser.parse_args()

    ops = build_scene(load_numbers())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg_path, drawio_path = OUT_DIR / "overview.svg", OUT_DIR / "overview.drawio"
    png_path = OUT_DIR / "overview.png"

    svg_path.write_text(render_svg(ops))
    drawio_path.write_text(render_drawio(ops))
    export_raster(svg_path, png_path, args.scale)
    for path in (svg_path, drawio_path, png_path):
        print(f"wrote {path}")
    if args.pdf:
        export_pdf(svg_path, OUT_DIR / "overview.pdf")
        print(f"wrote {OUT_DIR / 'overview.pdf'}")
    for line in _OVERFLOWS:
        print(f"  WARNING overflow -- {line}")
    if not BENCHMARK_MEASURED:
        print("  NOTE: panel 5 carries placeholder results and is stamped "
              "ILLUSTRATIVE. Set BENCHMARK_MEASURED = True once it is real.")


if __name__ == "__main__":
    main()
