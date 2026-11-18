/* Animated pipeline overview. All numbers come from the project's result files
   (dataset composition, baseline_results.json, kfold_results.json,
   fig_loso_paired.json, bench/result/*.json). */
(function () {
  'use strict';
  var root = document.getElementById('rs-flow');
  if (!root) return;

  var DUR = 4000;
  var CLS = { roundabout: '#2563eb', t_intersection: '#10b981', x_intersection: '#f59e0b' };
  var SEASON = { summer: '#16a34a', winter: '#2563eb', autumn: '#ea580c' };
  var IMG = 'static/images/overview/';

  var FRAMES = [
    { season: 'summer', img: 'summer.jpg', boxes: [['t_intersection', 0.5461, 0.0715, 0.1656, 0.1294], ['roundabout', 0.4807, 0.6320, 0.4667, 0.7359], ['x_intersection', 0.7823, 0.8926, 0.2313, 0.2148], ['x_intersection', 0.6019, 0.0681, 0.0593, 0.0939]] },
    { season: 'winter', img: 'winter.jpg', boxes: [['roundabout', .512, .4305, .2885, .4219], ['x_intersection', .1328, .4673, .0573, .1453], ['x_intersection', .499, .7258, .1729, .0719]] },
    { season: 'autumn', img: 'autumn.jpg', boxes: [['roundabout', .526, .4921, .3488, .436], ['x_intersection', .7435, .4881, .0598, .1668]] }
  ];

  /* Dataset split (images / instances per season: train, valid, test) */
  var SPLIT = [
    { k: 'Summer', img: [294, 63, 63], ins: [654, 152, 178] },
    { k: 'Winter', img: [266, 57, 63], ins: [701, 90, 142] },
    { k: 'Autumn', img: [417, 90, 103], ins: [846, 223, 147] },
    { k: 'All', img: [977, 210, 229], ins: [2201, 465, 467] }
  ];

  /* Model zoo, test split: [model, mAP50-95, total latency ms] */
  var ZOO = [
    ['yolov8n', .4095, .72], ['yolov8s', .4258, 1.09], ['yolov8m', .4193, 2.0], ['yolov8l', .4199, 3.23], ['yolov8x', .4017, 5.06],
    ['yolo11n', .4005, .78], ['yolo11s', .4302, 1.16], ['yolo11m', .4247, 2.21], ['yolo11l', .4213, 2.58], ['yolo11x', .4138, 4.74],
    ['yolo26n', .433, .61], ['yolo26s', .4372, 1.02], ['yolo26m', .4268, 2.1], ['yolo26l', .4317, 2.54], ['yolo26x', .4475, 4.64],
    ['rtdetr-l', .4653, 4.71], ['rtdetr-x', .4881, 7.45]
  ];
  var FAM = { yolov8: '#6366f1', yolo11: '#0ea5e9', yolo26: '#f97316', rtdetr: '#10b981' };
  var FAMNAME = { yolov8: 'YOLOv8', yolo11: 'YOLO11', yolo26: 'YOLO26', rtdetr: 'RT-DETR' };

  var FOLDS = [.4464, .4697, .4379, .4591, .4305], KMEAN = .4487, KCI = [.4193, .4782], KSINGLE = .433;
  var LOSO = [['Summer', .2096, .4914], ['Winter', .0759, .3937], ['Autumn', .2893, .3700]];
  var BOARDS = [['Orin Nano', '#2563eb'], ['Orin NX', '#ea580c'], ['Pi 5', '#10b981']];
  var BENCH = [['TensorRT', [86.2, 98.1, null]], ['TorchScript', [40.0, 45.2, 2.9]], ['PyTorch', [30.2, 33.9, 4.0]],
               ['NCNN', [20.3, 27.6, 15.2]], ['OpenVINO', [12.9, 18.0, 10.5]], ['ONNX', [13.4, 17.5, 7.8]]];
  /* precision of each value: the fastest one for that board (paper, edge-benchmark table) */
  var PREC = [['FP16', 'FP16', null], ['FP32', 'FP32', 'FP32'], ['FP32', 'FP32', 'FP32'],
              ['FP32', 'FP32', 'FP16'], ['FP32', 'FP32', 'FP16'], ['INT8', 'FP32', 'FP32']];
  var BSHORT = ['Nano', 'NX', 'Pi'];
  function precLabel(i) {
    var p = PREC[i].filter(function (u) { return u; }), cnt = {}, main;
    p.forEach(function (u) { cnt[u] = (cnt[u] || 0) + 1; });
    main = Object.keys(cnt).sort(function (a, b) { return cnt[b] - cnt[a]; })[0];
    var ex = PREC[i].map(function (u, j) { return u && u !== main ? BSHORT[j] + ' ' + u : null; }).filter(Boolean);
    return main + (ex.length ? ' &middot; ' + ex.join(', ') : '');
  }

  function esc(s) { return String(s); }
  function fmt(n) { return n.toLocaleString('en-US'); }
  function chip(h) { return '<span class="rs-chip">' + h + '</span>'; }
  /* Fact card: a heading and exactly two short lines. */
  function card(i, head, l1, l2) { return '<div class="rs-check" style="--i:' + i + '"><b>' + head + '</b><span>' + l1 + '</span><span>' + l2 + '</span></div>'; }
  /* Annotation: each box is dragged out by a crosshair from its top-left to its
     bottom-right corner, then its fill appears. All boxes start
     together at `t0` seconds, once the frames are in place. */
  var BOX_T = 1.0;
  function boxSvg(boxes, t0) {
    var W = 960, H = 640, out = '<svg viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="none" aria-hidden="true">';
    boxes.forEach(function (b, j) {
      var w = b[3] * W, h = b[4] * H, x = b[1] * W - w / 2, y = b[2] * H - h / 2, c = CLS[b[0]], d = t0;
      out += '<rect class="rs-bfill" style="--d:' + (d + BOX_T * .75) + 's" x="' + x + '" y="' + y + '" width="' + w + '" height="' + h + '" fill="' + c + '"/>' +
        '<rect class="rs-drag" style="--d:' + d + 's" x="' + x + '" y="' + y + '" width="' + w + '" height="' + h + '" fill="none" stroke="' + c + '"/>' +
        '<g class="rs-cur" style="--d:' + d + 's;--x0:' + x + 'px;--y0:' + y + 'px;--x1:' + (x + w) + 'px;--y1:' + (y + h) + 'px">' +
          '<path d="M-22 0H-7M7 0H22M0 -22V-7M0 7V22" stroke="#fff" stroke-width="4" vector-effect="non-scaling-stroke"/>' +
          '<path d="M-22 0H-7M7 0H22M0 -22V-7M0 7V22" stroke="#0f172a" stroke-width="1.6" vector-effect="non-scaling-stroke"/>' +
          '<circle r="4" fill="#0f172a" stroke="#fff" stroke-width="1.5" vector-effect="non-scaling-stroke"/></g>';
    });
    return out + '</svg>';
  }
  function annotCard(f, i, t0) {
    var cap = f.season.charAt(0).toUpperCase() + f.season.slice(1);
    return '<div class="rs-ann" style="--i:' + i + '"><div class="rs-pill">' + cap + '</div>' +
      '<div class="rs-img"><img src="' + IMG + f.img + '" alt="' + cap + ' UAV frame with annotated junctions" loading="lazy">' + boxSvg(f.boxes, t0) + '</div></div>';
  }

  /* Acquisition collage: each season is shown as an image set, the front frame
     over two plain dashed frames offset behind it, as in the paper's overview
     figure. */
  function sum(a) { return a.reduce(function (x, y) { return x + y; }, 0); }
  function seasonStack(f, i) {
    var cap = f.season.charAt(0).toUpperCase() + f.season.slice(1);
    return '<div class="rs-season" style="--i:' + i + '"><div class="rs-pill">' + cap + '</div>' +
      '<div class="rs-stack"><span class="rs-layer b2"></span><span class="rs-layer b1"></span>' +
      '<div class="rs-layer front"><img src="' + IMG + f.img + '" alt="' + cap + ' UAV frame of a road junction" loading="lazy">' +
      '</div></div></div>';
  }

  /* ------------------------------------------------------------- scenes */
  var STEPS = [
    { g: 1, t: 'Acquisition', h: 'Acquisition', sub: 'A DJI Phantom 4 RTK with a 20 MP RGB camera flew over road junctions in Finland. The same kind of junction appears under summer foliage, autumn colour and winter snow.',
      scene: function () {
        return '<div class="rs-row rs-cols3 rs-cap">' + FRAMES.map(seasonStack).join('') + '</div>' +
          '<div class="rs-checks rs-acq">' +
          card(0, 'Three seasons, 1,416 images', 'Labelled by visual appearance', 'Vegetation, snow cover, illumination') +
          card(1, '62 capture sites', 'Each junction orbited for viewpoints', 'Median 10 frames per site, up to 83') +
          card(2, 'Flight geometry', 'Median altitude about 75 m', 'Oblique &minus;60&deg; and nadir &minus;90&deg; views') + '</div>';
      }, foot: [] },

    { g: 1, t: 'Preprocessing', h: 'Preprocessing', sub: 'Each 20 MP frame is screened, stripped of location data and resampled to a size detectors can train on.',
      scene: function () {
        return resizeScene() +
          '<div class="rs-checks">' + card(0, 'Screening', 'Unusable frames removed', '147 background frames kept') +
          card(1, 'Geo-privacy', 'GPS coordinates withheld', 'Only a 75 m site ID is released') +
          card(2, 'Encoding', 'JPEG quality 75, 4:2:0 chroma', 'No colour correction applied') + '</div>';
      }, foot: [] },

    { g: 1, t: 'Annotation', h: 'Annotation', sub: 'Every junction is boxed with one of three intersection types.',
      scene: function () {
        return '<div class="rs-row rs-cols3 rs-annot">' + FRAMES.map(function (f, i) { return annotCard(f, i, .8); }).join('') + '</div>' +
          '<div class="rs-legend" style="animation-delay:.9s"><span><i style="border-color:' + CLS.roundabout + '"></i>roundabout</span><span><i style="border-color:' + CLS.t_intersection + '"></i>t_intersection</span><span><i style="border-color:' + CLS.x_intersection + '"></i>x_intersection</span></div>' +
          '<div class="rs-checks rs-ann-cards">' + card(0, '3,133 boxes, three classes', '376 roundabouts, 1,464 T, 1,293 X', 'Mean 2.47 boxes per annotated frame') +
          card(1, 'Class by approach legs', 'T-intersection: three legs meet', 'X-intersection: four legs meet') +
          card(2, 'Two-pass review', 'Second annotator checked every image', 'Discrepancies resolved by consensus') + '</div>';
      }, foot: [] },

    { g: 1, t: 'Dataset Split', h: 'Dataset Split', sub: 'Frames from one site never cross splits, so near-duplicate views of the same junction cannot leak from training into testing.',
      scene: function () { return splitScene(); }, foot: [] },

    { g: 2, t: 'Model Zoo', h: 'Model Zoo', sub: 'Seventeen YOLO and RT-DETR configurations, scored on the held-out test split against total latency per image. YOLO26n is carried forward.',
      scene: function () { return zooScene(); }, foot: [] },

    { g: 2, t: 'Cross-validation', h: 'Cross-validation', sub: 'Five site-grouped folds show how much a single split can mislead.',
      scene: function () { return cvScene(); }, foot: [] },

    { g: 2, t: 'Season Transfer', h: 'Season Transfer', sub: 'Leave one season out of training and test on it. Accuracy drops sharply, most of all for winter.',
      scene: function () { return seasonScene(); }, foot: [] },

    { g: 2, t: 'Edge Benchmark', h: 'Edge Benchmark', sub: 'End-to-end speed of YOLO26n on each embedded board and deployment runtime, at the fastest precision for each board. TensorRT runs only on the Jetson boards. The dashed line marks 30 FPS.',
      scene: function () { return benchScene(); }, foot: [] }
  ];

  /* Resize: the original frame with its size; then, in one synced motion, a
     copy of the frame shrinks along a projection into the resized frame while
     the projection (fill and dashed edges) is revealed at the same pace. When
     entering from Acquisition, show() glides the winter photo of the collage
     into the original-frame position first (see flipFromCollage). */
  var T_MOVE = .8, D_MOVE = 1.1, EASE = [.45, .05, .25, 1];
  function resizeScene() {
    var W = 780, H = 290, bx = 50, by = 34, bw = 345, bh = 230, sw = 150, sh = 100, sx = 590, sy = by + (bh - sh) / 2;
    var k = sw / bw, src = IMG + 'winter.jpg', out = '', t1 = T_MOVE + D_MOVE;
    function dim(x1, y1, x2, y2, label, vertical, d) {
      var mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
      return '<g class="rs-fadein" style="--d:' + d + 's"><line x1="' + x1 + '" y1="' + y1 + '" x2="' + x2 + '" y2="' + y2 + '" stroke="#8a96a3" stroke-width="1" marker-start="url(#rs-ar)" marker-end="url(#rs-ar)"/>' +
        '<text class="rs-dimt" x="' + mx + '" y="' + (my + 4) + '" text-anchor="middle"' + (vertical ? ' transform="rotate(-90 ' + mx + ' ' + my + ')"' : '') + '>' + label + '</text></g>';
    }
    /* reveal mask for the projection: its right edge moves with the same timing and easing as the copy */
    var rev = '<rect x="' + (bx + bw) + '" y="0" height="' + H + '" width="' + (reduce ? sx - bx - bw : 0) + '">' +
      (reduce ? '' : '<animate attributeName="width" from="0" to="' + (sx - bx - bw) + '" begin="' + T_MOVE + 's" dur="' + D_MOVE + 's" calcMode="spline" keyTimes="0;1" keySplines="' + EASE.join(' ') + '" fill="freeze"/>') + '</rect>';
    out += '<defs><marker id="rs-ar" viewBox="0 0 8 8" refX="7.5" refY="4" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0.5 L8 4 L0 7.5 z" fill="#8a96a3"/></marker>' +
      '<clipPath id="rs-rev">' + rev + '</clipPath></defs>';
    /* original frame (the element show() glides in from the collage) */
    out += '<text class="rs-fadein ttl" style="--d:.5s" x="' + (bx + bw / 2) + '" y="' + (by - 10) + '" text-anchor="middle">Original frame</text>' +
      '<g class="rs-orig rs-fadein" style="--d:.05s"><image href="' + src + '" x="' + bx + '" y="' + by + '" width="' + bw + '" height="' + bh + '" preserveAspectRatio="none"/>' +
      '<rect x="' + bx + '" y="' + by + '" width="' + bw + '" height="' + bh + '" rx="3" fill="none" stroke="#b8c2cc"/></g>' +
      dim(bx, by + bh + 16, bx + bw, by + bh + 16, '5472 px', false, .6) + dim(bx - 16, by, bx - 16, by + bh, '3648 px', true, .6);
    /* projection: faded fill and dashed edges, revealed together */
    out += '<g clip-path="url(#rs-rev)"><polygon points="' + (bx + bw) + ',' + by + ' ' + sx + ',' + sy + ' ' + sx + ',' + (sy + sh) + ' ' + (bx + bw) + ',' + (by + bh) + '" fill="#e4ebf4"/>' +
      '<g stroke="#9eb9d8" stroke-width="1" stroke-dasharray="4 3"><line x1="' + (bx + bw) + '" y1="' + by + '" x2="' + sx + '" y2="' + sy + '"/><line x1="' + (bx + bw) + '" y1="' + (by + bh) + '" x2="' + sx + '" y2="' + (sy + sh) + '"/></g></g>' +
      '<text class="rs-fadein" style="--d:' + (T_MOVE + .7) + 's" x="' + ((bx + bw + sx) / 2) + '" y="' + (by + bh / 2 - 4) + '" text-anchor="middle">Lanczos resample</text>' +
      '<text class="rs-fadein" style="--d:' + (T_MOVE + .8) + 's" x="' + ((bx + bw + sx) / 2) + '" y="' + (by + bh / 2 + 13) + '" text-anchor="middle">3:2 aspect ratio</text>';
    /* copy: sits exactly on the original, then shrinks into the resized frame */
    out += '<image class="rs-fly" style="--d:' + T_MOVE + 's;--dur:' + D_MOVE + 's;--ease:cubic-bezier(' + EASE.join(',') + ');--to:translate(' + sx + 'px,' + sy + 'px) scale(' + k.toFixed(4) + ') translate(' + (-bx) + 'px,' + (-by) + 'px)" href="' + src + '" x="' + bx + '" y="' + by + '" width="' + bw + '" height="' + bh + '" preserveAspectRatio="none"/>' +
      '<rect class="rs-fadein" style="--d:' + t1 + 's" x="' + sx + '" y="' + sy + '" width="' + sw + '" height="' + sh + '" rx="2" fill="none" stroke="#2563eb" stroke-width="1.5"/>' +
      '<text class="rs-fadein" style="--d:' + t1 + 's;fill:#2563eb;font-weight:700" x="' + (sx + sw / 2) + '" y="' + (sy - 10) + '" text-anchor="middle">Resized frame</text>' +
      dim(sx, sy + sh + 16, sx + sw, sy + sh + 16, '960 px', false, t1 + .1) + dim(sx + sw + 16, sy, sx + sw + 16, sy + sh, '640 px', true, t1 + .1);
    return '<svg class="rs-svg rs-resize" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Original 5472 by 3648 pixel frame resampled to 960 by 640 pixels">' + out + '</svg>';
  }

  /* Shared-element transition from Acquisition: the middle (winter) photo of the
     collage glides and scales into the original-frame position. */
  function flipFromCollage(from) {
    var svg = stage.querySelector('.rs-resize'), g = svg && svg.querySelector('.rs-orig');
    if (!g || !g.animate) return;
    svg.style.animation = 'none'; g.style.animation = 'none'; g.style.opacity = '1';
    var to = g.getBoundingClientRect(), f = svg.getBoundingClientRect().width / 780;
    if (!to.width || !f) return;
    var dx = (from.left - to.left) / f, dy = (from.top - to.top) / f, k = from.width / to.width;
    g.animate([{ transform: 'translate(' + dx + 'px,' + dy + 'px) scale(' + k + ')' }, { transform: 'none' }],
      { duration: 700, easing: 'cubic-bezier(.2,.8,.2,1)' });
  }

  /* Carry-over into Annotation: the resized winter frame glides into the middle card. */
  function flipIntoAnnotation(from) {
    var row = stage.querySelector('.rs-annot'), card = stage.querySelectorAll('.rs-ann')[1], img = card && card.querySelector('.rs-img');
    if (!img || !img.animate || !from.width) return;
    /* the row's scene-entry fade/slide would hide the image and shift its target; the other two cards keep their own entry */
    row.style.animation = 'none'; card.style.animation = 'none';
    var to = img.getBoundingClientRect();
    if (!to.width) return;
    img.style.transformOrigin = '0 0';
    img.animate([{ transform: 'translate(' + (from.left - to.left) + 'px,' + (from.top - to.top) + 'px) scale(' + (from.width / to.width) + ')' }, { transform: 'none' }],
      { duration: 700, easing: 'cubic-bezier(.2,.8,.2,1)' });
  }

  function splitScene() {
    var W = 760, labW = 100, totW = 70, barW = W - labW - totW, rowH = 26, gap = 6, grpGap = 34, y = 30, out = '';
    var cols = ['#1d4ed8', '#60a5fa', '#bfdbfe'], ink = ['#fff', '#0f172a', '#1e3a8a'], names = ['Train', 'Valid', 'Test'], rid = 0, defs = '';
    out += '<g class="rs-fadein">';
    names.forEach(function (n, i) { out += '<rect x="' + (labW + i * 90) + '" y="4" width="12" height="12" rx="2" fill="' + cols[i] + '"/><text x="' + (labW + i * 90 + 18) + '" y="14">' + n + '</text>'; });
    out += '<text x="' + (W - totW + 8) + '" y="14">total</text></g>';
    var d = 0, H;
    SPLIT.forEach(function (s, si) {
      if (si === 3) { out += '<line class="grid" x1="' + labW + '" x2="' + W + '" y1="' + (y - 11) + '" y2="' + (y - 11) + '"/>'; }
      out += '<text x="0" y="' + (y + rowH - 4) + '" class="ttl">' + s.k + '</text>';
      if (si < 3) out += '<text class="rs-fadein" style="--d:.6s;font-size:11px" x="0" y="' + (y + rowH + 11) + '">' + (Math.round(sum(s.img) / sum(SPLIT[3].img) * 1000) / 10) + '% of images</text>';
      [['img', 'images'], ['ins', 'instances']].forEach(function (r, ri) {
        /* one continuous left-to-right fill per row: train, then valid, then test;
           each segment's duration is proportional to its width, so the speed is constant */
        var vals = s[r[0]], tot = vals[0] + vals[1] + vals[2], x = labW, yy = y + ri * (rowH + gap), t = .15 + d * .12, FILL = 1.0;
        /* one bar per row: segments butt together inside a rounded clip, split by hairlines */
        var cid = 'rs-row' + (rid++);
        defs += '<clipPath id="' + cid + '"><rect x="' + labW + '" y="' + yy + '" width="' + barW + '" height="' + rowH + '" rx="4"/></clipPath>';
        out += '<g clip-path="url(#' + cid + ')">';
        var lab = '';
        vals.forEach(function (v, i) {
          var w = barW * v / tot, dur = FILL * v / tot;
          out += '<rect class="rs-grow" style="--d:' + t.toFixed(3) + 's;animation-duration:' + dur.toFixed(3) + 's;animation-timing-function:linear" x="' + x + '" y="' + yy + '" width="' + (w + .5) + '" height="' + rowH + '" fill="' + cols[i] + '"/>';
          if (i) out += '<line class="rs-fadein" style="--d:' + t.toFixed(3) + 's" x1="' + x + '" x2="' + x + '" y1="' + yy + '" y2="' + (yy + rowH) + '" stroke="#fff" stroke-width="1.5"/>';
          t += dur;
          if (w > 30) lab += '<text class="rs-fadein" style="--d:' + t.toFixed(3) + 's;fill:' + ink[i] + ';font-weight:700;font-size:11px" x="' + (x + w / 2) + '" y="' + (yy + rowH / 2 + 4) + '" text-anchor="middle">' + fmt(v) + '</text>';
          x += w;
        });
        out += '</g>' + lab;
        out += '<text class="rs-fadein" style="--d:' + t.toFixed(3) + 's" x="' + (W - totW + 8) + '" y="' + (yy + rowH / 2 + 4) + '">' + fmt(tot) + (ri ? ' inst.' : ' img.') + '</text>';
        d++;
      });
      y += 2 * rowH + gap + grpGap;
    });
    H = y - grpGap + 8;
    return '<svg class="rs-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Images and instances per season split into train, valid and test"><defs>' + defs + '</defs>' + out + '</svg>';
  }

  function zooScene() {
    var W = 760, H = 386, L = 54, R = 16, T = 14, B = 46, out = '';
    var x0 = Math.log(.5), x1 = Math.log(8), y0 = .38, y1 = .5;
    function X(v) { return L + (Math.log(v) - x0) / (x1 - x0) * (W - L - R); }
    function Y(v) { return T + (y1 - v) / (y1 - y0) * (H - T - B); }
    [.38, .40, .42, .44, .46, .48, .50].forEach(function (t) { out += '<line class="grid" x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(t) + '" y2="' + Y(t) + '"/><text x="' + (L - 8) + '" y="' + (Y(t) + 4) + '" text-anchor="end">' + t.toFixed(2) + '</text>'; });
    [.5, 1, 2, 4, 8].forEach(function (t) { out += '<line class="axis" x1="' + X(t) + '" x2="' + X(t) + '" y1="' + (H - B) + '" y2="' + (H - B + 5) + '"/><text x="' + X(t) + '" y="' + (H - B + 19) + '" text-anchor="middle">' + t + '</text>'; });
    out += '<line class="axis" x1="' + L + '" x2="' + (W - R) + '" y1="' + (H - B) + '" y2="' + (H - B) + '"/>' +
           '<text x="' + ((L + W - R) / 2) + '" y="' + (H - 6) + '" text-anchor="middle">total latency (ms per image, log scale)</text>' +
           '<text transform="translate(14 ' + ((T + H - B) / 2) + ') rotate(-90)" text-anchor="middle">mAP50:95 (test split)</text>';
    /* timed by model scale, not by line length: all n models appear together, then s, m,
       l and x (TR / 4 apart). Each line segment draws in the interval between its two
       scales, so RT-DETR (l and x only) joins at the l step instead of starting with n. */
    var size = { n: 4, s: 5.2, m: 6.4, l: 7.6, x: 9 }, SC = 'nsmlx', fams = {}, lg = '', lx = L + 8, D0 = .2, TR = 1.5, STEP = TR / 4;
    ZOO.forEach(function (m) { var f = m[0].indexOf('rtdetr') === 0 ? 'rtdetr' : m[0].replace(/[nsmlx]$/, ''); (fams[f] = fams[f] || []).push(m); });
    function tOf(m) { return D0 + SC.indexOf(m[0].charAt(m[0].length - 1)) * STEP; }
    Object.keys(FAM).forEach(function (f) {
      var ms = fams[f];
      for (var j = 1; j < ms.length; j++) {
        var t0 = tOf(ms[j - 1]), t1 = tOf(ms[j]);
        out += '<path class="rs-trace" style="--d:' + t0.toFixed(3) + 's;animation-duration:' + (t1 - t0).toFixed(3) + 's;animation-timing-function:linear" pathLength="100" d="M' +
          X(ms[j - 1][2]) + ' ' + Y(ms[j - 1][1]) + ' L' + X(ms[j][2]) + ' ' + Y(ms[j][1]) + '" fill="none" stroke="' + FAM[f] + '" stroke-width="1.5" stroke-opacity=".45"/>';
      }
      ms.forEach(function (m) {
        var v = m[0].charAt(m[0].length - 1);
        out += '<circle class="rs-pop" style="--d:' + tOf(m).toFixed(3) + 's" cx="' + X(m[2]) + '" cy="' + Y(m[1]) + '" r="' + size[v] + '" fill="' + FAM[f] + '" fill-opacity=".9" stroke="#fff" stroke-width="1.2"><title>' + m[0] + ': mAP ' + m[1] + ', ' + m[2] + ' ms</title></circle>';
      });
      lg += '<circle cx="' + lx + '" cy="' + (T + 8) + '" r="5" fill="' + FAM[f] + '"/><text x="' + (lx + 10) + '" y="' + (T + 12) + '">' + FAMNAME[f] + '</text>'; lx += 90;
    });
    /* scale key: real dot sizes from n to x */
    lg += '<text x="' + (lx + 4) + '" y="' + (T + 12) + '">model scale</text><text x="' + (lx + 84) + '" y="' + (T + 12) + '">n</text>';
    var kx = lx + 100;
    ['n', 's', 'm', 'l', 'x'].forEach(function (k) { kx += size[k]; lg += '<circle cx="' + kx + '" cy="' + (T + 8) + '" r="' + size[k] + '" fill="#94a3b8"/>'; kx += size[k] + 4; });
    lg += '<text x="' + (kx + 2) + '" y="' + (T + 12) + '">x</text>';
    lg = '<g class="rs-fadein" style="--d:.1s">' + lg + '</g>';
    var yn = ZOO[10], tEnd = D0 + TR + .15;
    out += '<circle class="rs-ring" style="--d:' + tEnd + 's" cx="' + X(yn[2]) + '" cy="' + Y(yn[1]) + '" r="11"/>' +
           '<text class="rs-fadein rs-halo" style="--d:' + (tEnd + .15) + 's" x="' + (X(yn[2]) - 12) + '" y="' + (Y(yn[1]) - 30) + '"><tspan class="rs-callout">Selected: YOLO26n</tspan> &middot; 0.433 at 0.61 ms</text>' +
           '<text class="rs-fadein rs-halo" style="--d:' + (tEnd + .25) + 's" x="' + (X(7.45) - 16) + '" y="' + (Y(.4881) + 4) + '" text-anchor="end"><tspan class="rs-callout">Most accurate: RT-DETR-x</tspan> &middot; 0.488 at 7.45 ms</text>';
    return '<svg class="rs-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Accuracy versus latency for 17 detectors">' + out + lg + '</svg>';
  }

  function cvScene() {
    var W = 760, H = 405, L = 90, R = 24, a = .41, b = .49, y1 = 90, y2 = 270, ax = 340, out = '';
    function X(v) { return L + (v - a) / (b - a) * (W - L - R); }
    [.42, .44, .46, .48].forEach(function (t) { out += '<line class="grid" x1="' + X(t) + '" x2="' + X(t) + '" y1="10" y2="' + ax + '"/><text x="' + X(t) + '" y="' + (ax + 22) + '" text-anchor="middle">' + t.toFixed(2) + '</text>'; });
    out += '<line class="axis" x1="' + L + '" x2="' + (W - R) + '" y1="' + ax + '" y2="' + ax + '"/><text x="' + ((L + W - R) / 2) + '" y="' + (ax + 48) + '" text-anchor="middle">mAP50:95 on the held-out test split</text>';
    /* Smooth sequence, each stage starting as the previous one settles. The band and the
       guide line animate their real geometry (SMIL), so the rounded ends and the dashes
       never stretch; dots use a gentle fade-and-grow instead of a springy pop. */
    var SPL = 'calcMode="spline" keyTimes="0;1" keySplines=".25 .1 .25 1" fill="freeze"';
    function grow(attr, from, to, begin, dur) { return reduce ? '' : '<animate attributeName="' + attr + '" from="' + from + '" to="' + to + '" begin="' + begin + 's" dur="' + dur + 's" ' + SPL + '/>'; }
    var xm = X(KMEAN), xa = X(KCI[0]), xb = X(KCI[1]), gy0 = y1 + 8, gy1 = y2 - 10;
    /* 1. the single-split result, as usually reported */
    out += '<text class="rs-fadein ttl" style="--d:.1s" x="0" y="' + (y1 + 6) + '">single run</text>' +
           '<circle class="rs-soft" style="--d:.15s" cx="' + X(KSINGLE) + '" cy="' + y1 + '" r="8" fill="#ea580c"/>' +
           '<text class="rs-fadein rs-callout" style="--d:.35s" x="' + X(KSINGLE) + '" y="' + (y1 - 22) + '" text-anchor="middle">0.4330</text>';
    /* 2. the mean lands, then the 95% band expands outward from it at a steady pace and each
          fold dot appears the moment the band's edge reaches it (the band reveals the folds) */
    var B0 = .85, BD = .55;
    function lin(attr, from, to) { return reduce ? '' : '<animate attributeName="' + attr + '" from="' + from + '" to="' + to + '" begin="' + B0 + 's" dur="' + BD + 's" fill="freeze"/>'; }
    out += '<text class="rs-fadein ttl" style="--d:.6s" x="0" y="' + (y2 + 6) + '">5-fold</text>' +
           '<rect x="' + (reduce ? xa : xm) + '" y="' + (y2 - 10) + '" width="' + (reduce ? xb - xa : 0) + '" height="20" rx="10" fill="#bfdbfe">' +
             lin('x', xm, xa) + lin('width', 0, xb - xa) + '</rect>';
    FOLDS.forEach(function (v, i) {
      var xv = X(v), p = xv < xm ? (xm - xv) / (xm - xa) : (xv - xm) / (xb - xm), t = B0 + BD * Math.min(1, p) - .1;
      out += '<circle class="rs-soft" style="--d:' + t.toFixed(3) + 's;animation-duration:.35s" cx="' + xv + '" cy="' + y2 + '" r="5" fill="#2563eb" fill-opacity=".7"><title>fold ' + (i + 1) + ': ' + v + '</title></circle>';
    });
    out += '<circle class="rs-soft" style="--d:.7s" cx="' + xm + '" cy="' + y2 + '" r="9" fill="#2563eb" stroke="#fff" stroke-width="2"/>' +
           '<text class="rs-fadein rs-callout" style="--d:.85s" x="' + xm + '" y="' + (y2 - 30) + '" text-anchor="middle">0.4487 mean</text>' +
           '<text class="rs-fadein" style="--d:' + (B0 + BD) + 's" x="' + xm + '" y="' + (y2 + 31) + '" text-anchor="middle">95% CI [0.4193, 0.4782]</text>';
    /* 4. where the single run falls against the cross-validated estimate */
    out += '<line x1="' + X(KSINGLE) + '" x2="' + X(KSINGLE) + '" y1="' + gy0 + '" y2="' + (reduce ? gy1 : gy0) + '" stroke="#ea580c" stroke-width="1.5" stroke-dasharray="4 4" opacity=".6">' +
             grow('y2', gy0, gy1, 1.55, .5) + '</line>' +
           '<circle class="rs-soft" style="--d:2.0s" cx="' + X(KSINGLE) + '" cy="' + y2 + '" r="4" fill="none" stroke="#ea580c" stroke-width="2"/>';
    return '<svg class="rs-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Five-fold cross-validation mean and interval versus a single run">' + out + '</svg>';
  }
  function seasonScene() {
    var W = 760, H = 405, L = 90, R = 30, ax = 342, out = '';
    function X(v) { return L + v / .55 * (W - L - R); }
    [0, .1, .2, .3, .4, .5].forEach(function (t) { out += '<line class="grid" x1="' + X(t) + '" x2="' + X(t) + '" y1="30" y2="' + ax + '"/><text x="' + X(t) + '" y="' + (ax + 22) + '" text-anchor="middle">' + t.toFixed(1) + '</text>'; });
    out += '<text x="' + ((L + W - R) / 2) + '" y="' + (ax + 46) + '" text-anchor="middle">mAP50:95 on the held-out season</text>';
    out += '<circle cx="' + (L + 6) + '" cy="10" r="5" fill="#ea580c"/><text x="' + (L + 16) + '" y="14">season held out of training</text><circle cx="' + (L + 200) + '" cy="10" r="5" fill="#2563eb"/><text x="' + (L + 210) + '" y="14">trained on all seasons</text>';
    /* all seasons together: the all-seasons score appears, then a dot slides left to the
       held-out score (turning orange) with the grey bar trailing it; then the drop is labelled */
    LOSO.forEach(function (r, i) {
      var y = 92 + i * 104, d = .2, xa = X(r[2]), xh = X(r[1]);
      out += '<text x="0" y="' + (y + 4) + '" class="ttl">' + r[0] + '</text>' +
        '<line class="rs-growl" style="--d:' + (d + .35) + 's" x1="' + xh + '" x2="' + xa + '" y1="' + y + '" y2="' + y + '" stroke="#cbd5e1" stroke-width="8" stroke-linecap="round"/>' +
        '<circle class="rs-pop" style="--d:' + d + 's" cx="' + xa + '" cy="' + y + '" r="9" fill="#2563eb"/>' +
        '<text class="rs-fadein rs-callout" style="--d:' + (d + .15) + 's" x="' + xa + '" y="' + (y - 16) + '" text-anchor="middle">' + r[2].toFixed(2) + '</text>' +
        '<circle class="rs-slide" style="--d:' + (d + .35) + 's;--dx:' + (xa - xh).toFixed(1) + 'px" cx="' + xh + '" cy="' + y + '" r="9" fill="#ea580c"/>' +
        '<text class="rs-fadein rs-callout" style="--d:' + (d + 1.05) + 's" x="' + xh + '" y="' + (y - 16) + '" text-anchor="middle">' + r[1].toFixed(2) + '</text>' +
        '<text class="rs-fadein" style="--d:' + (d + 1.15) + 's;fill:#b91c1c;font-weight:700" x="' + (xa + 18) + '" y="' + (y + 4) + '">&minus;' + (r[2] - r[1]).toFixed(2) + '</text>';
    });
    return '<svg class="rs-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Accuracy when each season is held out of training versus trained on all seasons">' + out + '</svg>';
  }

  /* Grouped by runtime, one bar per board. Each board's bars rise together with a symmetric
     ease, so at GROW / 2 they are visibly half grown, and the next board starts then. A board that cannot run a runtime (TensorRT on
     the Pi 5, no NVIDIA GPU) is left out of that group and the remaining bars are centred,
     so the group has no gap; the step caption states why. */
  function benchScene() {
    var GROW = .8, W = 760, H = 386, L = 46, R = 10, T = 28, B = 40, out = '', n = BENCH.length, gw = (W - L - R) / n, bw = gw / 4.2;
    var lmax = Math.log10(150);
    function Y(v) { return T + (1 - Math.log10(Math.max(v, 1)) / lmax) * (H - T - B); }
    [1, 3, 10, 30, 100].forEach(function (t) { out += '<line class="grid" x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(t) + '" y2="' + Y(t) + '"/><text x="' + (L - 8) + '" y="' + (Y(t) + 4) + '" text-anchor="end">' + t + '</text>'; });
    out += '<text transform="translate(12 ' + ((T + H - B) / 2) + ') rotate(-90)" text-anchor="middle">frames per second (log)</text>';
    out += '<line class="rs-fadein" style="--d:.2s" x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(30) + '" y2="' + Y(30) + '" stroke="#475569" stroke-width="1.5" stroke-dasharray="5 4"/>' +
           '<text class="rs-fadein rs-halo" style="--d:.4s" x="' + (W - R) + '" y="' + (Y(30) - 6) + '" text-anchor="end"><tspan class="rs-callout">Real-time criterion</tspan> &middot; 30 FPS</text>';
    BENCH.forEach(function (f, i) {
      var gx = L + i * gw + gw / 2, have = f[1].filter(function (u) { return u != null; }).length, k = 0;
      out += '<g>' + (have < BOARDS.length ? '<title>' + f[0] + ': Jetson boards only (needs an NVIDIA GPU)</title>' : '');
      f[1].forEach(function (v, j) {
        if (v == null) return;
        var x = gx + (k++ - (have - 1) / 2) * (bw + 3) - bw / 2, y = Y(v), d = .45 + j * GROW / 2;
        out += '<rect class="rs-growy" style="--d:' + d + 's;animation-duration:' + GROW + 's;animation-timing-function:cubic-bezier(.45,0,.55,1)" x="' + x + '" y="' + y + '" width="' + bw + '" height="' + (H - B - y) + '" rx="3" fill="' + BOARDS[j][1] + '"><title>' + BOARDS[j][0] + ', ' + f[0] + ' ' + PREC[i][j] + ': ' + v + ' FPS</title></rect>' +
               '<text class="rs-fadein rs-halo" style="--d:' + (d + .6) + 's;font-weight:700;font-size:11px;fill:#1e293b" x="' + (x + bw / 2) + '" y="' + (y - 4) + '" text-anchor="middle">' + Math.round(v) + '</text>';
      });
      out += '</g><text x="' + gx + '" y="' + (H - B + 18) + '" text-anchor="middle" class="ttl" style="font-size:12px">' + f[0] + '</text>' +
        '<text x="' + gx + '" y="' + (H - B + 32) + '" text-anchor="middle" style="font-size:10.5px">' + precLabel(i) + '</text>';
    });
    var lx = L + 6;
    BOARDS.forEach(function (b, j) { out += '<g class="rs-fadein" style="--d:' + (.45 + j * GROW / 2) + 's"><rect x="' + lx + '" y="6" width="12" height="12" rx="2" fill="' + b[1] + '"/><text x="' + (lx + 18) + '" y="16">' + b[0] + '</text></g>'; lx += 100; });
    return '<svg class="rs-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Frames per second per deployment runtime on three boards; TensorRT on the Jetson boards only">' + out + '</svg>';
  }



  /* ------------------------------------------------------------ chrome */
  var rail = root.querySelector('.rs-rail-list'), stage = root.querySelector('.rs-stage-body');
  var btnPlay = root.querySelector('[data-act=play]'), btnPrev = root.querySelector('[data-act=prev]'), btnNext = root.querySelector('[data-act=next]');
  var reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  var cur = -1, playing = !reduce, timer = null, visible = false, hovering = false;

  /* Horizontal timeline: one group per phase (named in the stage tag, coloured
     by phase here), a node per step, and a connector from each node to the next
     that fills while the step plays. */
  var html = '', GROUP = { 1: 'Dataset construction', 2: 'Model evaluation' };
  [1, 2].forEach(function (g) {
    var n = STEPS.filter(function (s) { return s.g === g; }).length;
    html += '<div class="rs-group g' + g + '" style="--n:' + n + '" role="group" aria-label="' + GROUP[g] + '"><div class="rs-group-steps">';
    STEPS.forEach(function (s, i) {
      if (s.g !== g) return;
      html += '<button class="rs-step g' + s.g + (i === STEPS.length - 1 ? ' last' : '') + '" type="button" data-i="' + i + '" aria-label="Step ' + (i + 1) + ': ' + s.t + '"><span class="bar"></span><span class="n" aria-hidden="true"></span><span class="t">' + s.t + '</span></button>';
    });
    html += '</div></div>';
  });
  rail.innerHTML = html;
  var btns = rail.querySelectorAll('.rs-step');

  function counters() {
    stage.querySelectorAll('[data-count]').forEach(function (el) {
      var to = +el.getAttribute('data-count'), t0 = null;
      if (reduce) { el.textContent = fmt(to); return; }
      (function tick(t) { if (t0 === null) t0 = t; var p = Math.min(1, (t - t0) / 1400); el.textContent = fmt(Math.round(to * (1 - Math.pow(1 - p, 3)))); if (p < 1 && el.isConnected) requestAnimationFrame(tick); })(performance.now());
    });
  }

  function stepHtml(k) {
    var s = STEPS[k];
    return '<div class="rs-kicker g' + s.g + '">' + GROUP[s.g] + '</div><div class="rs-head"><h3>' + s.h + '</h3></div>' +
      '<p class="rs-sub">' + s.sub + '</p><div class="rs-scene">' + s.scene() + '</div>' +
      (s.foot.length ? '<div class="rs-foot">' + s.foot.join('') + '</div>' : '');
  }

  /* Constant canvas: render every step off-screen at the current width and lock
     the stage to the tallest, so the panel does not jump between steps. Narrow
     screens keep their natural height. */
  function fit() {
    if (window.innerWidth <= 900) { stage.style.minHeight = ''; return; }
    var host = stage.parentNode, m = document.createElement('div'), mx = 0;
    m.className = 'rs-stage-body'; m.setAttribute('aria-hidden', 'true');
    m.style.cssText = 'position:absolute;top:0;left:0;visibility:hidden;pointer-events:none;min-height:0;width:' + stage.clientWidth + 'px';
    host.appendChild(m);
    STEPS.forEach(function (_, k) { m.innerHTML = stepHtml(k); mx = Math.max(mx, m.offsetHeight); });
    host.removeChild(m);
    stage.style.minHeight = Math.ceil(mx) + 'px';
  }

  function show(i) {
    var prev = cur, from = null;
    cur = (i + STEPS.length) % STEPS.length;
    var src = null;
    if (!reduce && prev === 0 && cur === 1) src = stage.querySelectorAll('.rs-layer.front')[1];
    if (!reduce && prev === 1 && cur === 2) src = stage.querySelector('.rs-fly');
    if (src) from = src.getBoundingClientRect();
    stage.innerHTML = stepHtml(cur);
    if (from && cur === 1) flipFromCollage(from);
    if (from && cur === 2) flipIntoAnnotation(from);
    btns.forEach(function (b, k) {
      b.classList.toggle('active', k === cur); b.classList.toggle('done', k < cur);
      b.classList.remove('playing'); b.style.setProperty('--dur', DUR + 'ms');
      if (k === cur) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
    });
    counters(); schedule();
  }

  function schedule() {
    clearTimeout(timer);
    var b = btns[cur];
    if (!b) return;
    b.classList.remove('playing'); void b.offsetWidth;
    if (playing && visible && !hovering) {
      b.classList.add('playing');
      timer = setTimeout(function () { show(cur + 1); }, DUR);
    }
  }
  function setPlaying(p) {
    playing = p; btnPlay.setAttribute('aria-pressed', p); btnPlay.innerHTML = p ? '&#10074;&#10074;' : '&#9654;'; btnPlay.setAttribute('aria-label', p ? 'Pause' : 'Play'); schedule();
  }

  rail.addEventListener('click', function (e) { var b = e.target.closest('.rs-step'); if (b) { show(+b.dataset.i); } });
  btnPrev.addEventListener('click', function () { show(cur - 1); });
  btnNext.addEventListener('click', function () { show(cur + 1); });
  btnPlay.addEventListener('click', function () { setPlaying(!playing); });
  root.addEventListener('mouseenter', function () { hovering = true; schedule(); });
  root.addEventListener('mouseleave', function () { hovering = false; schedule(); });
  root.addEventListener('keydown', function (e) {
    if (e.key === 'ArrowRight') { show(cur + 1); e.preventDefault(); }
    if (e.key === 'ArrowLeft') { show(cur - 1); e.preventDefault(); }
  });

  setPlaying(playing);
  show(0);
  fit();
  var fitT = null;
  window.addEventListener('resize', function () { clearTimeout(fitT); fitT = setTimeout(fit, 150); });
  window.addEventListener('load', fit);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(fit);
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (en) { visible = en[0].isIntersecting; schedule(); }, { threshold: .35 }).observe(root);
  } else { visible = true; schedule(); }
})();
