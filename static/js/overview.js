/* Animated pipeline overview. All numbers come from the project's result files
   (dataset composition, baseline_results.json, kfold_results.json,
   fig_loso_paired.json, bench/result/*.json). */
(function () {
  'use strict';
  var root = document.getElementById('rs-flow');
  if (!root) return;

  var DUR = 8000;
  var CLS = { roundabout: '#2563eb', t_intersection: '#10b981', x_intersection: '#f59e0b' };
  var SEASON = { summer: '#16a34a', winter: '#2563eb', autumn: '#ea580c' };
  var IMG = 'static/images/overview/';

  var FRAMES = [
    { season: 'summer', img: 'summer.jpg', boxes: [['roundabout', .463, .5945, .4948, .6641]] },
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

  function esc(s) { return String(s); }
  function fmt(n) { return n.toLocaleString('en-US'); }
  function chip(h) { return '<span class="rs-chip">' + h + '</span>'; }
  /* Fact card: a heading and exactly two short lines. */
  function card(i, head, l1, l2) { return '<div class="rs-check" style="--i:' + i + '"><b>' + head + '</b><span>' + l1 + '</span><span>' + l2 + '</span></div>'; }
  function boxSvg(boxes, base) {
    var W = 960, H = 640, out = '<svg viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="none" aria-hidden="true">';
    boxes.forEach(function (b, i) {
      var w = b[3] * W, h = b[4] * H, x = b[1] * W - w / 2, y = b[2] * H - h / 2, c = CLS[b[0]];
      out += '<rect class="rs-boxfill" style="--i:' + (i + base) + '" x="' + x + '" y="' + y + '" width="' + w + '" height="' + h + '" fill="' + c + '"/>' +
             '<rect class="rs-box" style="--i:' + (i + base) + '" x="' + x + '" y="' + y + '" width="' + w + '" height="' + h + '" stroke="' + c + '"/>';
    });
    return out + '</svg>';
  }
  function frameCard(f, i, withBoxes) {
    var cap = f.season.charAt(0).toUpperCase() + f.season.slice(1);
    return '<div class="rs-card" style="--i:' + i + '"><div class="lab"><span class="rs-dot" style="background:' + SEASON[f.season] + '"></span>' + cap + '</div>' +
      '<div class="rs-img"><img src="' + IMG + f.img + '" alt="' + cap + ' UAV frame of a road junction" loading="lazy">' +
      (withBoxes ? boxSvg(f.boxes, i) : '') + '</div></div>';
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
        return '<div class="rs-pre"><div class="big"><div class="rs-img" style="aspect-ratio:3/2"><img src="' + IMG + 'winter.jpg" alt="Original winter frame" loading="lazy"></div><div class="rs-dim">Original 5472 &times; 3648 px</div></div>' +
          '<div class="rs-arrow"><svg viewBox="0 0 120 28"><path d="M4 14 H108 M98 6 L110 14 L98 22" fill="none" stroke="#64748b" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>Lanczos resample<br>3:2 aspect ratio</div>' +
          '<div class="small"><div class="rs-img" style="aspect-ratio:3/2"><img src="' + IMG + 'winter.jpg" alt="Resized winter frame" loading="lazy"></div><div class="rs-dim">Resized 960 &times; 640 px</div></div></div>' +
          '<div class="rs-checks">' + card(0, 'Screening', 'Unusable frames removed', '147 background frames kept') +
          card(1, 'Geo-privacy', 'GPS coordinates withheld', 'Only a 75 m site ID is released') +
          card(2, 'Encoding', 'JPEG quality 75, 4:2:0 chroma', 'No colour correction applied') + '</div>';
      }, foot: [] },

    { g: 1, t: 'Annotation', h: 'Annotation', sub: 'Every junction is boxed with one of three intersection types.',
      scene: function () {
        return '<div class="rs-row rs-cols3">' + FRAMES.map(function (f, i) { return frameCard(f, i, true); }).join('') + '</div>' +
          '<div class="rs-legend"><span><i style="border-color:' + CLS.roundabout + '"></i>roundabout</span><span><i style="border-color:' + CLS.t_intersection + '"></i>t_intersection</span><span><i style="border-color:' + CLS.x_intersection + '"></i>x_intersection</span></div>';
      }, foot: [chip('<b>3,133</b> boxes'), chip('<b>376</b> roundabouts'), chip('<b>1,464</b> T'), chip('<b>1,293</b> X')] },

    { g: 1, t: 'Dataset Split', h: 'Dataset Split', sub: 'Frames from one site never cross splits, so near-duplicate views of the same junction cannot leak from training into testing.',
      scene: function () { return splitScene(); }, foot: [chip('Train <b>977</b>'), chip('Valid <b>210</b>'), chip('Test <b>229</b> images')] },

    { g: 2, t: 'Model Zoo', h: 'Model Zoo', sub: 'Seventeen YOLO and RT-DETR configurations, scored on the held-out test split against total latency per image. YOLO26n is carried forward.',
      scene: function () { return zooScene(); }, foot: [chip('<b>17</b> configurations'), chip('RT-DETR-x best: <b>0.488</b> mAP'), chip('YOLO26n: <b>0.433</b> mAP at <b>0.61 ms</b>')] },

    { g: 2, t: 'Cross-validation', h: 'Cross-validation', sub: 'Five site-grouped folds show how much a single split can mislead.',
      scene: function () { return cvScene(); }, foot: [chip('5-fold mean <b>0.4487</b>'), chip('95% CI <b>0.4193 to 0.4782</b>'), chip('Single run <b>0.4330</b>')] },

    { g: 2, t: 'Season Transfer', h: 'Season Transfer', sub: 'Leave one season out of training and test on it. Accuracy drops sharply, most of all for winter.',
      scene: function () { return seasonScene(); }, foot: [chip('Winter <b>0.394 &rarr; 0.076</b>'), chip('Summer <b>0.491 &rarr; 0.210</b>'), chip('Autumn <b>0.370 &rarr; 0.289</b>')] },

    { g: 2, t: 'Edge Benchmark', h: 'Edge Benchmark', sub: 'End-to-end speed of YOLO26n on embedded boards for each deployment runtime. The dashed line marks 30 FPS.',
      scene: function () { return benchScene(); }, foot: [chip('TensorRT: <b>86</b> and <b>98</b> FPS'), chip('Orin Nano and Orin NX'), chip('Above the <b>30 FPS</b> real-time line')] }
  ];

  function splitScene() {
    var W = 760, labW = 100, totW = 70, barW = W - labW - totW, rowH = 24, gap = 6, grpGap = 22, y = 30, out = '';
    var cols = ['#2563eb', '#7c3aed', '#94a3b8'], names = ['Train', 'Valid', 'Test'];
    out += '<g class="rs-fadein">';
    names.forEach(function (n, i) { out += '<rect x="' + (labW + i * 90) + '" y="4" width="12" height="12" rx="2" fill="' + cols[i] + '"/><text x="' + (labW + i * 90 + 18) + '" y="14">' + n + '</text>'; });
    out += '<text x="' + (W - totW + 8) + '" y="14">total</text></g>';
    var d = 0, H;
    SPLIT.forEach(function (s, si) {
      if (si === 3) { out += '<line class="grid" x1="' + labW + '" x2="' + W + '" y1="' + (y - 11) + '" y2="' + (y - 11) + '"/>'; }
      out += '<text x="0" y="' + (y + rowH - 4) + '" class="ttl">' + s.k + '</text>';
      if (si < 3) out += '<text class="rs-fadein" style="--d:.6s;font-size:11px" x="0" y="' + (y + rowH + 11) + '">' + (Math.round(sum(s.img) / sum(SPLIT[3].img) * 1000) / 10) + '% of images</text>';
      [['img', 'images'], ['ins', 'instances']].forEach(function (r, ri) {
        var vals = s[r[0]], tot = vals[0] + vals[1] + vals[2], x = labW, yy = y + ri * (rowH + gap);
        vals.forEach(function (v, i) {
          var w = barW * v / tot;
          out += '<rect class="rs-grow" style="--d:' + (d * .05 + .1) + 's" x="' + x + '" y="' + yy + '" width="' + (w - 1.5) + '" height="' + rowH + '" rx="3" fill="' + cols[i] + '" opacity="' + (ri ? .78 : 1) + '"/>';
          if (w > 30) out += '<text class="rs-fadein" style="--d:' + (d * .05 + .7) + 's;fill:#fff;font-weight:700;font-size:11px" x="' + (x + w / 2 - 1) + '" y="' + (yy + 16) + '" text-anchor="middle">' + v + '</text>';
          x += w;
        });
        out += '<text class="rs-fadein" style="--d:' + (d * .05 + .8) + 's" x="' + (W - totW + 8) + '" y="' + (yy + 16) + '">' + fmt(tot) + (ri ? ' inst.' : ' img.') + '</text>';
        d++;
      });
      y += 2 * rowH + gap + grpGap;
    });
    H = y - grpGap + 8;
    return '<svg class="rs-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Images and instances per season split into train, valid and test">' + out + '</svg>';
  }

  function zooScene() {
    var W = 760, H = 340, L = 54, R = 16, T = 14, B = 46, out = '';
    var x0 = Math.log(.5), x1 = Math.log(8), y0 = .38, y1 = .5;
    function X(v) { return L + (Math.log(v) - x0) / (x1 - x0) * (W - L - R); }
    function Y(v) { return T + (y1 - v) / (y1 - y0) * (H - T - B); }
    [.38, .40, .42, .44, .46, .48, .50].forEach(function (t) { out += '<line class="grid" x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(t) + '" y2="' + Y(t) + '"/><text x="' + (L - 8) + '" y="' + (Y(t) + 4) + '" text-anchor="end">' + t.toFixed(2) + '</text>'; });
    [.5, 1, 2, 4, 8].forEach(function (t) { out += '<line class="axis" x1="' + X(t) + '" x2="' + X(t) + '" y1="' + (H - B) + '" y2="' + (H - B + 5) + '"/><text x="' + X(t) + '" y="' + (H - B + 19) + '" text-anchor="middle">' + t + '</text>'; });
    out += '<line class="axis" x1="' + L + '" x2="' + (W - R) + '" y1="' + (H - B) + '" y2="' + (H - B) + '"/>' +
           '<text x="' + ((L + W - R) / 2) + '" y="' + (H - 6) + '" text-anchor="middle">total latency (ms per image, log scale)</text>' +
           '<text transform="translate(14 ' + ((T + H - B) / 2) + ') rotate(-90)" text-anchor="middle">mAP50:95 (test split)</text>';
    var size = { n: 4, s: 5.2, m: 6.4, l: 7.6, x: 9 };
    ZOO.forEach(function (m, i) {
      var fam = m[0].replace(/[nsmlx]$/, '').replace(/-$/, ''); fam = m[0].indexOf('rtdetr') === 0 ? 'rtdetr' : fam;
      var v = m[0].charAt(m[0].length - 1), cx = X(m[2]), cy = Y(m[1]);
      out += '<circle class="rs-pop" style="--d:' + (.15 + i * .07) + 's" cx="' + cx + '" cy="' + cy + '" r="' + size[v] + '" fill="' + FAM[fam] + '" fill-opacity=".85" stroke="#fff" stroke-width="1.2"><title>' + m[0] + ': mAP ' + m[1] + ', ' + m[2] + ' ms</title></circle>';
    });
    var yn = ZOO[10];
    out += '<circle class="rs-ring" style="--d:1.6s" cx="' + X(yn[2]) + '" cy="' + Y(yn[1]) + '" r="11"/>' +
           '<text class="rs-fadein rs-callout" style="--d:1.8s" x="' + (X(yn[2]) + 16) + '" y="' + (Y(yn[1]) - 14) + '">YOLO26n carried forward</text>' +
           '<text class="rs-fadein rs-callout" style="--d:1.9s" x="' + (X(7.45) - 8) + '" y="' + (Y(.4881) - 12) + '" text-anchor="end">RT-DETR-x: most accurate, 7.5 ms</text>';
    var lg = '', lx = L + 8;
    Object.keys(FAM).forEach(function (k) { lg += '<circle cx="' + lx + '" cy="' + (T + 8) + '" r="5" fill="' + FAM[k] + '"/><text x="' + (lx + 10) + '" y="' + (T + 12) + '">' + FAMNAME[k] + '</text>'; lx += 90; });
    lg += '<text x="' + lx + '" y="' + (T + 12) + '">dot size: n &lt; s &lt; m &lt; l &lt; x</text>';
    return '<svg class="rs-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Accuracy versus latency for 17 detectors">' + out + '<g class="rs-fadein">' + lg + '</g></svg>';
  }

  function cvScene() {
    var W = 760, H = 270, L = 90, R = 24, a = .41, b = .49, out = '';
    function X(v) { return L + (v - a) / (b - a) * (W - L - R); }
    [.42, .44, .46, .48].forEach(function (t) { out += '<line class="grid" x1="' + X(t) + '" x2="' + X(t) + '" y1="10" y2="210"/><text x="' + X(t) + '" y="232" text-anchor="middle">' + t.toFixed(2) + '</text>'; });
    out += '<line class="axis" x1="' + L + '" x2="' + (W - R) + '" y1="210" y2="210"/><text x="' + ((L + W - R) / 2) + '" y="258" text-anchor="middle">mAP50:95 on the held-out test split</text>';
    out += '<text x="0" y="68" class="ttl">single run</text><text x="0" y="168" class="ttl">5-fold</text>';
    out += '<line class="rs-dash" style="--d:.3s" x1="' + X(KSINGLE) + '" x2="' + X(KSINGLE) + '" y1="62" y2="168" stroke="#ea580c" stroke-width="1.5" stroke-dasharray="4 4" opacity=".5"/>';
    out += '<circle class="rs-pop" style="--d:.2s" cx="' + X(KSINGLE) + '" cy="62" r="8" fill="#ea580c"/><text class="rs-fadein rs-callout" style="--d:.6s" x="' + X(KSINGLE) + '" y="40" text-anchor="middle">0.4330</text>';
    out += '<rect class="rs-grow" style="--d:.8s" x="' + X(KCI[0]) + '" y="158" width="' + (X(KCI[1]) - X(KCI[0])) + '" height="20" rx="10" fill="#bfdbfe"/>';
    FOLDS.forEach(function (v, i) { out += '<circle class="rs-pop" style="--d:' + (1 + i * .18) + 's" cx="' + X(v) + '" cy="168" r="4.5" fill="#2563eb" opacity=".65"><title>fold ' + (i + 1) + ': ' + v + '</title></circle>'; });
    out += '<circle class="rs-pop" style="--d:2s" cx="' + X(KMEAN) + '" cy="168" r="9" fill="#2563eb" stroke="#fff" stroke-width="2"/>' +
           '<text class="rs-fadein rs-callout" style="--d:2.2s" x="' + X(KMEAN) + '" y="138" text-anchor="middle">0.4487 mean</text>' +
           '<text class="rs-fadein" style="--d:2.3s" x="' + X(KMEAN) + '" y="199" text-anchor="middle">95% CI [0.4193, 0.4782]</text>';
    return '<svg class="rs-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Five-fold cross-validation mean and interval versus a single run">' + out + '</svg>';
  }

  function seasonScene() {
    var W = 760, H = 270, L = 90, R = 30, out = '';
    function X(v) { return L + v / .55 * (W - L - R); }
    [0, .1, .2, .3, .4, .5].forEach(function (t) { out += '<line class="grid" x1="' + X(t) + '" x2="' + X(t) + '" y1="24" y2="214"/><text x="' + X(t) + '" y="234" text-anchor="middle">' + t.toFixed(1) + '</text>'; });
    out += '<text x="' + ((L + W - R) / 2) + '" y="258" text-anchor="middle">mAP50:95 on the held-out season</text>';
    out += '<circle cx="' + (L + 6) + '" cy="10" r="5" fill="#ea580c"/><text x="' + (L + 16) + '" y="14">season held out of training</text><circle cx="' + (L + 200) + '" cy="10" r="5" fill="#2563eb"/><text x="' + (L + 210) + '" y="14">trained on all seasons</text>';
    LOSO.forEach(function (r, i) {
      var y = 62 + i * 62, d = .3 + i * .5;
      out += '<text x="0" y="' + (y + 4) + '" class="ttl">' + r[0] + '</text>' +
        '<line class="rs-grow" style="--d:' + (d + .7) + 's" x1="' + X(r[1]) + '" x2="' + X(r[2]) + '" y1="' + y + '" y2="' + y + '" stroke="#cbd5e1" stroke-width="8" stroke-linecap="round"/>' +
        '<circle class="rs-pop" style="--d:' + d + 's" cx="' + X(r[2]) + '" cy="' + y + '" r="9" fill="#2563eb"/><text class="rs-fadein rs-callout" style="--d:' + (d + .2) + 's" x="' + X(r[2]) + '" y="' + (y - 16) + '" text-anchor="middle">' + r[2].toFixed(2) + '</text>' +
        '<circle class="rs-pop" style="--d:' + (d + 1.4) + 's" cx="' + X(r[1]) + '" cy="' + y + '" r="9" fill="#ea580c"/><text class="rs-fadein rs-callout" style="--d:' + (d + 1.6) + 's" x="' + X(r[1]) + '" y="' + (y - 16) + '" text-anchor="middle">' + r[1].toFixed(2) + '</text>' +
        '<text class="rs-fadein" style="--d:' + (d + 1.9) + 's;fill:#b91c1c;font-weight:700" x="' + (X(r[2]) + 18) + '" y="' + (y + 4) + '">&minus;' + (r[2] - r[1]).toFixed(2) + '</text>';
    });
    return '<svg class="rs-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Accuracy when each season is held out of training versus trained on all seasons">' + out + '</svg>';
  }

  function benchScene() {
    var W = 760, H = 330, L = 46, R = 10, T = 28, B = 48, out = '', n = BENCH.length, gw = (W - L - R) / n, bw = gw / 4.2;
    var lmax = Math.log10(150);
    function Y(v) { return T + (1 - Math.log10(Math.max(v, 1)) / lmax) * (H - T - B); }
    [1, 3, 10, 30, 100].forEach(function (t) { out += '<line class="grid" x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(t) + '" y2="' + Y(t) + '"/><text x="' + (L - 8) + '" y="' + (Y(t) + 4) + '" text-anchor="end">' + t + '</text>'; });
    out += '<text transform="translate(12 ' + ((T + H - B) / 2) + ') rotate(-90)" text-anchor="middle">frames per second (log)</text>';
    BENCH.forEach(function (f, i) {
      var gx = L + i * gw + gw / 2;
      f[1].forEach(function (v, j) {
        if (v == null) return;
        var x = gx + (j - 1) * (bw + 3) - bw / 2, y = Y(v), d = .2 + i * .15 + j * .05;
        out += '<rect class="rs-growy" style="--d:' + d + 's" x="' + x + '" y="' + y + '" width="' + bw + '" height="' + (H - B - y) + '" rx="3" fill="' + BOARDS[j][1] + '"><title>' + BOARDS[j][0] + ', ' + f[0] + ': ' + v + ' FPS</title></rect>' +
               '<text class="rs-fadein" style="--d:' + (d + .8) + 's;font-weight:700;font-size:11px;fill:#1e293b" x="' + (x + bw / 2) + '" y="' + (y - 4) + '" text-anchor="middle">' + Math.round(v) + '</text>';
      });
      out += '<text x="' + gx + '" y="' + (H - B + 18) + '" text-anchor="middle" class="ttl" style="font-size:12px">' + f[0] + '</text>';
    });
    out += '<line class="rs-dash" style="--d:1.4s" x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(30) + '" y2="' + Y(30) + '" stroke="#475569" stroke-width="1.5" stroke-dasharray="5 4"/>' +
           '<text class="rs-fadein rs-callout" style="--d:2s" x="' + (W - R) + '" y="' + (Y(30) - 6) + '" text-anchor="end">30 FPS real-time</text>';
    var lx = L + 6;
    BOARDS.forEach(function (b) { out += '<rect x="' + lx + '" y="6" width="12" height="12" rx="2" fill="' + b[1] + '"/><text x="' + (lx + 18) + '" y="16">' + b[0] + '</text>'; lx += 100; });
    out += '<text x="' + (W - R) + '" y="' + (H - 6) + '" text-anchor="end">Pi 5 has no TensorRT (no NVIDIA GPU)</text>';
    return '<svg class="rs-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Frames per second per deployment runtime on three boards">' + out + '</svg>';
  }

  /* ------------------------------------------------------------ chrome */
  var rail = root.querySelector('.rs-rail-list'), stage = root.querySelector('.rs-stage-body');
  var btnPlay = root.querySelector('[data-act=play]'), btnPrev = root.querySelector('[data-act=prev]'), btnNext = root.querySelector('[data-act=next]');
  var reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  var cur = -1, playing = !reduce, timer = null, visible = false, hovering = false;

  /* Horizontal timeline: one group per phase, a node per step, and a connector
     from each node to the next that fills while the step plays. */
  var html = '';
  [1, 2].forEach(function (g) {
    var n = STEPS.filter(function (s) { return s.g === g; }).length;
    html += '<div class="rs-group g' + g + '" style="--n:' + n + '"><div class="rs-group-lab">' + (g === 1 ? 'Dataset construction' : 'Model evaluation') + '</div><div class="rs-group-steps">';
    STEPS.forEach(function (s, i) {
      if (s.g !== g) return;
      html += '<button class="rs-step g' + s.g + (i === STEPS.length - 1 ? ' last' : '') + '" type="button" data-i="' + i + '" aria-label="Step ' + (i + 1) + ': ' + s.t + '"><span class="bar"></span><span class="n">' + (i + 1) + '</span><span class="t">' + s.t + '</span></button>';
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

  function show(i) {
    cur = (i + STEPS.length) % STEPS.length;
    var s = STEPS[cur];
    stage.innerHTML = '<div class="rs-head"><h3>' + s.h + '</h3><span class="tag g' + s.g + '">Step ' + (cur + 1) + ' of ' + STEPS.length + '</span></div>' +
      '<p class="rs-sub">' + s.sub + '</p><div class="rs-scene">' + s.scene() + '</div>' +
      (s.foot.length ? '<div class="rs-foot">' + s.foot.join('') + '</div>' : '');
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
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (en) { visible = en[0].isIntersecting; schedule(); }, { threshold: .35 }).observe(root);
  } else { visible = true; schedule(); }
})();
