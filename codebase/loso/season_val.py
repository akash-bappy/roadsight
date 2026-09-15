"""RoadSight cross-season evaluation. Config lives in season.yaml.

RECOVERED 2026-09-13. Commit d8e2329 renamed codebase/season/ to codebase/loso/ and moved
loso.yaml, loso_split.py and loso_train.py across, but deleted this file rather than
moving it -- which left loso_train.py importing a module that did not exist, so the whole
LOSO stage has been unrunnable since. Restored from d8e2329^ with only the _HEADLINE
import repointed.

loso_train.py imports `score` and the figure helpers from here, so this module must import
cleanly even when season.yaml is absent; nothing at module scope reads the config.

    python season_val.py                          # every model x split x season
    python season_val.py --splits test            # test only
    python season_val.py --seasons winter         # one season
    python season_val.py --weights path/to/best.pt --name my-run

WHAT THIS ANSWERS
-----------------
tune.py reported the tuned yolo26n at test mAP50 0.8133 / mAP50-95 0.4686. That is an
average over 63 summer, 63 winter and 103 autumn images, and an average is exactly the
wrong summary for a deployment question: a drone flying in February does not get the
average. This scores the SAME checkpoint on each season separately and reports the spread.

NOTHING IS TRAINED HERE. Every number comes from one model that saw all three seasons in
training, so these rows say how well it does on each season -- not how it would do on a
season it had never seen. The slices are slices: season_split.py verified that the three
val cells partition data/valid exactly and the three test cells partition data/test
exactly, so a per-season row and the pooled row describe the same images and are directly
comparable.

THE POOLED ROW IS MEASURED, NOT QUOTED
--------------------------------------
`common.pooled_data` is scored under identical settings alongside the cells, and the
result is checked against tune.py's verify.json. If the pooled test number does not
reproduce, the val settings in season.yaml have drifted from the ones that produced the
published figure and every per-season row is on a different scale than the number it is
being compared to -- so it is checked rather than assumed.

WHAT TO BE CAREFUL WITH
-----------------------
Cells are 57-103 images. The per-season mean is on reasonable ground; per-class per-season
AP is not, and test/autumn holds 7 roundabout instances. Every printed number carries its
instance count, and cells under the threshold season_split.py recorded are marked `thin`.
The val split is also a selection statistic -- best.pt was chosen on it -- and is labelled
as such wherever it appears.
"""

import os

# Must precede the torch import, and therefore the train.py import: read once when the
# CUDA allocator initialises.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import argparse
import csv
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent      # codebase/season -- this self-contained folder
CODEBASE = HERE.parent                      # codebase -- where the shared modules live

# This script lives one level down from the modules it reuses (train.py, kfold_train.py,
# kfold_split.py, dataset_analysis.py). Prepending rather than appending so a stray
# same-named module elsewhere on the path cannot shadow the project's own.
# kfold_train/kfold_split sit in their own folder alongside this one, so that goes on
# the path too.
for _p in (CODEBASE, CODEBASE / 'kfold', CODEBASE / 'train'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import wandb
from ultralytics import YOLO
from ultralytics.utils import LOGGER

import kfold_analysis as ka
import kfold_train as kf
from train import _metrics, _release

# Moved out of kfold_train when the k-fold statistics were consolidated into
# kfold_analysis. One definition, so a season row and a k-fold row keep describing the
# same four quantities.
_HEADLINE = ka.HEADLINE

CONFIG_PATH = HERE / 'season.yaml'
POOLED = 'all'


def load_config(path=None):
    """season.yaml, via kfold_train's loader so `inherit_from` and the path rules match.

    Two anchors, deliberately. `season_dir` and `pooled_data` name DATASET paths and
    resolve against codebase/, because that is where data/ lives and the slices are shared
    with everything else. `project`, `paper_dir`, `tune_verify` and the model weights name
    paths inside THIS folder and resolve against it, so codebase/season/ stays
    self-contained and can be copied or archived whole.
    """
    cfg = kf.load_config(path or CONFIG_PATH, path_keys=('season_dir', 'pooled_data'))
    common = cfg.setdefault('common', {})
    for key in ('project', 'paper_dir', 'tune_verify'):
        if common.get(key) and not os.path.isabs(common[key]):
            common[key] = str((HERE / common[key]).resolve())
    for model in cfg.get('models') or []:
        if model.get('weights') and not os.path.isabs(model['weights']):
            model['weights'] = str((HERE / model['weights']).resolve())
    return cfg


def resolve_models(cfg, weights=None, name=None):
    """[{name, weights, note}] -- the config's list, or a single --weights override."""
    models = ([{'name': name or Path(weights).stem, 'weights':
                weights if os.path.isabs(weights) else str(Path(weights).resolve()),
                'note': 'from --weights'}]
              if weights else list(cfg.get('models') or []))
    if not models:
        raise SystemExit('no models: add one under `models:` in season.yaml or pass --weights')
    missing = [m['name'] for m in models if not Path(m['weights']).exists()]
    if missing:
        raise SystemExit(f'checkpoint not found for {missing}; '
                         f'{[m["weights"] for m in models if m["name"] in missing]}')
    return models


def discover_cells(cfg, splits, seasons):
    """[(split, season, data.yaml, ultralytics_split)] for every cell to score.

    The cell yamls each declare `val:`, so they are always scored with split='val' -- the
    directory path is what carries which split the images came from. The pooled row is the
    exception: it points at data/data.yaml, where `val` and `test` are separate keys, so it
    passes the real split name.
    """
    season_dir = Path(cfg['common']['season_dir'])
    cells, missing = [], []
    for split in splits:
        for season in seasons:
            yml = season_dir / split / season / 'data.yaml'
            (cells.append((split, season, yml, 'val')) if yml.exists()
             else missing.append(f'{split}/{season}'))
        if cfg['common'].get('include_pooled', True):
            cells.append((split, POOLED, Path(cfg['common']['pooled_data']), split))
    if missing:
        raise SystemExit(f'no slice for {missing} under {season_dir} -- run '
                         f'`python season_split.py` first')
    return cells


def cell_facts(cfg):
    """{(split, season): {images, instances, thin_classes, ...}} from season_report.json.

    Read rather than recounted: season_split.py already verified and wrote the composition,
    and a second count here could disagree with the report without anything noticing.
    """
    path = Path(cfg['common']['season_dir']) / 'season_report.json'
    if not path.exists():
        return {}, {}
    data = json.loads(path.read_text(encoding='utf-8'))
    cells = {(c['split'], c['season']): c for c in data.get('cells', [])}
    pooled = {(p['split'], POOLED): p for p in data.get('pooled', [])}
    return {**cells, **pooled}, data


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------

def score(weights, data, split, device, out_dir, tag, val_args):
    """One checkpoint on one cell, through every head the architecture exposes.

    Each pass reloads the weights into a FRESH model: toggling end2end on an in-memory
    model that has already validated raises KeyError('feats'). Same reason train.py does it.
    """
    probe = YOLO(str(weights))
    end2end = bool(getattr(probe.model.model[-1], 'end2end', False))
    del probe
    heads = (('one2one', True), ('one2many', False)) if end2end else (('default', None),)

    scored = {}
    for head, flag in heads:
        m = YOLO(str(weights))
        if flag is not None:
            m.model.model[-1].end2end = flag
        r = m.val(data=str(data), split=split, device=device,
                  project=str(out_dir), name=f'{tag}-{head}', exist_ok=True, **val_args)
        scored[head] = _metrics(r)
        del m
        _release()
    return scored, end2end


def evaluate(cfg, models, cells, facts):
    """[{model, split, season, head, metrics}] over every model x cell x head."""
    common = cfg['common']
    val_args = dict(cfg.get('val') or {})
    out_root = Path(common['project'])
    rows = []
    for model in models:
        out_dir = out_root / model['name']
        for split, season, yml, ul_split in cells:
            fact = facts.get((split, season), {})
            scored, end2end = score(model['weights'], yml, ul_split, common['device'],
                                    out_dir, f'{split}-{season}', val_args)
            for head, metrics in scored.items():
                rows.append({'model': model['name'], 'split': split, 'season': season,
                             'head': head, 'end2end': end2end, 'data': str(yml),
                             'images': fact.get('images'),
                             'instances': fact.get('instances'),
                             'thin_classes': fact.get('thin_classes', []),
                             'selection_statistic': split == 'val',
                             'metrics': metrics})
            primary = common.get('primary_head')
            p = scored.get(primary) or next(iter(scored.values()))
            flag = ' (selection statistic)' if split == 'val' else ''
            LOGGER.info(f"[season] {model['name']} {split}/{season} "
                        f"[{primary if primary in scored else 'default'}]: "
                        f"mAP50 {p['mAP50']:.4f} mAP50-95 {p['mAP50-95']:.4f} "
                        f"P {p['precision']:.3f} R {p['recall']:.3f} "
                        f"(n={fact.get('images', '?')} img / "
                        f"{fact.get('instances', '?')} inst){flag}")
        (out_dir / 'eval.json').parent.mkdir(parents=True, exist_ok=True)
        (out_dir / 'eval.json').write_text(json.dumps(
            [r for r in rows if r['model'] == model['name']], indent=2), encoding='utf-8')
    return rows


def _pooled_check(cfg, rows):
    """Confirm the measured pooled test row reproduces tune.py's published figure.

    A tripwire, not a target. If these disagree, the `val:` block in season.yaml no longer
    matches the settings that produced the number the paper quotes, and every per-season
    row is being compared against a figure computed on a different scale.
    """
    path = Path(cfg['common'].get('tune_verify') or '')
    if not path.exists():
        return None
    published = json.loads(path.read_text(encoding='utf-8'))
    head = cfg['common'].get('primary_head', 'one2many')
    ref = published.get(f'test/{head}')
    got = next((r for r in rows if r['split'] == 'test' and r['season'] == POOLED
                and r['head'] == head and r['model'] == (cfg.get('models') or [{}])[0]
                .get('name')), None)
    if not ref or not got:
        return None
    out = {'source': str(path), 'head': head,
           **{k: {'published': ref[k], 'measured': got['metrics'][k],
                  'delta': got['metrics'][k] - ref[k]}
              for k in ('mAP50', 'mAP50-95') if k in ref}}
    out['reproduces'] = all(abs(v['delta']) < 1e-3 for v in out.values()
                            if isinstance(v, dict) and 'delta' in v)
    return out


# --------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------

def aggregate(cfg, models, rows, facts, report):
    """Per-season tables, the season spread, and the gap between best and worst season."""
    common = cfg['common']
    head = common.get('primary_head')
    if not any(r['head'] == head for r in rows):
        head = 'default'
    splits = list(dict.fromkeys(r['split'] for r in rows))
    seasons = [s for s in (common.get('seasons') or []) if any(r['season'] == s for r in rows)]

    def pick(model, split, season):
        return next((r for r in rows if r['model'] == model and r['split'] == split
                     and r['season'] == season and r['head'] == head), None)

    by_model = {}
    for model in models:
        blocks = {}
        for split in splits:
            cells = {season: pick(model['name'], split, season) for season in seasons}
            cells = {s: c for s, c in cells.items() if c}
            pooled = pick(model['name'], split, POOLED)
            block = {
                'pooled': ({**pooled['metrics'], 'images': pooled['images'],
                            'instances': pooled['instances']} if pooled else None),
                'seasons': {s: {**c['metrics'], 'images': c['images'],
                                'instances': c['instances'],
                                'thin_classes': c['thin_classes']}
                            for s, c in cells.items()},
                'selection_statistic': split == 'val',
            }
            # The number a deployment cares about: not the average, the worst case.
            for metric in _HEADLINE:
                values = {s: c['metrics'][metric] for s, c in cells.items()}
                if not values:
                    continue
                worst = min(values, key=values.get)
                best = max(values, key=values.get)
                block.setdefault('spread', {})[metric] = {
                    'best_season': best, 'best': values[best],
                    'worst_season': worst, 'worst': values[worst],
                    'range': values[best] - values[worst],
                    'macro_mean': statistics.mean(values.values()),
                    'std': statistics.stdev(values.values()) if len(values) > 1 else 0.0,
                    'pooled': (block['pooled'] or {}).get(metric),
                    # Pooled is instance-weighted, macro is season-weighted. They differ
                    # because the cells are unequal (autumn is 103 of 229 test images), and
                    # the difference is worth seeing rather than averaging away.
                    'pooled_minus_macro': ((block['pooled'] or {}).get(metric, 0)
                                           - statistics.mean(values.values()))
                    if block['pooled'] else None,
                }
            blocks[split] = block
        by_model[model['name']] = {'weights': model['weights'],
                                   'note': model.get('note'), 'splits': blocks}

    # Per-class per-season, kept separate and carrying its own thin-cell marks.
    per_class = {}
    for model in models:
        for split in splits:
            for season in seasons:
                r = pick(model['name'], split, season)
                if not r:
                    continue
                fact = facts.get((split, season), {})
                per_class[f"{model['name']}/{split}/{season}"] = {
                    cls: {**pc, 'instances': (fact.get('classes') or {}).get(cls),
                          'thin': cls in (fact.get('thin_classes') or [])}
                    for cls, pc in r['metrics']['per_class'].items()}

    summary = {
        'generated': datetime.now().isoformat(timespec='seconds'),
        'evaluation_only': True,
        'primary_head': head,
        'splits': splits,
        'seasons': seasons,
        'models': [m['name'] for m in models],
        'by_model': by_model,
        'per_class': per_class,
        'cell_facts': {f'{k[0]}/{k[1]}': v for k, v in facts.items()},
        'thin_instance_threshold': (report or {}).get('thin_instance_threshold'),
        'provenance': cfg.get('provenance', {}),
    }
    check = _pooled_check(cfg, rows)
    if check:
        summary['pooled_reproduces_tune_verify'] = check
    if len(models) > 1:
        # Per-season model comparison: the pooled k-fold contrast came back a tie, so a
        # gain concentrated in one season would have been invisible there.
        base = models[0]['name']
        summary['model_deltas'] = {
            other['name']: {
                f'{split}/{season}': {
                    metric: (pick(other['name'], split, season)['metrics'][metric]
                             - pick(base, split, season)['metrics'][metric])
                    for metric in _HEADLINE}
                for split in splits for season in seasons + [POOLED]
                if pick(other['name'], split, season) and pick(base, split, season)}
            for other in models[1:]}
        summary['model_delta_baseline'] = base
    return summary


def write_outputs(cfg, summary, rows):
    """Per-cell CSV, the aggregate JSON, and a Markdown table beside it."""
    out_root = Path(cfg['common']['project'])
    out_root.mkdir(parents=True, exist_ok=True)
    head = summary['primary_head']

    csv_rows = []
    for r in rows:
        m = r['metrics']
        row = {'model': r['model'], 'split': r['split'], 'season': r['season'],
               'head': r['head'], 'selection_statistic': r['selection_statistic'],
               'images': r['images'], 'instances': r['instances'],
               'thin_classes': ';'.join(r['thin_classes'] or []),
               **{k: m[k] for k in _HEADLINE},
               'inference_ms': m['speed_ms'].get('inference')}
        for cls, pc in m['per_class'].items():
            row[f'{cls}_mAP50'] = pc['mAP50']
            row[f'{cls}_mAP50-95'] = pc['mAP50-95']
        csv_rows.append(row)
    csv_path = out_root / 'season_table.csv'
    fields = list(dict.fromkeys(k for r in csv_rows for k in r))
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(csv_rows)

    json_path = out_root / 'season_summary.json'
    json_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')

    seasons = summary['seasons']
    md = ['<!-- table_season_results -- generated by season_val.py; '
          'do not edit by hand. -->',
          f'<!-- Source of record: {json_path} -->',
          '',
          f'One trained checkpoint scored per season. {head} head. Evaluation only.',
          '',
          '| Model | Season | Images | Inst. | mAP50 | mAP50-95 |',
          '|---|---|---|---|---|---|']
    for name, block in summary['by_model'].items():
        split_block = block['splits'].get('test') or next(iter(block['splits'].values()))
        first = True
        for season in seasons:
            c = split_block['seasons'].get(season)
            if not c:
                continue
            label = f'`{name}`' if first else ''
            first = False
            md.append(f'| {label} | {season} | {c["images"]} | {c["instances"]} | '
                      f'{c["mAP50"]:.4f} | {c["mAP50-95"]:.4f} |')
        p_row = split_block.get('pooled')
        if p_row:
            md.append(f'| | _all_ | {p_row["images"]} | {p_row["instances"]} | '
                      f'{p_row["mAP50"]:.4f} | {p_row["mAP50-95"]:.4f} |')
        sp = (split_block.get('spread') or {}).get('mAP50-95')
        if sp:
            md.append(f'| | _range (best-worst)_ | | | | {sp["range"]:.4f} |')
    md_path = out_root / 'table_season_results.md'
    md_path.write_text('\n'.join(md) + '\n', encoding='utf-8')

    # result/ is the source of record. The paper tree gets a copy because that is where
    # the manuscript's numbers come from, and a table that has to be copied across by
    # hand is a table that goes stale. Set `paper_dir:` to null in season.yaml to skip it.
    paper_dir = cfg['common'].get('paper_dir')
    if paper_dir:
        paper_dir = Path(paper_dir)
        paper_dir.mkdir(parents=True, exist_ok=True)
        (paper_dir / 'table_season_results.md').write_text(
            '\n'.join(md) + '\n', encoding='utf-8')
        (paper_dir / 'table_season_results.json').write_text(
            json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    LOGGER.info(f'[season] wrote {csv_path}, {json_path}, {md_path}')
    return csv_path, json_path, md_path


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
# The look is dataset_analysis's, imported rather than restated: the paper already has a
# figure contract (background #fcfcfb, DejaVu Sans, no top/right spine, 300 DPI, Type 42
# fonts) and a second private copy of it would drift from the rest of the manuscript the
# first time either side is touched.

# Seasonal, not arbitrary: gold for summer, blue for winter, rust for autumn. The first two
# are dataset_analysis.CLASS_PALETTE entries; rust is added here because the shared palette
# has no warm brown, and grey marks the pooled row so it never reads as a fourth season.
SEASON_COLORS = {'summer': '#eda100', 'winter': '#2a78d6', 'autumn': '#c0561f',
                 POOLED: '#898781'}


def _figure_setup():
    """matplotlib + the project's shared style, or None if matplotlib is unavailable.

    Imported lazily and tolerated as missing: the tables are the deliverable, and a
    headless box without matplotlib should still produce them rather than crash after
    having already done all the GPU work.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from dataset_analysis import FIGURE_DPI, _apply_style
    except Exception as exc:
        LOGGER.warning(f'[season] figures skipped: {exc}')
        return None
    _apply_style()
    return plt, FIGURE_DPI


def _save_fig(fig, name, data, out_dir, dpi):
    """PNG + PDF + a companion JSON of the plotted numbers.

    The JSON is the point of the trio: a figure in a paper is unfalsifiable unless the
    numbers behind it are readable without re-running anything. Same convention as
    dataset_analysis._save, and PDF is always written here -- these are manuscript figures.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f'{name}.png', dpi=dpi, bbox_inches='tight')
    fig.savefig(out_dir / f'{name}.pdf', bbox_inches='tight')
    (out_dir / f'{name}.json').write_text(json.dumps(data, indent=2) + '\n',
                                          encoding='utf-8')
    return out_dir / f'{name}.png'


def _bar_labels(ax, bars, values, fmt='{:.3f}', size=7.5):
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                fmt.format(value), ha='center', va='bottom', fontsize=size,
                color='#52514e')


def figure_by_season(summary, out_dir, split, plt, dpi):
    """Per-season mAP50 and mAP50-95, with the pooled average drawn across them.

    The pooled line is the whole argument of the figure: it is the number the paper would
    otherwise report alone, and drawing it through the bars shows which seasons it is
    standing in for and by how far it misses each.
    """
    model = next(iter(summary['by_model']))
    block = summary['by_model'][model]['splits'].get(split)
    if not block or not block['seasons']:
        return None
    seasons = [s for s in summary['seasons'] if s in block['seasons']]
    pooled = block.get('pooled') or {}

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    payload = {'model': model, 'split': split, 'seasons': {}, 'pooled': {}}
    for ax, metric, title in zip(axes, ('mAP50', 'mAP50-95'),
                                 ('mAP$_{50}$', 'mAP$_{50-95}$')):
        values = [block['seasons'][s][metric] for s in seasons]
        bars = ax.bar(range(len(seasons)), values, width=0.62,
                      color=[SEASON_COLORS.get(s, '#898781') for s in seasons],
                      zorder=3)
        _bar_labels(ax, bars, values)
        if pooled.get(metric) is not None:
            ax.axhline(pooled[metric], color='#0b0b0b', linestyle='--', linewidth=1.1,
                       zorder=4)
            # In the margin, not over the bars: the pooled line sits within a few points
            # of the tallest bar by construction, so any label placed above the plot area
            # lands on that bar's own value label.
            ax.text(len(seasons) - 0.35, pooled[metric], f'pooled\n{pooled[metric]:.3f}',
                    va='center', ha='left', fontsize=7.5, color='#0b0b0b',
                    linespacing=1.3)
        ax.set_xlim(-0.6, len(seasons) - 0.2)
        ax.set_xticks(range(len(seasons)))
        ax.set_xticklabels([f"{s}\n$n$={block['seasons'][s]['images']}" for s in seasons],
                           fontsize=8.5)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, max(values + [pooled.get(metric, 0)]) * 1.22)
        ax.tick_params(labelsize=8.5, length=0)
        ax.set_axisbelow(True)
        payload['seasons'][metric] = dict(zip(seasons, values))
        payload['pooled'][metric] = pooled.get(metric)
    axes[0].set_ylabel('AP', fontsize=9.5)
    fig.suptitle(f'{model} on the {split} split, by season', fontsize=11.5,
                 fontweight='bold', y=1.02)
    path = _save_fig(fig, f'fig_season_{split}', payload, out_dir, dpi)
    plt.close(fig)
    return path


def figure_per_class(summary, out_dir, split, plt, dpi):
    """Per-class mAP50-95 grouped by season, with thin cells hatched.

    Hatching rather than omission: a class with 7 instances still has a measured AP, and
    hiding it would be its own kind of dishonesty. Marking it says "this bar is noise"
    without pretending the cell does not exist.
    """
    model = next(iter(summary['by_model']))
    seasons = [s for s in summary['seasons']
               if f'{model}/{split}/{s}' in summary['per_class']]
    if not seasons:
        return None
    classes = list(summary['per_class'][f'{model}/{split}/{seasons[0]}'])
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    width = 0.8 / len(seasons)
    payload = {'model': model, 'split': split, 'metric': 'mAP50-95', 'values': {}}
    thin_seen = False
    for i, season in enumerate(seasons):
        cells = summary['per_class'][f'{model}/{split}/{season}']
        values = [cells[c]['mAP50-95'] for c in classes]
        thin = [cells[c]['thin'] for c in classes]
        thin_seen |= any(thin)
        offset = (i - (len(seasons) - 1) / 2) * width
        bars = ax.bar([x + offset for x in range(len(classes))], values,
                      width=width * 0.92,
                      color=SEASON_COLORS.get(season, '#898781'), label=season, zorder=3)
        for bar, is_thin, cls in zip(bars, thin, classes):
            if is_thin:
                bar.set_hatch('///')
                bar.set_edgecolor('#fcfcfb')
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"n={cells[cls]['instances']}", ha='center', va='bottom',
                        fontsize=6.5, color='#52514e')
        payload['values'][season] = {c: {'mAP50-95': cells[c]['mAP50-95'],
                                         'instances': cells[c]['instances'],
                                         'thin': cells[c]['thin']} for c in classes}
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([c.replace('_', ' ') for c in classes], fontsize=9)
    ax.set_ylabel('mAP$_{50-95}$', fontsize=9.5)
    ax.tick_params(labelsize=8.5, length=0)
    ax.set_axisbelow(True)
    # Explicit handles. Letting matplotlib build them from the BarContainer picks
    # patches[0], and when that bar happens to be a hatched thin cell the legend claims
    # the whole SEASON is hatched -- which is the opposite of what the hatch means.
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=SEASON_COLORS.get(s, '#898781'), label=s) for s in seasons]
    if thin_seen:
        handles.append(Patch(facecolor='#898781', hatch='///', edgecolor='#fcfcfb',
                             label='too few instances'))
    ax.set_ylim(0, max(v for season in seasons
                       for v in [summary['per_class'][f'{model}/{split}/{season}'][c]
                                 ['mAP50-95'] for c in classes]) * 1.30)
    ax.legend(handles=handles, fontsize=8, frameon=False, ncol=len(handles),
              loc='upper center', bbox_to_anchor=(0.5, 1.0))
    ax.set_title(f'{model}: per-class accuracy by season ({split} split)', fontsize=11)
    path = _save_fig(fig, f'fig_season_per_class_{split}', payload, out_dir, dpi)
    plt.close(fig)
    return path


def figure_val_vs_test(summary, out_dir, plt, dpi):
    """The same season on both splits, side by side.

    This is the figure that decides whether a weak season is a finding or a small sample.
    A season low on test alone is 63 images being unlucky; a season low on val AND test is
    the model. Val is labelled as the selection statistic it is.
    """
    model = next(iter(summary['by_model']))
    blocks = summary['by_model'][model]['splits']
    if not {'val', 'test'} <= set(blocks):
        return None
    seasons = [s for s in summary['seasons']
               if s in blocks['val']['seasons'] and s in blocks['test']['seasons']]
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    width = 0.36
    payload = {'model': model, 'metric': 'mAP50-95', 'values': {}}
    for i, split in enumerate(('val', 'test')):
        values = [blocks[split]['seasons'][s]['mAP50-95'] for s in seasons]
        offset = (i - 0.5) * width
        bars = ax.bar([x + offset for x in range(len(seasons))], values,
                      width=width * 0.92,
                      color=[SEASON_COLORS.get(s, '#898781') for s in seasons],
                      alpha=1.0 if split == 'test' else 0.45, zorder=3,
                      label='test' if split == 'test' else 'val (selection statistic)')
        _bar_labels(ax, bars, values, size=7)
        payload['values'][split] = dict(zip(seasons, values))
    ax.set_xticks(range(len(seasons)))
    ax.set_xticklabels(seasons, fontsize=9)
    ax.set_ylabel('mAP$_{50-95}$', fontsize=9.5)
    ax.tick_params(labelsize=8.5, length=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.5, frameon=False)
    ax.set_title(f'{model}: val vs test, by season', fontsize=11)
    path = _save_fig(fig, 'fig_season_val_vs_test', payload, out_dir, dpi)
    plt.close(fig)
    return path


def write_figures(cfg, summary):
    """Every figure into result/, alongside the tables."""
    setup = _figure_setup()
    if not setup:
        return []
    plt, dpi = setup
    out_dir = Path(cfg['common']['project'])
    made = []
    for split in summary['splits']:
        made += [p for p in (figure_by_season(summary, out_dir, split, plt, dpi),
                             figure_per_class(summary, out_dir, split, plt, dpi)) if p]
    path = figure_val_vs_test(summary, out_dir, plt, dpi)
    if path:
        made.append(path)
    LOGGER.info(f'[season] wrote {len(made)} figure(s) to {out_dir}')
    return made


def print_summary(summary):
    head = summary['primary_head']
    for name, block in summary['by_model'].items():
        for split, sb in block['splits'].items():
            note = '  [SELECTION STATISTIC -- best.pt was chosen on this split]' \
                if sb['selection_statistic'] else ''
            print(f'\n=== {name} | {split} [{head}] ==={note}')
            print(f"{'season':<10}{'img':>5}{'inst':>6}{'mAP50':>9}{'mAP50-95':>10}"
                  f"{'P':>8}{'R':>8}  thin classes")
            for season, c in sb['seasons'].items():
                thin = ', '.join(c['thin_classes'] or []) or '-'
                print(f"{season:<10}{c['images']:>5}{c['instances']:>6}"
                      + ''.join(f'{c[k]:>{w}.4f}' for k, w in zip(_HEADLINE, (9, 10, 8, 8)))
                      + f'  {thin}')
            p = sb.get('pooled')
            if p:
                print(f"{'all':<10}{p['images']:>5}{p['instances']:>6}"
                      + ''.join(f'{p[k]:>{w}.4f}'
                                for k, w in zip(_HEADLINE, (9, 10, 8, 8))))
            for metric in ('mAP50', 'mAP50-95'):
                sp = (sb.get('spread') or {}).get(metric)
                if not sp:
                    continue
                print(f"  {metric}: best {sp['best_season']} {sp['best']:.4f} | "
                      f"worst {sp['worst_season']} {sp['worst']:.4f} | "
                      f"range {sp['range']:.4f} | macro {sp['macro_mean']:.4f} "
                      f"vs pooled {sp['pooled']:.4f}")

    check = summary.get('pooled_reproduces_tune_verify')
    if check:
        state = 'reproduces' if check['reproduces'] else 'DOES NOT REPRODUCE'
        print(f'\npooled test vs tune.py verify.json: {state}')
        for metric in ('mAP50', 'mAP50-95'):
            if metric in check:
                d = check[metric]
                print(f"  {metric:<9} published {d['published']:.4f} -> measured "
                      f"{d['measured']:.4f} ({d['delta']:+.5f})")
        if not check['reproduces']:
            print('  The `val:` block in season.yaml no longer matches the settings that '
                  'produced the published figure -- the per-season rows are on a '
                  'different scale than the number they are compared to.')

    deltas = summary.get('model_deltas')
    if deltas:
        print(f"\n--- per-season delta vs {summary['model_delta_baseline']} ---")
        for other, cells in deltas.items():
            for cell, d in cells.items():
                print(f"  {other:<20}{cell:<16}mAP50 {d['mAP50']:+.4f}  "
                      f"mAP50-95 {d['mAP50-95']:+.4f}")

    thr = summary.get('thin_instance_threshold')
    if thr:
        print(f'\nthin classes are those with fewer than {thr} instances in the cell; '
              f'their per-class AP is noise. Per-class numbers are in season_summary.json.')


def log_to_wandb(cfg, summary):
    wb = cfg.get('wandb', {})
    if not wb.get('summary_run', True):
        return
    with wandb.init(project=wb.get('project', 'RoadSight-season'),
                    name='season-eval', job_type=wb.get('job_type', 'cross-season-eval'),
                    tags=['cross-season', 'eval'],
                    config={'models': summary['models'], 'seasons': summary['seasons'],
                            'splits': summary['splits'],
                            'head': summary['primary_head']}) as run:
        run.summary.update({
            f'{name}/{split}/{season}/{metric}': cell[metric]
            for name, block in summary['by_model'].items()
            for split, sb in block['splits'].items()
            for season, cell in sb['seasons'].items()
            for metric in _HEADLINE})
        run.summary.update({
            f'{name}/{split}/all/{metric}': (sb['pooled'] or {}).get(metric)
            for name, block in summary['by_model'].items()
            for split, sb in block['splits'].items() if sb.get('pooled')
            for metric in _HEADLINE})
        run.summary.update({
            f'{name}/{split}/spread/{metric}': sp['range']
            for name, block in summary['by_model'].items()
            for split, sb in block['splits'].items()
            for metric, sp in (sb.get('spread') or {}).items()})
        art = wandb.Artifact('season_eval', type='dataset')
        for fname in ('season_summary.json', 'season_table.csv'):
            path = Path(cfg['common']['project']) / fname
            if path.exists():
                art.add_file(str(path))
        run.log_artifact(art)


# --------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', default=None, help='path to season.yaml')
    ap.add_argument('--weights', default=None,
                    help='score this checkpoint instead of the models in season.yaml')
    ap.add_argument('--name', default=None, help='label for --weights')
    ap.add_argument('--splits', default=None, help='comma-separated: val,test')
    ap.add_argument('--seasons', default=None, help='comma-separated seasons')
    args = ap.parse_args()

    cfg = load_config(args.config)
    common = cfg['common']
    models = resolve_models(cfg, args.weights, args.name)
    splits = [s.strip() for s in (args.splits or ','.join(
        common.get('splits') or ('test',))).split(',') if s.strip()]
    seasons = [s.strip() for s in (args.seasons or ','.join(
        common.get('seasons') or ())).split(',') if s.strip()]
    cells = discover_cells(cfg, splits, seasons)
    facts, report = cell_facts(cfg)

    LOGGER.info(f'=== {len(models)} model(s) x {len(cells)} cell(s) '
                f'| evaluation only, nothing is trained '
                f'| project={common["project"]} ===')
    for model in models:
        LOGGER.info(f'    {model["name"]}: {model["weights"]}')

    rows = evaluate(cfg, models, cells, facts)
    summary = aggregate(cfg, models, rows, facts, report)
    write_outputs(cfg, summary, rows)
    write_figures(cfg, summary)
    print_summary(summary)
    log_to_wandb(cfg, summary)


if __name__ == '__main__':
    main()
