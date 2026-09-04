"""Half-normal effects plot for a Plackett-Burman screen.

Standalone and side-effect-free at import time (no torch/ultralytics/optuna) so it
can be run directly against a result dir's effects.json without pulling in the
training stack, and imported by tune_optuna.py's --pb-analyse the same way.

    python tune/plot_pb_effects.py result/pb-screening-v2/effects.json

writes effects_halfnormal.png next to the input file (or pass a second argument
for the output path). Add --compact for a single-column print figure (small,
high-dpi, no title -- the caption belongs to the paper, not the image).
"""
import json
import statistics
import sys
from pathlib import Path

_MUTED = '#898781'
_WARNING = '#fab219'
_CRITICAL = '#d03b3b'
_GRID = '#e1e0d9'
_INK = '#0b0b0b'
_INK_2 = '#52514e'

# Every named factor gets its own identity: fixed hue order from the project's
# categorical palette (references/palette.md), paired with a marker shape as the
# CVD-safe backup -- color is never the only channel. 7 hues x 5 shapes = 35
# combinations, so a factor only repeats a hue once it has also changed shape;
# no two factors in a <=35-factor screen share both.
_FACTOR_COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100',
                  '#e87ba4', '#008300', '#4a3aa7']
_FACTOR_MARKERS = ['o', 's', '^', 'D', 'v']


def _factor_style(i):
    color = _FACTOR_COLORS[i % len(_FACTOR_COLORS)]
    marker = _FACTOR_MARKERS[(i // len(_FACTOR_COLORS)) % len(_FACTOR_MARKERS)]
    return color, marker


def half_normal_plot(rows, stats, path, compact=False):
    """|effect| against its half-normal quantile; inert contrasts fall on a line.

    rows: iterable of {'name', 'factor' (None for a dummy contrast), 'effect'}.
    stats: {'pse', 'df', 'ME', 'SME'} as produced by tune_optuna.lenth().
    compact: single-column print figure -- small, high-dpi, no title (the
        caption belongs to the paper, not the image), legend folded inside
        the empty upper-left corner of the axes instead of above the figure.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except Exception as e:                          # noqa: BLE001
        print(f'[pb] no half-normal plot ({e})', file=sys.stderr)
        return None

    # Everything that scales with the target size lives in one place so
    # compact isn't a second, hand-tuned copy of the figure.
    if compact:
        FIGSIZE, DPI = (3.4, 3.2), 300
        S_DUMMY, S_FACTOR = 9, 20
        LW_DUMMY, LW_THR = 0.8, 0.9
        FS_AXIS, FS_TICK, FS_THR, FS_LEG = 7, 6, 6, 4.3
        LEG_NCOL, LEG_MARKERSIZE = 3, 4.2
    else:
        FIGSIZE, DPI = (7.5, 7.5), 220
        S_DUMMY, S_FACTOR = 24, 50
        LW_DUMMY, LW_THR = 1.2, 1.2
        FS_AXIS, FS_TICK, FS_THR, FS_LEG = 10, 9, 9, 7.5
        LEG_NCOL, LEG_MARKERSIZE = 3, 7

    rows = list(rows)
    m = len(rows)
    ordered = sorted(rows, key=lambda r: abs(r['effect']))
    nd = statistics.NormalDist()
    q = [nd.inv_cdf(0.5 + 0.5 * (i + 0.5) / m) for i in range(m)]
    y = [abs(r['effect']) for r in ordered]
    qy = dict(zip((r['name'] for r in ordered), zip(q, y)))

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    ax.set_facecolor('#fcfcfb')
    fig.patch.set_facecolor('#fcfcfb')

    xmax = max(q) * 1.08
    ymax = max(y) * 1.1
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.grid(True, color=_GRID, lw=0.6 if compact else 0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    for spine in ('left', 'bottom'):
        ax.spines[spine].set_color('#c3c2b7')
        if compact:
            ax.spines[spine].set_linewidth(0.6)

    # --- dummy contrasts: structural noise, no individual identity ---
    dummies = [(xi, yi) for xi, yi, r in zip(q, y, ordered) if r['factor'] is None]
    if dummies:
        xs, ys = zip(*dummies)
        ax.scatter(xs, ys, marker='x', s=S_DUMMY, c=_MUTED, linewidths=LW_DUMMY, zorder=3)

    # --- every named factor gets its own color + shape, most important first ---
    factors = sorted((r for r in ordered if r['factor'] is not None),
                     key=lambda r: -abs(r['effect']))
    if len(factors) > len(_FACTOR_COLORS) * len(_FACTOR_MARKERS):
        print(f'[pb] {len(factors)} factors > {len(_FACTOR_COLORS) * len(_FACTOR_MARKERS)} '
              f'identity slots -- legend will repeat combinations', file=sys.stderr)
    styled = []
    for i, r in enumerate(factors):
        color, marker = _factor_style(i)
        xi, yi = qy[r['name']]
        ax.scatter([xi], [yi], marker=marker, s=S_FACTOR, c=color,
                  edgecolors='white', linewidths=0.5, zorder=5)
        styled.append((r['name'], color, marker))

    ax.axhline(stats['ME'], color=_WARNING, lw=LW_THR, ls='--', zorder=2)
    ax.axhline(stats['SME'], color=_CRITICAL, lw=LW_THR, ls=':', zorder=2)
    if compact:
        # No room for an outboard margin at this width -- tuck the value
        # inside the axes, right-aligned under/over its own line.
        ax.text(xmax, stats['ME'] - ymax * 0.018, f"ME {stats['ME']:.3f}", color=_WARNING,
                fontsize=FS_THR, fontweight='bold', va='top', ha='right')
        ax.text(xmax, stats['SME'] + ymax * 0.018, f"SME {stats['SME']:.3f}", color=_CRITICAL,
                fontsize=FS_THR, fontweight='bold', va='bottom', ha='right')
    else:
        ax.text(xmax, stats['ME'] - ymax * 0.012, f"ME {stats['ME']:.4f}", color=_WARNING,
                fontsize=FS_THR, fontweight='bold', va='top', ha='right')
        ax.text(xmax, stats['SME'] + ymax * 0.012, f"SME {stats['SME']:.4f}", color=_CRITICAL,
                fontsize=FS_THR, fontweight='bold', va='bottom', ha='right')

    ax.set_xlabel('half-normal quantile', color=_INK_2, fontsize=FS_AXIS,
                  labelpad=2 if compact else None)
    ax.set_ylabel('|effect| (mAP50-95)', color=_INK_2, fontsize=FS_AXIS,
                  labelpad=2 if compact else None)
    ax.tick_params(colors=_INK_2, labelsize=FS_TICK, length=2.5 if compact else 3.5,
                   pad=1.5 if compact else 3.5)

    # --- legend, folded inside the axes: half-normal ordering guarantees the
    # upper-left corner (low quantile, high |effect|) is structurally empty,
    # so a dense factor key can live there without ever covering a point. ---
    fact_handles = [
        Line2D([0], [0], marker=mk, color='none', markerfacecolor=c,
               markeredgecolor='white', markeredgewidth=0.4,
               markersize=LEG_MARKERSIZE, label=name)
        for name, c, mk in styled
    ]
    dummy_handle = Line2D([0], [0], marker='x', color=_MUTED, markersize=LEG_MARKERSIZE - 0.4,
                          lw=0, markeredgewidth=1.0, label='dummy contrast')
    leg = ax.legend(handles=fact_handles + [dummy_handle], loc='upper left',
                    ncol=LEG_NCOL, fontsize=FS_LEG, frameon=True,
                    facecolor='#fcfcfb', edgecolor=_GRID, framealpha=0.92,
                    borderpad=0.5, handletextpad=0.35, columnspacing=0.9,
                    labelspacing=0.35, borderaxespad=0.6)
    for text in leg.get_texts():
        text.set_color(_INK_2)
    leg.get_frame().set_linewidth(0.6)

    fig.tight_layout(pad=0.4 if compact else 1.0)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _main():
    argv = [a for a in sys.argv[1:] if a != '--compact']
    compact = len(argv) != len(sys.argv[1:])
    if not argv:
        print(__doc__)
        raise SystemExit(1)
    effects_path = Path(argv[0])
    default_name = 'effects_halfnormal_compact.png' if compact else 'effects_halfnormal.png'
    out_path = Path(argv[1]) if len(argv) > 1 else effects_path.with_name(default_name)
    doc = json.loads(effects_path.read_text(encoding='utf-8'))
    p = half_normal_plot(doc['effects'], doc['lenth'], out_path, compact=compact)
    print(f'wrote {p}')


if __name__ == '__main__':
    _main()
