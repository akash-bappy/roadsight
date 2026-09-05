"""Is the PB screen's response a surface, or a cliff? A diagnostic, not a rival analysis.

    .venv/bin/python codebase/tune/pb_collapse_check.py [--threshold 0.01]

`--pb-analyse` estimates each factor's main effect as mean(J | +1) - mean(J | -1).
That is a well-defined quantity for any response, but reading it as "moving this
factor across its range moves J by that much" assumes the response is roughly
additive over the design region. This screen's is not: a large fraction of the
factorial corners do not train at all, and the curvature test rejects the
first-order model outright (centre mean 0.232 vs factorial mean 0.086, t ~ 100).

When part of the design sits at the floor, a contrast is partly measuring WHICH
ROWS COLLAPSED rather than a gradient. This script separates the two questions:

  1. Which factors predict COLLAPSE?  -- a contrast on the binary indicator
     1[J < threshold], i.e. the difference in collapse RATE between levels. This
     is meaningful even when the response is a cliff, because it is a statement
     about probability of failure, not about a slope.
  2. Which factors move J AMONG ROWS THAT TRAINED? -- the ordinary contrast
     restricted to non-collapsed rows. Unbalanced (that is the price of
     conditioning on an outcome) so it is a descriptive quantity, NOT a
     hypothesis test, and it is reported without a Lenth margin on purpose.

Neither replaces `--pb-analyse`. Use this to decide whether its contrasts can be
read as a response surface at all, and to report the collapse fraction alongside
them, which is a finding about the search RANGES in its own right.
"""
import argparse
import glob
import json
import math
import statistics
import sys
from pathlib import Path

CODEBASE = Path(__file__).resolve().parent.parent


def load(screen_dir):
    d = json.loads((screen_dir / 'design.json').read_text(encoding='utf-8'))
    runs = {}
    for f in glob.glob(str(screen_dir / 'runs' / 'run_*.json')):
        r = json.loads(Path(f).read_text(encoding='utf-8'))
        if r.get('complete') and math.isfinite(r.get('J', float('nan'))):
            runs[r['run']] = r
    return d, runs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--screen', default='tune/result/pb-screening-yolo26n-musgd')
    ap.add_argument('--threshold', type=float, default=0.01,
                    help='J below this counts as a collapsed row (default 0.01)')
    args = ap.parse_args()

    sdir = Path(args.screen) if Path(args.screen).is_absolute() else CODEBASE / args.screen
    d, runs = load(sdir)
    names, nf = d['factors'], d['n_factorial']
    fact = sorted(i for i in runs if i < nf)
    centre = sorted(i for i in runs if i >= nf)
    if not fact:
        raise SystemExit('no completed factorial rows')

    J = {i: runs[i]['J'] for i in fact}
    dead = {i for i in fact if J[i] < args.threshold}

    print(f'=== {d["name"]} -- collapse diagnostic ===')
    print(f'{len(fact)}/{nf} factorial rows complete, threshold J < {args.threshold}')
    print(f'collapsed: {len(dead)}/{len(fact)} ({100*len(dead)/len(fact):.0f}%)')
    if centre:
        cj = [runs[i]['J'] for i in centre]
        print(f'centre    : n={len(cj)}, mean {statistics.fmean(cj):.4f}'
              + (f', sd {statistics.stdev(cj):.5f}' if len(cj) > 1 else ''))
    live = [i for i in fact if i not in dead]
    print(f'factorial : mean {statistics.fmean([J[i] for i in fact]):.4f}; '
          f'among the {len(live)} that trained, mean '
          f'{statistics.fmean([J[i] for i in live]):.4f}' if live else '')

    # 1. collapse rate by level
    rows = []
    for j, name in enumerate(names):
        plus = [i for i in fact if d['coded'][i][j] > 0]
        minus = [i for i in fact if d['coded'][i][j] < 0]
        if not plus or not minus:
            continue
        rp = sum(i in dead for i in plus) / len(plus)
        rm = sum(i in dead for i in minus) / len(minus)
        lp = [J[i] for i in plus if i not in dead]
        lm = [J[i] for i in minus if i not in dead]
        rows.append({
            'name': name, 'd_collapse': rp - rm, 'rate_hi': rp, 'rate_lo': rm,
            'n_hi': len(plus), 'n_lo': len(minus),
            'd_live': (statistics.fmean(lp) - statistics.fmean(lm)) if lp and lm else float('nan'),
            'n_live_hi': len(lp), 'n_live_lo': len(lm),
        })

    print('\n--- 1. collapse rate: does this factor predict TOTAL FAILURE? ---')
    print('    (difference in the fraction of rows scoring below threshold)')
    print(f"\n{'factor':<16}{'d(collapse)':>12}{'hi':>8}{'lo':>8}   interpretation")
    for r in sorted(rows, key=lambda r: -abs(r['d_collapse'])):
        tag = ''
        if abs(r['d_collapse']) >= 0.5:
            tag = 'STRONG -- drives collapse'
        elif abs(r['d_collapse']) >= 0.25:
            tag = 'moderate'
        print(f"{r['name']:<16}{r['d_collapse']:>+12.2f}{r['rate_hi']:>8.2f}"
              f"{r['rate_lo']:>8.2f}   {tag}")

    print('\n--- 2. effect among rows that TRAINED (descriptive, unbalanced) ---')
    print('    NOT a test: conditioning on an outcome breaks the design balance,')
    print('    so no Lenth margin is computed and none should be quoted.')
    print(f"\n{'factor':<16}{'d(J|trained)':>14}{'n+':>5}{'n-':>5}")
    live_rows = [r for r in rows if math.isfinite(r['d_live'])]
    for r in sorted(live_rows, key=lambda r: -abs(r['d_live'])):
        print(f"{r['name']:<16}{r['d_live']:>+14.4f}{r['n_live_hi']:>5}{r['n_live_lo']:>5}")

    strong = [r['name'] for r in rows if abs(r['d_collapse']) >= 0.5]
    print('\n--- reading ---')
    if strong:
        print(f'Collapse is concentrated on: {strong}.')
        print('Those factors have an interpretable contrast: they select the failure mode.')
        print()
        print('What this does NOT do, on the COMPLETE design, is bias the other factors.')
        print('Every column is orthogonal to every other, so among the 32 rows at any')
        print('factor X = +1 exactly 16 carry each level of a collapse driver, and the')
        print('same for X = -1. The dead rows therefore enter both of X\'s level means')
        print('equally and cancel in the difference. (This holds only once the design is')
        print('COMPLETE -- on a partial screen the split is uneven and bias is real.)')
        print()
        print('What it does cost is power and interpretability:')
        print('  * variance. Dead rows sit at the floor while live ones spread widely, so')
        print('    every contrast is noisier, Lenth\'s PSE grows, and ME grows with it.')
        print('    Real effects among the trained rows can be pushed below resolution.')
        print('  * the estimand. A main effect here is an average over a region that is')
        print(f'    ~{100*len(dead)/len(fact):.0f}% dead. It answers "what moves J averaged over this space,')
        print('    including the half of it where the model does not train" -- which is')
        print('    probably not the question. Narrowing the range of the collapse driver')
        print('    and re-screening targets the intended question directly.')
    else:
        print('No single factor dominates collapse at this threshold. That is the worse')
        print('case: failure is spread across the design, so no contrast cleanly separates')
        print('the two modes and the whole first-order reading is suspect.')
    print(f'\nReport the {100*len(dead)/len(fact):.0f}% collapse fraction with the contrasts.')
    print('It is a finding about the RANGES, not a nuisance to be dropped.')


if __name__ == '__main__':
    main()
