"""Does the pooled control's cache setting move Table 7's LOSO-minus-pooled gap?

The LOSO arms (run/loso) were trained with cache=true (= ram: mosaic companions drawn from
the whole dataset); the paper's pooled control (Table 3 YOLO26n, run/recipe) with cache=false
(64-image recency buffer). run/rebuttal-front/yolo26n is the same YOLO26n configuration and
seed with cache=ram, so the gap is recomputed against both pooled models on the matched
subsets. Reads the LOSO captures loso_strata.py cached in work/cache.

    YOLO_CONFIG_DIR=rebuttal/.ultralytics python rebuttal/loso_pooled_cache.py   # from codebase/
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evalkit as ek  # noqa: E402
from loso_strata import LOSO, POOLED, RUNS, SEASONS, WORK, ms, stems  # noqa: E402

POOLED_RAM = ek.CODEBASE / 'run' / 'rebuttal-front' / 'yolo26n' / 'yolo26n' / 'weights' / 'best.pt'


def main():
    meta = {r['image'].rsplit('.', 1)[0]: r for r in ek.metadata()}
    out = {'pooled_cache_false': str(POOLED.relative_to(ek.CODEBASE)),
           'pooled_cache_ram': str(POOLED_RAM.relative_to(ek.CODEBASE)), 'seasons': {}}
    for season in SEASONS:
        fold = LOSO / season
        matched = stems(fold / 'matched')
        matched_loc = [s for s in matched if meta[s]['geo_source'] != 'none']
        p = {k: ek.capture(w, fold / 'data_matched.yaml', 'test', cache=WORK / 'cache' / f'{tag}-{season}-matched.npz',
                           workdir=WORK / 'val')[0]
             for k, w, tag in (('false', POOLED, 'pooled'), ('ram', POOLED_RAM, 'pooled-ram'))}
        loso = {}
        for w in sorted(RUNS.glob(f'{season}-seed_*/weights/best.pt')):
            run = w.parent.parent.name
            rec, _ = ek.capture(w, fold / 'data.yaml', 'test', cache=WORK / 'cache' / f'{RUNS.name}-{run}.npz',
                                workdir=WORK / 'val')
            loso[run] = {'matched': ek.evaluate(rec, matched)['map'],
                         'matched_located': ek.evaluate(rec, matched_loc)['map']}
        d = {}
        for k, prec in p.items():
            pm, pml = ek.evaluate(prec)['map'], ek.evaluate(prec, matched_loc)['map']
            d[f'pooled_{k}'] = {'matched': pm, 'matched_located': pml,
                                'gap': ms([r['matched'] - pm for r in loso.values()]),
                                'gap_located': ms([r['matched_located'] - pml for r in loso.values()])}
        d['pooled_ram_minus_false'] = {'matched': d['pooled_ram']['matched'] - d['pooled_false']['matched'],
                                       'matched_located': d['pooled_ram']['matched_located'] -
                                       d['pooled_false']['matched_located']}
        out['seasons'][season] = d
        print(season, {k: (round(d[k]['gap']['mean'], 3), round(d[k]['gap_located']['mean'], 3))
                       for k in ('pooled_false', 'pooled_ram')},
              'ram-false', {k: round(v, 3) for k, v in d['pooled_ram_minus_false'].items()})
    (HERE / 'result_loso' / 'loso_pooled_cache.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
