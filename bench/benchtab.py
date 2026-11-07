"""Summarise candbench JSON lines (with improvement traces): per instance and arm, medians over seeds of
the gap (%) above the optimum after 60 / 300 / 900 s of LKH CPU time, the CPU seconds and trials to
reach 0.05 % and 0.01 % ('>' = median run never got there within the limit), optimum hits.
usage: benchtab.py FILE.jsonl...   (a later file's run replaces an earlier one with the same name/arm/seed)"""
import json, sys
import numpy as np
R = {}
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l)
        if r.get('rc', 0) == 0 and r.get('trace'):
            R[(r['name'], r['arm'], r['seed'])] = r
names = list(dict.fromkeys(k[0] for k in R)); arms = sorted({k[1] for k in R}, key=lambda a: (a[-1], a))


def gap_at(r, t):
    c = [c for _, c, s in r['trace'] if s <= t]
    return 100 * (c[-1] - r['opt']) / r['opt'] if c else np.inf


def reach(r, pct):
    return next(((tr, s) for tr, c, s in r['trace'] if c <= r['opt'] * (1 + pct / 100)), (np.inf, np.inf))


print('| instance | arm | seeds | gap 60 s | gap 300 s | gap 900 s | s to 0.05 % | trials to 0.05 % | s to 0.01 % | trials to 0.01 % | opt hits |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for n in names:
    for a in arms:
        rs = [r for k, r in R.items() if k[:2] == (n, a)]
        if not rs:
            continue
        med = lambda v: np.median(v)
        fmt = lambda v: '>' + str(int(rs[0]['tl'])) if not np.isfinite(v) else f'{v:.0f}'
        r5, r1 = [reach(r, 0.05) for r in rs], [reach(r, 0.01) for r in rs]
        print(f"| {n} | {a} | {len(rs)} | " + ' | '.join(f'{med([gap_at(r, t) for r in rs]):.4f}' for t in (60, 300, 900)) +
              f" | {fmt(med([x[1] for x in r5]))} | {fmt(med([x[0] for x in r5]))} | {fmt(med([x[1] for x in r1]))} | "
              f"{fmt(med([x[0] for x in r1]))} | {sum(r['t_opt'] is not None for r in rs)}/{len(rs)} |")
