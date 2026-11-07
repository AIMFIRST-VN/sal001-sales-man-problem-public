"""Diff two tours: edges only in A / only in B, grouped into connected pieces of the symmetric
difference graph; each piece labelled by region kind, seam (touches 2+ regions), and the length
each tour spends on its own edges there.

usage: diff.py  (5k mixed map: our opening tour vs LKH)"""
import json, os, sys, time
import multiprocessing as mp
import numpy as np
import mix, rec, lkh_raw


def edges(t):
    return {tuple(sorted((int(a), int(b)))) for a, b in zip(t, np.roll(t, -1))}


def pieces(EA, EB):
    """Connected components of the symmetric difference (union-find over its endpoints)."""
    diff = list((EA - EB) | (EB - EA))
    par = {}
    def f(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, b in diff:
        par[f(a)] = f(b)
    comp = {}
    for e in diff:
        comp.setdefault(f(e[0]), []).append(e)
    return list(comp.values())


if __name__ == '__main__':
    regs = mix.make_map()
    kinds = [k for k, _ in regs]
    region = np.concatenate([np.full(len(q), i) for i, (_, q) in enumerate(regs)])
    with mp.Pool(16) as pool:
        p, ours, _ = rec.opening(regs, pool)
    lkh = lkh_raw.solve(p, RUNS=1, TIME_LIMIT=40, SEED=1, CANDIDATE_SET_TYPE='POPMUSIC', MAX_CANDIDATES=5)
    np.save('bench/diff-ours.npy', ours); np.save('bench/diff-lkh.npy', lkh)
    EA, EB = edges(ours), edges(lkh)
    el = lambda e: float(np.linalg.norm(p[e[0]] - p[e[1]]))
    rows = []
    for comp in pieces(EA, EB):
        cities = {c for e in comp for c in e}
        regs_in = sorted({int(region[c]) for c in cities})
        a = sum(el(e) for e in comp if e in EA); b = sum(el(e) for e in comp if e in EB)
        rows.append({'cities': len(cities), 'seam': len(regs_in) > 1,
                     'kind': '+'.join(sorted({kinds[r] for r in regs_in})), 'ours': a, 'lkh': b, 'loss': a - b})
    L = lambda t: mix.length(p, t)
    print(f"ours {L(ours):.4f}  lkh {L(lkh):.4f}  shared edges {len(EA & EB)}/{len(p)}  pieces {len(rows)}")
    agg = {}
    for r in rows:
        k = ('SEAM ' if r['seam'] else '') + r['kind']
        g = agg.setdefault(k, [0, 0.0, 0, 0])
        g[0] += 1; g[1] += r['loss']; g[2] += r['loss'] > 1e-9; g[3] += r['loss'] < -1e-9
    print(f"{'where':28s} pieces  loss(ours-lkh)  lkh better  ours better")
    for k, (n, loss, lw, ow) in sorted(agg.items(), key=lambda x: -x[1][1]):
        print(f"{k:28s} {n:6d}  {loss:13.4f}  {lw:10d}  {ow:11d}")
    print("best-of-both per piece (upper bound for a GPX-style patch):",
          round(L(lkh) - sum(-r['loss'] for r in rows if r['loss'] < 0), 4))
    json.dump(rows, open('bench/diff.json', 'w'))
