"""Proof run at larger n: ours vs LKH at EQUAL wall-clock, several seeds.

ours  opening (rec.opening, once) + LKH from that tour, POPMUSIC candidates, TIME_LIMIT = T
lkh   LKH from its own start, POPMUSIC candidates, TIME_LIMIT = T + opening seconds
All 2 x SEEDS runs of an instance go at once, one core each (fresh process per run).

usage: prove.py SEEDS name [name ...]   (JSON lines to bench/prove.jsonl)"""
import json, os, sys, time
import multiprocessing as mp
import numpy as np
import rec, lkh_raw, tsplib

HERE = os.path.dirname(os.path.abspath(__file__))
FAST = dict(CANDIDATE_SET_TYPE='POPMUSIC', MAX_CANDIDATES=5, RUNS=1)

if __name__ == '__main__':
    seeds = range(1, int(sys.argv[1]) + 1)
    for name in sys.argv[2:]:
        p, ewt = tsplib.load(name); n = len(p); opt = tsplib.OPT.get(name); T = max(5, int(n / 200))
        gap = lambda t: 100 * (tsplib.tsplib_len(p, t, ewt) / opt - 1)
        t0 = time.time()
        with mp.Pool(116) as pool:
            _, t, _ = rec.opening([('uniform', p)], pool)
        s_open = time.time() - t0
        f = os.path.join(lkh_raw.WORK, f'{name}.prove.open.tour'); lkh_raw.write_tour(f, t)
        pars = [dict(FAST, SEED=s, TIME_LIMIT=T, INITIAL_TOUR_FILE=f) for s in seeds]
        pars += [dict(FAST, SEED=s, TIME_LIMIT=T + int(round(s_open))) for s in seeds]
        t1 = time.time()
        tours = lkh_raw.solve_many(p, pars, scale=1.0, ewt=ewt)
        if opt is None:                      # no published optimum: gap to the best tour of this run
            opt = min(tsplib.tsplib_len(p, x, ewt) for x in tours + [t])
        g = [gap(x) for x in tours]
        k = len(seeds)
        row = {'name': name, 'n': n, 'T': T, 'open_s': round(s_open, 1), 'open_gap': round(gap(t), 3),
               'search_wall_s': round(time.time() - t1, 1),
               'ours': [round(x, 4) for x in g[:k]], 'lkh': [round(x, 4) for x in g[k:]],
               'ours_mean': round(float(np.mean(g[:k])), 4), 'lkh_mean': round(float(np.mean(g[k:])), 4),
               'ours_wins': int(sum(a < b for a, b in zip(g[:k], g[k:])))}
        print(json.dumps(row), flush=True)
        open(os.path.join(HERE, 'prove.jsonl'), 'a').write(json.dumps(row) + '\n')
