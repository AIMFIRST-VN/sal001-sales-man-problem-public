"""Pondering: K short LKH runs at once (different seeds; half start from our opening tour), then one
LKH tour-merge of the best M. Raced against one LKH run at equal wall-clock, and (CPU-fair) against
one LKH run given K x the search time.

usage: ponder.py K T_RUN name [name ...]   (JSON lines to bench/ponder.jsonl)"""
import json, os, sys, time
import multiprocessing as mp
import numpy as np
import rec, lkh_raw, tsplib

HERE = os.path.dirname(os.path.abspath(__file__))
FAST = dict(CANDIDATE_SET_TYPE='POPMUSIC', MAX_CANDIDATES=5, RUNS=1)


def run(name, K, T):
    p, ewt = tsplib.load(name); n = len(p); opt = tsplib.OPT[name]
    gap = lambda t: round(100 * (tsplib.tsplib_len(p, t, ewt) / opt - 1), 4)
    solve_many = lambda pars: lkh_raw.solve_many(p, pars, scale=1.0, ewt=ewt)
    K = min(K, max(4, int(20e9 / (n * 5000))))          # memory cap (~5 KB per city per LKH process)
    row = {'name': name, 'n': n, 'K': K, 'T': T}
    t0 = time.time()
    with mp.Pool(min(K, 116)) as pool:
        _, open_t, _ = rec.opening([('uniform', p)], pool)
    fo = os.path.join(lkh_raw.WORK, f'{name}.ponder.open.tour'); lkh_raw.write_tour(fo, open_t)
    pars = [dict(FAST, SEED=k + 1, TIME_LIMIT=T, **({'INITIAL_TOUR_FILE': fo} if k % 2 == 0 else {})) for k in range(K)]
    tours = solve_many(pars)
    gaps = [gap(t) for t in tours]
    best = np.argsort(gaps)[:min(K, 10)]
    files = []
    for j, b in enumerate(best):
        f = os.path.join(lkh_raw.WORK, f'{name}.ponder.{j}.tour'); lkh_raw.write_tour(f, tours[b]); files.append(f)
    merged = solve_many([dict(FAST, SEED=1, TIME_LIMIT=max(1, T // 2), INITIAL_TOUR_FILE=files[0], MERGE_TOUR_FILE=files)])[0]
    wall = time.time() - t0
    row['ours-ponder'] = {'s': round(wall, 1), 'gap': gap(merged), 'best_single': min(gaps), 'median_single': float(np.median(gaps))}
    t1 = time.time()
    o = solve_many([dict(FAST, SEED=1, TIME_LIMIT=max(1, int(wall)))])[0]
    row['lkh-equal-wall'] = {'s': round(time.time() - t1, 1), 'gap': gap(o)}
    t1 = time.time()
    o = solve_many([dict(FAST, SEED=1, TIME_LIMIT=int(K * T))])[0]
    row['lkh-equal-cpu'] = {'s': round(time.time() - t1, 1), 'gap': gap(o), 'TIME_LIMIT': int(K * T)}
    print(json.dumps(row), flush=True)
    open(os.path.join(HERE, 'ponder.jsonl'), 'a').write(json.dumps(row) + '\n')


if __name__ == '__main__':
    K, T = int(sys.argv[1]), int(sys.argv[2])
    for name in sys.argv[3:]:
        run(name, K, T)
