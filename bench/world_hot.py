"""Hotspot attack on the World TSP record: K-city stretches of the record tour around the hottest cells
(bench/world_hotspots.json), each re-optimised as a fixed-end path by LKH STARTING FROM the record's own
path (INITIAL_TOUR_FILE), exact GEOM metres, several seeds, longer runs. Any gain > 0 is an improvement
of the whole tour (ends fixed); improved paths are saved for verification on the full tour.

usage: world_hot.py TOUR NCELLS WORKERS TIME_LIMIT K [K ...]   (JSON lines to bench/world_hot.jsonl)"""
import json, os, sys, time
import multiprocessing as mp
import numpy as np
from world_windows import geom, BIG, W, HERE

HOT = os.path.join(os.path.dirname(HERE), 'work', 'hot')
SEEDS = (1, 2, 3, 4)


def job(args):
    from elkai import _elkai
    tag, start, q, seed, tl = args
    m = len(q)
    D = geom(q[:, None, 0], q[None, :, 0], q[:, None, 1], q[None, :, 1])
    np.fill_diagonal(D, 0)
    old = int(D[np.arange(m - 1), np.arange(1, m)].sum())
    M = np.full((m + 1, m + 1), BIG, np.int64); M[:m, :m] = D; M[m, m] = 0
    M[m, 0] = M[0, m] = M[m, m - 1] = M[m - 1, m] = 0
    f = os.path.join(HOT, f'{tag}.init.tour')
    with open(f, 'w') as fh:                              # the record's own path, closed through the dummy
        fh.write(f'TYPE : TOUR\nDIMENSION : {m + 1}\nTOUR_SECTION\n' + '\n'.join(map(str, range(1, m + 2))) + '\n-1\nEOF\n')
    params = (f"PROBLEM_FILE = :stdin:\nRUNS = 1\nPRECISION = 1\nSEED = {seed}\nTIME_LIMIT = {tl}\n"
              f"MAX_TRIALS = {10 * m}\nINITIAL_TOUR_FILE = {f}\n")
    prob = (f"TYPE : TSP\nDIMENSION : {m + 1}\nEDGE_WEIGHT_TYPE : EXPLICIT\nEDGE_WEIGHT_FORMAT : FULL_MATRIX\n"
            "EDGE_WEIGHT_SECTION\n" + "\n".join(" ".join(map(str, r)) for r in M) + "\nEOF\n")
    del M
    t0 = time.time()
    t = [x - 1 for x in _elkai.solve_problem(params, prob)][:m + 1]
    k = t.index(m); t = t[k + 1:] + t[:k]
    if t[0] != 0:
        t = t[::-1]
    t = np.array(t)
    new = int(D[t[:-1], t[1:]].sum())
    r = {'tag': tag, 'start': start, 'm': m, 'seed': seed, 'old': old, 'new': new, 'gain': old - new,
         'diff_edges': int(np.sum(np.abs(np.diff(t)) != 1)), 'lat': round(float(q[:, 0].mean()), 2),
         'lon': round(float(q[:, 1].mean()), 2), 'lkh_s': round(time.time() - t0, 1)}
    if new < old:
        np.save(os.path.join(HOT, f'{tag}.s{seed}.improved.npy'), t)
    return r


if __name__ == '__main__':
    name, ncells, workers, tl = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    Ks = [int(x) for x in sys.argv[5:]]
    os.makedirs(HOT, exist_ok=True)
    ll = np.load(os.path.join(W, 'world.npy')); tour = np.load(os.path.join(W, f'world.{name}.npy'))
    n = len(tour)
    cells = json.load(open(os.path.join(HERE, 'world_hotspots.json')))['cells'][:ncells]
    lat0 = np.floor(ll[tour, 0]).astype(int); lon0 = np.floor(ll[tour, 1]).astype(int)
    jobs = []
    for c in cells:
        pos = np.where((lat0 == c['lat']) & (lon0 == c['lon']))[0]
        if not len(pos):
            continue
        runs = np.split(pos, np.where(np.diff(pos) > 1)[0] + 1)
        runs = sorted(runs, key=len, reverse=True)[:2]          # the two longest passes of the tour through the cell
        for run in runs:
            mid = int(run[len(run) // 2])
            for K in Ks:
                s = (mid - K // 2) % n
                idx = tour[(s + np.arange(K)) % n]
                tag = f"{name}_{c['lat']}_{c['lon']}_{s}_{K}"
                jobs += [(tag, s, ll[idx], seed, tl) for seed in SEEDS]
    print(f'{len(jobs)} jobs', flush=True)
    out = os.path.join(HERE, 'world_hot.jsonl')
    t0 = time.time(); best = 0
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=1) as pool, open(out, 'a') as f:
        for r in pool.imap_unordered(job, jobs, chunksize=1):
            f.write(json.dumps(r) + '\n'); f.flush()
            if r['gain'] > 0:
                print('GAIN', json.dumps(r), flush=True); best = max(best, r['gain'])
    print(json.dumps({'tour': name, 'jobs': len(jobs), 'best_gain_m': best, 'wall_s': round(time.time() - t0, 1)}), flush=True)
