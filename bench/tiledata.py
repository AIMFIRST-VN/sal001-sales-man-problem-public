"""Training data for the tile tokenizer: random mixed maps (rings, grids, uniform patches, lines,
clusters, blobs; random count, place, size, rotation, density), each with a near-optimal LKH tour.

usage: tiledata.py START COUNT WORKERS   (maps START..START+COUNT-1 -> work/tiledata/<seed>.npz)"""
import os, sys, time
import numpy as np
import lkh_raw

OUT = os.path.join(lkh_raw.WORK, 'tiledata')
FAST = dict(CANDIDATE_SET_TYPE='POPMUSIC', MAX_CANDIDATES=5, RUNS=1)


def part(r, kind, m):
    if kind == 'ring':
        a = r.uniform(0, 2 * np.pi, m); w = r.uniform(0.3, 1)
        return np.c_[np.cos(a), w * np.sin(a)] + r.normal(0, r.uniform(0.002, 0.03), (m, 2))
    if kind == 'grid':
        k = max(2, int(np.sqrt(m))); g = np.linspace(-1, 1, k)
        q = np.array([(x, y) for y in g for x in g])
        return q[r.random(len(q)) < r.uniform(0.7, 1)] + r.normal(0, r.uniform(0, 0.004), (1, 2))
    if kind == 'uniform':
        return r.uniform(-1, 1, (m, 2)) * [1, r.uniform(0.3, 1)]
    if kind == 'line':
        t = r.uniform(-1, 1, m)
        bend = r.uniform(-0.5, 0.5)
        return np.c_[t, bend * t ** 2] + r.normal(0, r.uniform(0.002, 0.02), (m, 2))
    if kind == 'cluster':
        return r.normal(0, r.uniform(0.1, 0.5), (m, 2))
    sub = r.normal(0, 0.6, (r.integers(3, 12), 2))        # blob: clusters of clusters
    return sub[r.integers(0, len(sub), m)] + r.normal(0, r.uniform(0.03, 0.15), (m, 2))


def random_map(seed, n=None):
    r = np.random.default_rng(seed)
    n = n or int(r.integers(2000, 8001))
    kinds = r.choice(['ring', 'grid', 'uniform', 'line', 'cluster', 'blob'], r.integers(2, 15))
    w = r.dirichlet(np.ones(len(kinds)) * 0.8)
    pts = []
    for kind, wi in zip(kinds, w):
        m = max(30, int(wi * n))
        q = part(r, kind, m)
        th = r.uniform(0, 2 * np.pi); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        pts.append(q @ R.T * r.uniform(0.04, 0.3) + r.uniform(0, 1, 2))
    p = np.concatenate(pts)
    p = p - p.min(0)
    p = p / p.max()
    return np.unique(np.round(p, 6), axis=0)                 # no duplicate cities


if __name__ == '__main__':
    start, count, workers = map(int, sys.argv[1:4])
    os.makedirs(OUT, exist_ok=True)
    seeds = [s for s in range(start, start + count) if not os.path.exists(os.path.join(OUT, f'{s}.npz'))]
    for i in range(0, len(seeds), workers):
        wave = seeds[i:i + workers]
        maps = [random_map(s) for s in wave]
        t0 = time.time()
        # one process per map: solve_many takes one map, so run each wave map-by-map in parallel
        import multiprocessing as mp
        ctx = mp.get_context('spawn'); jobs = []
        for s, p in zip(wave, maps):
            par = dict(FAST, SEED=1, TIME_LIMIT=max(10, len(p) // 250))
            q = ctx.Queue(); pr = ctx.Process(target=lkh_raw._run, args=(*lkh_raw._texts(p, 1e6, 'EUC_2D', par), q))
            pr.start(); jobs.append((s, p, pr, q))
        for s, p, pr, q in jobs:
            t = q.get(); pr.join()
            if isinstance(t, Exception):
                print('fail', s, t, flush=True); continue
            np.savez_compressed(os.path.join(OUT, f'{s}.npz'), p=p.astype(np.float64), t=t.astype(np.int32))
        print(f'wave {i // workers}: {len(wave)} maps, {time.time() - t0:.0f}s', flush=True)
