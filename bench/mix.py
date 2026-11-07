"""Mixed algorithms per region: a classifier labels each region (here the generator's own labels
stand in for the LLM), each region gets the algorithm for its pattern, the region paths are
joined in an order from a tour of the region centres, and the seams get a parallel 2-opt polish.

usage: mix.py mixed|lkh-regions|lkh-whole   (prints one JSON line)"""
import json, math, sys, time
from multiprocessing import Pool
import numpy as np
import elkai

sys.path.insert(0, __file__.rsplit('/bench/', 1)[0] + '/gpu')


def make_map(seed=11, m=1):
    """m multiplies the number of cities in every region (same area, denser)."""
    r = np.random.default_rng(seed)
    regs = []
    a = r.uniform(0, 2 * np.pi, 800 * m)                                           # ring
    regs.append(('ring', np.c_[0.25 + 0.2 * np.cos(a), 0.75 + 0.2 * np.sin(a)] + r.normal(0, 0.004, (800 * m, 2))))
    g = np.linspace(0.55, 0.95, int(round(30 * np.sqrt(m))))                                            # grid
    regs.append(('grid', np.array([(x, y) for y in g for x in g])))
    regs.append(('uniform', r.uniform([1.02, 0.52], [1.48, 0.98], (1200 * m, 2))))  # uniform patch
    for p, q in [((0.05, 0.05), (0.45, 0.2)), ((0.08, 0.45), (0.3, 0.1)), ((0.2, 0.48), (0.48, 0.3))]:
        t = r.uniform(0, 1, 300 * m)[:, None]                                      # lines
        regs.append(('line', np.array(p) + t * (np.array(q) - np.array(p)) + r.normal(0, 0.002, (300 * m, 2))))
    for _ in range(6):                                                         # clusters
        regs.append(('cluster', r.uniform([0.6, 0.1], [1.4, 0.4]) + r.normal(0, 0.02, (200 * m, 2))))
    return regs


def lkh_cycle(p):
    if len(p) < 4:
        return list(range(len(p)))
    d = {str(i): (float(x) * 1e6, float(y) * 1e6) for i, (x, y) in enumerate(p)}
    t = [int(i) for i in elkai.Coordinates2D(d).solve_tsp(runs=1)]
    return t[:-1] if len(t) > len(p) else t


def solve_region(kind_p):
    """Pattern-specific algorithm. Returns (order, closed?)."""
    kind, p = kind_p
    if kind == 'ring':                       # sort by angle around the centre
        c = p.mean(0)
        return list(np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))), True
    if kind == 'grid':                       # boustrophedon: rows, alternating direction
        ys = np.round(p[:, 1], 6)
        rows = sorted(set(ys))
        out = []
        for k, y in enumerate(rows):
            idx = np.where(ys == y)[0]
            idx = idx[np.argsort(p[idx, 0])]
            out += list(idx if k % 2 == 0 else idx[::-1])
        return out, False
    if kind == 'line':                       # sort along the principal axis (an open path)
        q = p - p.mean(0)
        ax = np.linalg.svd(q, full_matrices=False)[2][0]
        return list(np.argsort(q @ ax)), False
    return lkh_cycle(p), True                # clusters, uniform: LKH


def join(regs, sols):
    """Order regions by a tour of their centres; cut each closed tour where it joins best."""
    cent = np.array([p.mean(0) for _, p in regs])
    ro = lkh_cycle(cent) if len(regs) > 3 else list(range(len(regs)))
    pts, tour = [], []
    for _, p in regs:
        pts.append(p)
    allp = np.concatenate(pts)
    offs = np.cumsum([0] + [len(p) for p in pts])
    prev = None
    for k in ro:
        o, closed = sols[k]
        g = offs[k] + np.asarray(o)
        q = allp[g]
        if prev is None:
            tour += list(g); prev = q[-1]; continue
        if closed:                           # remove edge (i, i+1); enter at one end, leave at the other
            nxt = np.roll(q, -1, 0)
            el = np.linalg.norm(nxt - q, axis=1)
            c1 = np.linalg.norm(nxt - prev, axis=1) - el   # enter at i+1, walk forward, leave at i
            c2 = np.linalg.norm(q - prev, axis=1) - el     # enter at i, walk backward, leave at i+1
            i1, i2 = c1.argmin(), c2.argmin()
            if c1[i1] <= c2[i2]:
                seq = np.roll(g, -(i1 + 1))
            else:
                seq = np.roll(g[::-1], -(len(g) - 1 - i2))
        else:                                # open path: enter at the nearer end
            seq = g if np.linalg.norm(q[0] - prev) <= np.linalg.norm(q[-1] - prev) else g[::-1]
        tour += list(seq); prev = allp[seq[-1]]
    return allp, np.array(tour)


def length(p, t):
    q = p[t]
    return float(np.linalg.norm(np.roll(q, -1, 0) - q, axis=1).sum())


def polish(p, t):
    import torch
    from local import knn, two_opt_parallel
    c = torch.tensor(p, device='cuda', dtype=torch.float64)
    return two_opt_parallel(c, t, knn(c, 10))


if __name__ == '__main__':
    mode = sys.argv[1]
    regs = make_map()
    t0 = time.time()
    if mode == 'lkh-whole':
        allp = np.concatenate([p for _, p in regs])
        t = np.array(lkh_cycle(allp))
        print(json.dumps({'mode': mode, 'n': len(allp), 's': round(time.time() - t0, 1), 'len': round(length(allp, t), 4)}))
        sys.exit()
    work = regs if mode == 'mixed' else [('uniform', p) for _, p in regs]
    with Pool(16) as pool:
        sols = pool.map(solve_region, work)
    t1 = time.time()
    allp, t = join(regs, sols)
    L0 = length(allp, t)
    t2 = time.time()
    t = polish(allp, t)
    assert sorted(t) == list(range(len(allp)))
    print(json.dumps({'mode': mode, 'n': len(allp), 'regions': len(regs), 'solve_s': round(t1 - t0, 1),
                      'joined_len': round(L0, 4), 'polish_s': round(time.time() - t2, 1),
                      's': round(time.time() - t0, 1), 'len': round(length(allp, t), 4)}))
