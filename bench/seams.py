"""Seam verifier + repair for the region-stitched tour (bench/mix.py).

verify: flags seam edges (endpoints in different regions) and long edges (> 3x the local
        nearest-neighbour spacing); renders crops around the worst flags to PNG for a visual check.
repair: re-solves a window of the tour around each flag with LKH as a fixed-end path
        (dummy node trick), windows in parallel; then a sweep of overlapping windows over the
        whole tour.

usage: seams.py lkh-regions|mixed   (prints one JSON line, writes bench/seams-*.png)"""
import json, sys, time
import multiprocessing as mp
import numpy as np
import elkai
import mix

BIG = 10 ** 9


def path_lkh(p):
    """Shortest path through p with p[0] and p[-1] fixed as ends. Returns a permutation of range(len(p))."""
    m = len(p)
    if m < 5:
        return list(range(m))
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    d = np.rint(1e4 * d / max(d.max(), 1e-12)).astype(np.int64)   # LKH multiplies by 100 in int32:
    D = np.full((m + 1, m + 1), m * 10 ** 4, dtype=np.int64)        # keep BIG = m*max well below 2^31/100
    D[:m, :m] = d
    D[m, m] = 0
    D[m, 0] = D[0, m] = D[m, m - 1] = D[m - 1, m] = 0
    t = [int(i) for i in elkai.DistanceMatrix(D.tolist()).solve_tsp(runs=1)]
    t = t[:-1] if len(t) > m + 1 else t
    k = t.index(m)
    t = t[k + 1:] + t[:k]                    # dummy removed: a path between 0 and m-1
    return t if t[0] == 0 else t[::-1]


def improve_windows(p, t, starts, w):
    """Re-solve disjoint tour windows [s, s+w) as fixed-end paths, in parallel."""
    n = len(t)
    starts = sorted(set(int(s) % n for s in starts))
    chosen, last = [], -BIG                  # keep windows disjoint so they can be applied together
    for s in starts:
        if s >= last and s + w <= n:
            chosen.append(s); last = s + w
    jobs = [p[t[s:s + w]] for s in chosen]
    with mp.get_context('spawn').Pool(16) as pool:   # spawn: the parent already holds CUDA
        sols = pool.map(path_lkh, jobs)
    t = t.copy()
    for s, o in zip(chosen, sols):
        seg = t[s:s + w]
        new = seg[o]
        a = np.linalg.norm(np.diff(p[new], axis=0), axis=1).sum()   # open path lengths
        b = np.linalg.norm(np.diff(p[seg], axis=0), axis=1).sum()
        if a < b - 1e-12:
            t[s:s + w] = new
    return t, len(chosen)


def flags(p, t, region):
    n = len(t)
    q = p[t]
    el = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1)
    import torch
    from local import knn
    c = torch.tensor(p, device='cuda')
    nb = knn(c, 5).cpu().numpy()
    spacing = np.linalg.norm(p[nb] - p[:, None], axis=2).mean(1)
    seam = region[t] != region[np.roll(t, -1)]
    long_ = el > 3 * np.maximum(spacing[t], spacing[np.roll(t, -1)])
    return np.where(seam | long_)[0], el


def render(p, t, idx, el, name, k=6, r=0.08):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    worst = idx[np.argsort(-el[idx])][:k]
    fig, ax = plt.subplots(1, k, figsize=(3 * k, 3))
    q = p[t]; qq = np.r_[q, q[:1]]
    for a, i in zip(ax, worst):
        cx, cy = q[i]
        a.plot(qq[:, 0], qq[:, 1], '-', lw=0.8, color='0.3')
        a.plot(p[:, 0], p[:, 1], '.', ms=2, color='k')
        a.plot([q[i, 0], q[(i + 1) % len(q), 0]], [q[i, 1], q[(i + 1) % len(q), 1]], '-', lw=2, color='r')
        a.set_xlim(cx - r, cx + r); a.set_ylim(cy - r, cy + r); a.set_aspect('equal')
        a.set_xticks([]); a.set_yticks([]); a.set_title(f'edge {i}  len {el[i]:.3f}', fontsize=8)
    fig.tight_layout(); fig.savefig(name, dpi=80); plt.close(fig)
    return [int(i) for i in worst]


if __name__ == '__main__':
    mode = sys.argv[1]
    regs = mix.make_map()
    region = np.concatenate([np.full(len(p), k) for k, (_, p) in enumerate(regs)])
    t0 = time.time()
    work = regs if mode == 'mixed' else [('uniform', p) for _, p in regs]
    with mp.Pool(16) as pool:
        sols = pool.map(mix.solve_region, work)
    p, t = mix.join(regs, sols)
    t = mix.polish(p, t)
    L1, t1 = mix.length(p, t), time.time() - t0
    idx, el = flags(p, t, region)
    shown = render(p, t, idx, el, f'bench/seams-{mode}-before.png')
    log = {'mode': mode, 'stitched_len': round(L1, 4), 'stitched_s': round(t1, 1), 'flags': len(idx)}
    W = 400
    # 1) windows centred on the flags, 2) sweeps of overlapping windows over the whole tour
    for rnd, starts in enumerate([idx - W // 2, np.arange(0, len(t), W), np.arange(W // 2, len(t), W)]):
        t, nw = improve_windows(p, t, starts, W)
        if rnd == 0:
            t = np.roll(t, W // 3)           # windows can't wrap; shift so the next sweep covers the cut
        log[f'pass{rnd}'] = {'windows': nw, 'len': round(mix.length(p, t), 4), 's': round(time.time() - t0, 1)}
    t = mix.polish(p, t)
    idx2, el2 = flags(p, t, region)
    render(p, t, idx2, el2, f'bench/seams-{mode}-after.png')
    log.update({'final_len': round(mix.length(p, t), 4), 's': round(time.time() - t0, 1), 'flags_after': len(idx2)})
    print(json.dumps(log))


def portal_job(args):
    p, a, b = args
    """Fixed-end path through region p from city a to city b."""
    rest = [i for i in range(len(p)) if i != a and i != b]
    idx = np.array([a] + rest + [b])
    return idx[path_lkh(p[idx])] if len(p) > 1 else idx


def portal_tour(regs):
    """Region order from a tour of the centres; between consecutive regions the closest city pair
    becomes exit/entry portals; every region is solved as a fixed-end path between its portals."""
    cent = np.array([p.mean(0) for _, p in regs])
    ro = mix.lkh_cycle(cent)
    K = len(ro)
    entry, exit_ = {}, {}
    for i in range(K):
        u, v = ro[i], ro[(i + 1) % K]
        d = np.linalg.norm(regs[u][1][:, None] - regs[v][1][None], axis=2)
        if u in entry:                       # exit must differ from the entry already chosen
            d[entry[u]] = np.inf
        a, b = np.unravel_index(d.argmin(), d.shape)
        exit_[u], entry[v] = int(a), int(b)
    u0 = ro[0]                               # first region's entry was set last; fix a clash
    if entry[u0] == exit_[u0]:
        d = np.linalg.norm(regs[u0][1] - regs[u0][1][exit_[u0]], axis=1); d[exit_[u0]] = np.inf
        exit_[u0] = int(d.argmin())
    with mp.Pool(16) as pool:
        paths = pool.map(portal_job, [(regs[k][1], entry[k], exit_[k]) for k in ro])
    offs = np.cumsum([0] + [len(p) for _, p in regs])
    return np.concatenate([np.concatenate([p for _, p in regs])]), np.concatenate([offs[k] + o for k, o in zip(ro, paths)])
