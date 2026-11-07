"""Fast large-n pipeline: a start tour (Hilbert curve, or gravity on coarse levels) refined by
parallel 2-opt over k-nearest-neighbour candidate moves on the GPU."""
import math
import numpy as np
import torch


def knn(c, k=8, chunk=4096):
    """k nearest neighbours of every city (excluding itself), on the GPU in chunks."""
    out = []
    for s in range(0, c.shape[0], chunk):
        d = torch.cdist(c[s:s + chunk], c)
        d[torch.arange(d.shape[0]), torch.arange(s, s + d.shape[0])] = float('inf')
        out.append(d.topk(k, largest=False).indices)
    return torch.cat(out)


def hilbert_order(c, bits=16):
    """Order cities along a Hilbert space-filling curve (Bartholdi-Platzman)."""
    p = c.detach().cpu().numpy()
    lo, hi = p.min(0), p.max(0)
    x = ((p - lo) / max((hi - lo).max(), 1e-12) * (2 ** bits - 1)).astype(np.int64)
    X, Y = x[:, 0].copy(), x[:, 1].copy()
    d = np.zeros(len(p), dtype=np.int64)
    s = 2 ** (bits - 1)
    while s > 0:
        rx = (X & s) > 0
        ry = (Y & s) > 0
        d += s * s * ((3 * rx) ^ ry)
        # rotate
        flip = ~ry
        swap_x = np.where(flip & rx, s - 1 - X, X)
        swap_y = np.where(flip & rx, s - 1 - Y, Y)
        X, Y = np.where(flip, swap_y, swap_x), np.where(flip, swap_x, swap_y)
        s //= 2
    return np.argsort(d, kind='stable')


def tour_len(c, t):
    p = c[torch.as_tensor(t, device=c.device)]
    return float((torch.roll(p, -1, 0) - p).norm(dim=1).sum())


def two_opt_parallel(c, t, nb, max_rounds=2000, verbose=False):
    """Parallel 2-opt. Every round evaluates, for every city a and each neighbour cc, the move
    that makes a-cc and succ(a)-succ(cc) edges; then applies a set of improving moves whose
    reversed segments do not overlap. Stops when no improving move is left."""
    n = len(t)
    t = np.asarray(t, dtype=np.int64).copy()
    dev = c.device
    K = nb.shape[1]
    for r in range(max_rounds):
        tt = torch.as_tensor(t, device=dev)
        pos = torch.empty(n, dtype=torch.long, device=dev); pos[tt] = torch.arange(n, device=dev)
        a = tt                                         # city at position i
        b = torch.roll(tt, -1)                         # successor
        cc = nb[a]                                     # (n, K) candidates
        pc = pos[cc]
        dd = tt[(pc + 1) % n]                          # successor of cc
        dab = (c[a] - c[b]).norm(dim=1)[:, None]
        dcd = (c[cc] - c[dd]).norm(dim=2)
        dac = (c[a][:, None] - c[cc]).norm(dim=2)
        dbd = (c[b][:, None] - c[dd]).norm(dim=2)
        gain = dab + dcd - dac - dbd                   # > 0 improves
        i = torch.arange(n, device=dev)[:, None].expand(-1, K)
        valid = (pc != i) & (dd != a[:, None]) & (cc != b[:, None])
        gain = torch.where(valid, gain, torch.full_like(gain, -1.0))
        g, kbest = gain.max(1)
        imp = torch.nonzero(g > 1e-10).flatten()
        if imp.numel() == 0:
            break
        # candidate moves: reverse positions lo+1 .. hi where lo/hi are the two edge positions
        gi = g[imp]
        jpos = pc[imp, kbest[imp]]
        lo = torch.minimum(imp, jpos); hi = torch.maximum(imp, jpos)
        order = gi.argsort(descending=True)
        lo, hi = lo[order].cpu().numpy(), hi[order].cpu().numpy()
        # greedy non-overlapping selection (intervals [lo, hi+1] must be disjoint)
        taken = []
        occupied = np.zeros(n + 1, dtype=bool)
        for l, h in zip(lo[:20000], hi[:20000]):
            if occupied[l:h + 2].any():
                continue
            occupied[l:h + 2] = True
            taken.append((l, h))
        for l, h in taken:
            t[l + 1:h + 1] = t[l + 1:h + 1][::-1]
        if verbose and r % 50 == 0:
            print(r, len(taken), tour_len(c, t))
    return t


def gravity_start(c, cluster=5, coarse_target=2000, B=8, order=2):
    """Global shape from the gravity chain on coarse levels only, then read every city off it."""
    from chain import kmeans, run, tour_from_loop
    n = c.shape[0]
    pts, w = c, torch.ones(n, device=c.device, dtype=c.dtype)
    levels = []
    while pts.shape[0] > coarse_target:
        cent, _ = kmeans(pts, max(4, pts.shape[0] // cluster), iters=15)
        lab = torch.cdist(pts, cent).argmin(1) if pts.shape[0] * cent.shape[0] < 4e8 else None
        if lab is None:
            lab = torch.cat([torch.cdist(pts[s:s + 4096], cent).argmin(1) for s in range(0, pts.shape[0], 4096)])
        w = torch.zeros(cent.shape[0], device=c.device, dtype=c.dtype).index_add_(0, lab, w)
        pts = cent
        levels.append(pts)
    from chain import run_multilevel
    loop, _, lens = run_multilevel(pts, B=B, order=order, weights=w)
    best = loop[lens.argmin()][None]
    # read all cities off the coarse chain (nearest point along it), in chunks
    return tour_from_loop(best, c)[0].cpu().numpy()
