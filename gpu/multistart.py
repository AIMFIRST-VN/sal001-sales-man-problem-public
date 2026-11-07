"""Multi-start gravity chain (user idea 2026-10-30): instead of one ring at the median, K small rings at
strategic spots (k-means centres, so dense areas get more of them), the centres chained together by a short
tour, and the whole necklace (ring - link - ring - ...) used as the chain's starting shape.

Compared at equal steps and replicas with the single median start and the multilevel (sub-truss) start;
gap vs an LKH tour (RUNS=1).

usage: multistart.py [N] [NMAPS]"""
import math, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'bench'))
from chain import run, run_multilevel, kmeans, tour_length


def two_opt(p, iters=50):
    """Order of a few hundred points: nearest neighbour + 2-opt (numpy)."""
    n = len(p); D = np.linalg.norm(p[:, None] - p[None], axis=2); o = [0]; left = set(range(1, n))
    while left:
        j = min(left, key=lambda x: D[o[-1], x]); o.append(j); left.remove(j)
    o = np.array(o)
    for _ in range(iters):
        better = False
        for i in range(1, n - 1):
            a, b = o[i - 1], o[i]; c, d = o[i:], np.roll(o, -1)[i:]
            gain = D[a, b] + D[c, d] - D[a, c] - D[b, d]
            k = int(np.argmax(gain))
            if gain[k] > 1e-12:
                o[i:i + k + 1] = o[i:i + k + 1][::-1]; better = True
        if not better:
            break
    return o


def necklace(cities, K, beads=24):
    """Rings around K centres (radius ~ the cluster's spread), visited in a short centre tour."""
    cent, size = kmeans(cities, K)
    lab = torch.cdist(cities, cent).argmin(1)
    order = two_opt(cent.cpu().numpy())
    pts = []
    for t, i in enumerate(order):
        m = cities[lab == i]; r = 0.5 * float((m - cent[i]).norm(dim=1).mean()) if len(m) else 0.0
        nxt = cent[order[(t + 1) % len(order)]]
        a0 = math.atan2(float(nxt[1] - cent[i][1]), float(nxt[0] - cent[i][0]))   # leave towards the next centre
        ang = a0 + torch.arange(beads, device=cities.device, dtype=cities.dtype) * (2 * math.pi / beads) + math.pi / beads
        pts.append(cent[i] + r * torch.stack([torch.cos(ang), torch.sin(ang)], 1))
    return torch.cat(pts)[None]


def maps(n, k, rng):
    out = []
    for i in range(k):
        if i % 2 == 0:
            out.append(('uniform', rng.random((n, 2))))
        else:
            c = rng.random((max(3, n // 80), 2))
            out.append(('cluster', np.clip(c[rng.integers(len(c), size=n)] + rng.normal(0, 0.02, (n, 2)), 0, 1)))
    return out


def lkh_len(p):
    import lkh_raw
    o = lkh_raw.solve_many(p, [dict(RUNS=1, SEED=1, MAX_TRIALS=200)])[0]
    return float(np.linalg.norm(p[o] - p[np.roll(o, -1)], axis=1).sum())


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; nm = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    dev = 'cuda'; rng = np.random.default_rng(11)
    for kind, p in maps(n, nm, rng):
        ref = lkh_len(p); c = torch.tensor(p, device=dev, dtype=torch.float32); res = {}
        for name in ('median', 'multilevel', 'neck_sqrt', 'neck_n/10', 'neck_n/4'):
            t0 = time.time()
            if name == 'median':
                _, _, L = run(c, B=16, order=3)
            elif name == 'multilevel':
                _, _, L = run_multilevel(c, B=16, order=2)
            else:
                K = {'neck_sqrt': int(math.sqrt(n)), 'neck_n/10': n // 10, 'neck_n/4': n // 4}[name]
                _, _, L = run(c, B=16, order=3, init_loop=necklace(c, K), T0=0.08 * n, steps=2000)
            res[name] = (100 * (float(L.min()) / ref - 1), time.time() - t0)
        print(kind, n, ' '.join(f'{k}: {g:.2f}% ({t:.0f}s)' for k, (g, t) in res.items()), flush=True)
