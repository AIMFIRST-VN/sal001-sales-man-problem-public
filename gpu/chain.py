"""Batched gravity chain on the GPU: B replica chains hang on the same cities at once.

Same physics as src/engine.js (equal weights, closed chain, free joints):
  order 2  linear springs between beads, sliding rings
  order 3  constant tension T from the counterweight, sliding rings, table shaking
Each replica gets its own shaking noise, so the batch is a population of annealing runs.
"""
import math
import torch


def geometric_median(c, iters=200):
    x = c.mean(0)
    for _ in range(iters):
        d = (c - x).norm(dim=1).clamp_min(1e-9)
        x = (c / d[:, None]).sum(0) / (1 / d).sum()
    return x


def resample(loop, M):
    """Even arc-length spacing per replica. loop: (B, K, D) closed -> (B, M, D)."""
    nxt = torch.roll(loop, -1, dims=1)
    seg = (nxt - loop).norm(dim=2)                                   # (B, K)
    cum = torch.cat([torch.zeros_like(seg[:, :1]), seg.cumsum(1)], 1)  # (B, K+1)
    L = cum[:, -1:]
    s = L * torch.arange(M, device=loop.device, dtype=loop.dtype)[None] / M
    j = torch.searchsorted(cum.contiguous(), s.contiguous(), right=True).sub(1).clamp(0, loop.shape[1] - 1)
    a = torch.gather(loop, 1, j[..., None].expand(-1, -1, loop.shape[2]))
    b = torch.gather(nxt, 1, j[..., None].expand(-1, -1, loop.shape[2]))
    sl = torch.gather(seg, 1, j).clamp_min(1e-12)
    u = ((s - torch.gather(cum, 1, j)) / sl).clamp(0, 1)[..., None]
    return a + u * (b - a)


def nearest(loop, cities, chunk=None):
    """Nearest point on each replica's chain for every city.
    Returns segment index j (B, n), fraction u (B, n), offset vector city - q (B, n, D)."""
    B, M, D = loop.shape
    n = cities.shape[0]
    a = loop[:, None]                                  # (B, 1, M, D)
    e = (torch.roll(loop, -1, 1) - loop)[:, None]      # (B, 1, M, D)
    L2 = (e * e).sum(-1).clamp_min(1e-18)              # (B, 1, M)
    out_j, out_u, out_v = [], [], []
    step = chunk or max(1, int(2.5e8 // (B * M * D * 4)))
    for s in range(0, n, step):
        p = cities[None, s:s + step, None]             # (1, c, 1, D)
        u = (((p - a) * e).sum(-1) / L2).clamp(0, 1)   # (B, c, M)
        q = a + u[..., None] * e
        d2 = ((p - q) ** 2).sum(-1)
        j = d2.argmin(-1)                              # (B, c)
        uj = torch.gather(u, 2, j[..., None])[..., 0]
        qj = torch.gather(q, 2, j[..., None, None].expand(-1, -1, 1, D))[:, :, 0]
        out_j.append(j); out_u.append(uj); out_v.append(p[:, :, 0] - qj)
    return torch.cat(out_j, 1), torch.cat(out_u, 1), torch.cat(out_v, 1)


def tour_from_loop(loop, cities):
    """Order of the cities along each replica's chain: (B, n) indices."""
    j, u, _ = nearest(loop, cities)
    seg = (torch.roll(loop, -1, 1) - loop).norm(dim=2)
    cum = torch.cat([torch.zeros_like(seg[:, :1]), seg.cumsum(1)], 1)
    s = torch.gather(cum, 1, j) + u * torch.gather(seg, 1, j)
    return s.argsort(1)


def tour_length(cities, order):
    p = cities[order]                                  # (B, n, D)
    return (torch.roll(p, -1, 1) - p).norm(dim=2).sum(1)


def run(cities, B=16, order=3, steps=4000, settle=600, T0=None, T1=0.12, dt=0.0025,
        shake=0.0006, beads_per_city=5, r0=0.05, init_loop=None, max_sub=40, seed=7, weights=None):
    """Anneal B replica chains; returns (loop (B, M, D), tour orders (B, n), lengths (B,))."""
    dev, dt_ = cities.device, cities.dtype
    n, D = cities.shape
    M = max(30, beads_per_city * n)
    w = torch.ones(n, device=dev, dtype=dt_) if weights is None else weights
    T0 = 0.35 * float(w.sum()) if T0 is None else T0
    g = torch.Generator(device=dev).manual_seed(seed)
    if init_loop is not None:
        loop = resample(init_loop.expand(B, -1, -1).contiguous(), M)
    else:
        med = geometric_median(cities)
        ang = torch.arange(M, device=dev, dtype=dt_) * (2 * math.pi / M)
        ring = torch.zeros(M, D, device=dev, dtype=dt_)
        ring[:, 0], ring[:, 1] = torch.cos(ang), torch.sin(ang)
        loop = (med + r0 * ring)[None].repeat(B, 1, 1)
    eps = 0.004
    ar = torch.arange(B, device=dev)[:, None]
    # Implicit (backward Euler) step for the chain's own stiffness. With evenly spaced beads
    # the stiffness matrix k*Lap is circulant, so (I + dt*k*Lap) x' = x + dt*F_cities is
    # solved exactly by one FFT: unconditionally stable, no substeps.
    lam = 2 - 2 * torch.cos(2 * math.pi * torch.arange(M // 2 + 1, device=dev, dtype=dt_) / M)
    for k in range(steps + settle):
        T = T0 * (T1 / T0) ** min(1.0, k / steps)
        L = (torch.roll(loop, -1, 1) - loop).norm(dim=2).sum(1)      # (B,)
        h = (L / M).clamp_min(1e-5)
        # 2nd order: linear springs; 3rd order: constant tension T acts like springs of k = T/h
        kk = (T / h) if order == 3 else torch.full_like(h, T * M / 2.5)
        j, u, v = nearest(loop, cities)
        dist = v.norm(dim=2, keepdim=True).clamp_min(1e-12)
        pull = w[None, :, None] * v / dist * (dist / eps).clamp(max=1.0)
        F = torch.zeros_like(loop)
        F.index_put_((ar.expand_as(j), j), (1 - u)[..., None] * pull, accumulate=True)
        F.index_put_((ar.expand_as(j), (j + 1) % M), u[..., None] * pull, accumulate=True)
        rhs = loop + dt * F
        if order == 3 and shake:
            rhs = rhs + shake * max(0.0, 1 - k / steps) * torch.randn(loop.shape, generator=g, device=dev, dtype=dt_)
        loop = torch.fft.irfft(torch.fft.rfft(rhs, dim=1) / (1 + dt * kk[:, None, None] * lam[None, :, None]), n=M, dim=1)
        if (k + 1) % 10 == 0:
            loop = resample(loop, M)
    orders = tour_from_loop(loop, cities)
    return loop, orders, tour_length(cities, orders)


def kmeans(c, k, iters=30, seed=3):
    g = torch.Generator(device=c.device).manual_seed(seed)
    cent = c[torch.randperm(c.shape[0], generator=g, device=c.device)[:k]].clone()
    for _ in range(iters):
        lab = torch.cdist(c, cent).argmin(1)
        s = torch.zeros_like(cent).index_add_(0, lab, c)
        cnt = torch.zeros(k, device=c.device, dtype=c.dtype).index_add_(0, lab, torch.ones_like(c[:, 0]))
        cent = torch.where(cnt[:, None] > 0, s / cnt.clamp_min(1)[:, None], cent)
    lab = torch.cdist(c, cent).argmin(1)
    cnt = torch.bincount(lab, minlength=k)
    return cent[cnt > 0], cnt[cnt > 0].to(c.dtype)


def run_multilevel(cities, B=16, order=2, cluster=5, weights=None, **kw):
    """Sub-trusses: hang a chain on cluster centres (weight = cities in the cluster) first,
    recursively, and use the best coarse shape as the starting shape of the fine chain."""
    n = cities.shape[0]
    w = torch.ones(n, device=cities.device, dtype=cities.dtype) if weights is None else weights
    if n <= 14:
        return run(cities, B=B, order=order, weights=w, **kw)
    cent, size = kmeans(cities, max(4, round(n / cluster)))
    # cluster weight = total weight of its members
    lab = torch.cdist(cities, cent).argmin(1)
    cw = torch.zeros(cent.shape[0], device=cities.device, dtype=cities.dtype).index_add_(0, lab, w)
    loop_c, _, len_c = run_multilevel(cent, B=B, order=order, cluster=cluster, weights=cw, **kw)
    best = loop_c[len_c.argmin()][None]
    return run(cities, B=B, order=order, init_loop=best, T0=0.08 * float(w.sum()), steps=2000, weights=w, **kw)
