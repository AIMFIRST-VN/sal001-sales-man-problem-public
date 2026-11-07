"""Tile tokenizer: a map becomes quadtree tiles (<= CAP cities each), one token per tile.

Target ("tile flow"): for every candidate pair of tiles (linked by some city k-NN edge), how many times
the near-optimal tour crosses between them (0, 1, 2, 3+). One prediction serves every game phase:
  opening    greedy-edge construction that avoids crossings the model calls 0
  middlegame tiles where our tour's flow disagrees with the prediction = where to re-solve
  endgame    pairs predicted 0 drop out of the LKH candidate set

Model: local graph attention over each tile's k nearest tiles with relative geometry only, so it is
translation / rotation-equivariant-ish, scale-free and linear in the number of tiles (size of the
map does not matter: trained on 2k-8k cities, used on 33k or 1.9M).
Featurisation is numpy + scipy (runs anywhere); the model is torch."""
import numpy as np
from scipy.spatial import cKDTree

CAP = 48
KNN_CITY = 8
KNN_TILE = 16
NCLS = 4


def quadtree(p, cap=CAP):
    lo = p.min(0); size = (p.max(0) - lo).max() * (1 + 1e-9) + 1e-12
    lab = np.empty(len(p), np.int64); box = []
    stack = [(np.arange(len(p)), lo[0], lo[1], size)]
    while stack:
        ids, x, y, s = stack.pop()
        if len(ids) <= cap or s < 1e-9 * size:
            lab[ids] = len(box); box.append((x, y, s)); continue
        h = s / 2; q = p[ids]; bx = q[:, 0] >= x + h; by = q[:, 1] >= y + h
        for a in (0, 1):
            for b in (0, 1):
                m = (bx == a) & (by == b)
                if m.any():
                    stack.append((ids[m], x + a * h, y + b * h, h))
    return lab, np.array(box)


def tokenize(p, tour=None):
    """-> dict of arrays: tile tokens, tile neighbourhood + edge geometry, candidate pairs (+ labels)."""
    p = (p - p.min(0)) / max(np.ptp(p, 0).max(), 1e-12)
    n = len(p)
    lab, box = quadtree(p)
    T = len(box)
    tree = cKDTree(p)
    dk, ik = tree.query(p, KNN_CITY + 1)
    dk, ik = dk[:, 1:], ik[:, 1:]
    unit = np.median(dk[:, 0]) + 1e-12                       # map length unit: median NN distance
    cnt = np.bincount(lab, minlength=T).astype(float)
    cen = np.stack([np.bincount(lab, p[:, j], T) for j in (0, 1)], 1) / cnt[:, None]
    s = box[:, 2]
    # occupancy 4x4 inside each tile + covariance shape + local NN scale
    cx = np.clip(((p[:, 0] - box[lab, 0]) / s[lab] * 4).astype(int), 0, 3)
    cy = np.clip(((p[:, 1] - box[lab, 1]) / s[lab] * 4).astype(int), 0, 3)
    occ = np.zeros((T, 16)); np.add.at(occ, (lab, cy * 4 + cx), 1); occ /= cnt[:, None]
    d = p - cen[lab]
    cxx = np.bincount(lab, d[:, 0] ** 2, T) / cnt; cyy = np.bincount(lab, d[:, 1] ** 2, T) / cnt
    cxy = np.bincount(lab, d[:, 0] * d[:, 1], T) / cnt
    tr = cxx + cyy; det = cxx * cyy - cxy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0)); l1 = tr / 2 + disc; l2 = np.maximum(tr / 2 - disc, 0)
    aniso = 1 - l2 / np.maximum(l1, 1e-30)
    spread = np.sqrt(tr) / s
    nn = np.bincount(lab, np.log(dk[:, 0] / unit + 1e-9), T) / cnt
    tok = np.column_stack([np.log(cnt), np.log(s / unit), aniso, spread, nn, occ,
                           (cen - box[:, :2]) / s[:, None] - 0.5])          # 23 features
    # tile neighbourhood (self included) with relative geometry, in units of the tile's own size
    tt = cKDTree(cen)
    _, nb = tt.query(cen, min(KNN_TILE, T))
    nb = nb.reshape(T, -1)
    rel = (cen[nb] - cen[:, None]) / s[:, None, None]
    geo = np.concatenate([rel, np.log(np.linalg.norm(rel, axis=2, keepdims=True) + 1e-3),
                          np.log(s[nb] / s[:, None])[..., None]], 2)       # (T, k, 4)
    # candidate pairs: tiles linked by a city k-NN edge
    a = np.repeat(np.arange(n), KNN_CITY); b = ik.ravel(); dl = dk.ravel()
    ta, tb = lab[a], lab[b]
    m = ta != tb
    lo_, hi_ = np.minimum(ta[m], tb[m]), np.maximum(ta[m], tb[m])
    key = lo_ * T + hi_
    uk, inv = np.unique(key, return_inverse=True)
    pa, pb = uk // T, uk % T
    mind = np.full(len(uk), np.inf); np.minimum.at(mind, inv, dl[m])
    ncross = np.bincount(inv, minlength=len(uk))
    rel_ab = (cen[pb] - cen[pa]) / np.sqrt(s[pa] * s[pb])[:, None]
    pf = np.column_stack([np.log(mind / unit + 1e-9), np.log(ncross), np.abs(rel_ab),
                          np.log(np.linalg.norm(rel_ab, axis=1) + 1e-3), np.abs(np.log(s[pa] / s[pb]))])
    out = dict(lab=lab, tok=tok.astype(np.float32), nb=nb, geo=geo.astype(np.float32), pa=pa, pb=pb,
               pf=pf.astype(np.float32), T=T, unit=unit)
    if tour is not None:
        out.update(flow_labels(lab, T, uk, tour))
    return out


def tour_flow(lab, T, tour):
    """Crossing count per tile pair key (lo*T+hi) for a tour."""
    u, v = lab[tour], lab[np.roll(tour, -1)]
    m = u != v
    key = np.minimum(u[m], v[m]) * T + np.maximum(u[m], v[m])
    k, c = np.unique(key, return_counts=True)
    return k, c


def flow_labels(lab, T, uk, tour):
    k, c = tour_flow(lab, T, tour)
    y = np.zeros(len(uk), np.int64)
    pos = np.searchsorted(uk, k); ok = (pos < len(uk)) & (uk[np.minimum(pos, len(uk) - 1)] == k)
    y[pos[ok]] = np.minimum(c[ok], NCLS - 1)
    return dict(y=y, coverage=float(c[ok].sum() / max(c.sum(), 1)))


# ---------------------------------------------------------------- opening: greedy edge + tile flow

def greedy_open(p, lab, pair_key, p0, alpha=1.0, T=None, k=10):
    """Greedy edge matching on city k-NN edges. An edge between tiles costs d * (1 + alpha * P(flow=0))
    (pairs not scored by the model count as P0 = 1). Fragments are then chained nearest-endpoint first."""
    n = len(p)
    tree = cKDTree(p)
    dk, ik = tree.query(p, k + 1)
    a = np.repeat(np.arange(n), k); b = ik[:, 1:].ravel(); d = dk[:, 1:].ravel()
    keep = a < b
    a, b, d = a[keep], b[keep], d[keep]
    ta, tb = lab[a], lab[b]
    cost = d.copy()
    cross = ta != tb
    if alpha and cross.any():
        key = np.minimum(ta[cross], tb[cross]) * T + np.maximum(ta[cross], tb[cross])
        pos = np.searchsorted(pair_key, key); pos = np.minimum(pos, len(pair_key) - 1)
        q0 = np.where(pair_key[pos] == key, p0[pos], 1.0)
        cost[cross] = d[cross] * (1 + alpha * q0)
    order = np.argsort(cost, kind='stable')
    deg = np.zeros(n, np.int8); parent = np.arange(n)
    adj = -np.ones((n, 2), np.int64)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for e in order:
        u, v = a[e], b[e]
        if deg[u] >= 2 or deg[v] >= 2:
            continue
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        parent[ru] = rv
        adj[u, deg[u]] = v; adj[v, deg[v]] = u; deg[u] += 1; deg[v] += 1
    # fragments: walk from every endpoint (deg < 2)
    seen = np.zeros(n, bool); frags = []
    for s0 in np.where(deg < 2)[0]:
        if seen[s0]:
            continue
        f = [s0]; seen[s0] = True; prev, cur = -1, s0
        while True:
            nx = adj[cur, 0] if adj[cur, 0] != prev else adj[cur, 1]
            if nx < 0 or seen[nx]:
                break
            f.append(nx); seen[nx] = True; prev, cur = cur, nx
        frags.append(np.array(f))
    # chain fragments: nearest free endpoint, greedy
    F = len(frags)
    ends = np.array([[f[0], f[-1]] for f in frags])
    free = np.ones(F, bool); free[0] = False
    tour = [frags[0]]; tail = frags[0][-1]
    E = p[ends]                                                   # (F, 2, 2)
    te = lab[ends]
    q0map = dict(zip(pair_key.tolist(), p0.tolist())) if alpha else None
    for _ in range(F - 1):
        dd = np.linalg.norm(E - p[tail], axis=2); dd[~free] = np.inf
        if alpha:                                                 # flow-aware joins too
            tt = lab[tail]
            kk = np.minimum(te, tt) * T + np.maximum(te, tt)
            q = np.array([0.0 if x % T == x // T else q0map.get(x, 1.0) for x in kk.ravel()]).reshape(kk.shape)
            dd = dd * (1 + alpha * q)
        j, side = np.unravel_index(dd.argmin(), dd.shape)
        f = frags[j] if side == 0 else frags[j][::-1]
        tour.append(f); tail = f[-1]; free[j] = False
    t = np.concatenate(tour)
    assert len(t) == n
    return t


def tour_length(p, t):
    q = p[t]
    return float(np.linalg.norm(np.roll(q, -1, 0) - q, axis=1).sum())
