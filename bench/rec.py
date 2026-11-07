"""Recursive divide and conquer with game phases, against plain LKH at equal wall-clock time.

opening:  regions (the generator's labels stand in for the classifier); a region over LEAF cities is
          split again by k-means; the parts of a region are ordered by a fixed-end path through their
          centres, joined by closest-pair portals; every leaf is a fixed-end LKH path (all leaves of
          all levels solved in one parallel pool).
endgame:  LKH on the whole map started from that tour (POPMUSIC candidates, TIME_LIMIT).
baseline: LKH on the whole map, POPMUSIC candidates, same total wall-clock time, its own start.

usage: rec.py SCALE ENDGAME_S [WORKERS]    (SCALE 4 -> 20k cities; prints JSON lines)"""
import json, os, sys, time
import multiprocessing as mp
import numpy as np
from scipy.spatial import cKDTree
import mix, seams, lkh_raw

LEAF = 1000


def kmeans(p, k, iters=20, seed=0):
    r = np.random.default_rng(seed)
    c = p[r.choice(len(p), k, replace=False)]
    for _ in range(iters):
        lab = cKDTree(c).query(p)[1]                 # nearest centre (no n x k matrix)
        c = np.array([p[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
    return lab


def portals(parts, order):
    """Closest-pair exits/entries between consecutive parts of an open sequence."""
    entry, exit_ = {}, {}
    for u, v in zip(order[:-1], order[1:]):
        d, j = cKDTree(parts[v]).query(parts[u])     # nearest city of v for every city of u (no n x m matrix)
        if u in entry and len(parts[u]) > 1:
            d[entry[u]] = np.inf
        a = int(d.argmin())
        exit_[u], entry[v] = a, int(j[a])
    return entry, exit_


def plan(p, ids, a, b, jobs):
    """Open path through cities ids (indices into p) from ids[a] to ids[b]. Appends leaf jobs and
    returns a nested plan: ('leaf', job index) or ('seq', [subplans])."""
    if len(ids) <= LEAF:
        jobs.append((p[ids], a, b, ids))
        return ('leaf', len(jobs) - 1)
    k = int(np.ceil(len(ids) / LEAF))
    lab = kmeans(p[ids], k)
    parts = [np.where(lab == j)[0] for j in range(k) if (lab == j).any()]
    k = len(parts)
    ia = next(j for j in range(k) if a in parts[j]); ib = next(j for j in range(k) if b in parts[j])
    cent = np.array([p[ids[q]].mean(0) for q in parts])
    if ia == ib:                             # both ends in one part: move the exit city to the nearest other part
        d = np.linalg.norm(cent - p[ids[b]], axis=1); d[ia] = np.inf
        ib = int(d.argmin())
        parts[ia] = parts[ia][parts[ia] != b]; parts[ib] = np.append(parts[ib], b)
        cent = np.array([p[ids[q]].mean(0) for q in parts])
    rest = [j for j in range(k) if j not in (ia, ib)]
    o = seams.path_lkh(cent[[ia] + rest + [ib]])
    order = [([ia] + rest + [ib])[i] for i in o]
    pts = [p[ids[q]] for q in parts]
    entry, exit_ = portals(pts, order)
    local = {j: list(parts[j]) for j in range(k)}
    entry[order[0]] = local[order[0]].index(a); exit_[order[-1]] = local[order[-1]].index(b)
    out = []
    for j in order:
        e, x = entry[j], exit_[j]
        if e == x and len(parts[j]) > 1:     # portal clash: leave by the next-closest city
            d = np.linalg.norm(pts[j] - pts[j][e], axis=1); d[e] = np.inf; x = int(d.argmin())
        out.append(plan(p, ids[parts[j]], e, x, jobs))
    return ('seq', out)


def leaf(job):
    q, a, b, ids = job
    return ids[seams.portal_job((q, a, b))]


def flatten(pl, sols):
    return sols[pl[1]] if pl[0] == 'leaf' else np.concatenate([flatten(s, sols) for s in pl[1]])


def opening(regs, pool):
    p = np.concatenate([q for _, q in regs])
    offs = np.cumsum([0] + [len(q) for _, q in regs])
    cent = np.array([q.mean(0) for _, q in regs])
    ro = mix.lkh_cycle(cent)
    pts = [regs[k][1] for k in ro]
    if len(ro) == 1:                         # one region: a cycle = a path from city 0 to its nearest neighbour
        d = np.linalg.norm(pts[0] - pts[0][0], axis=1); d[0] = np.inf
        entry, exit_ = {0: 0}, {0: int(d.argmin())}
    else:
        entry, exit_ = portals(pts + pts[:1], list(range(len(ro))) + [0])
    jobs, plans = [], []
    for i, k in enumerate(ro):
        e, x = entry[i], exit_[i]
        if e == x:
            d = np.linalg.norm(pts[i] - pts[i][e], axis=1); d[e] = np.inf; x = int(d.argmin())
        plans.append(plan(p, offs[k] + np.arange(len(pts[i])), e, x, jobs))
    sols = pool.map(leaf, jobs)
    t = np.concatenate([flatten(pl, sols) for pl in plans])
    assert sorted(t) == list(range(len(p)))
    return p, t, len(jobs)


def scaled_map(scale, seed=11):
    """make_map with SCALE x the cities per region (denser), so big regions recurse."""
    return mix.make_map(seed, m=scale)


if __name__ == '__main__':
    scale, endgame_s = int(sys.argv[1]), int(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    regs = scaled_map(scale)
    os.makedirs(lkh_raw.WORK, exist_ok=True)
    t0 = time.time()
    with mp.Pool(workers) as pool:
        p, t, nleaf = opening(regs, pool)
    s_open = time.time() - t0
    rec = {'n': len(p), 'leaves': nleaf, 'open_s': round(s_open, 1), 'open_len': round(mix.length(p, t), 4)}
    print(json.dumps(rec), flush=True)
    f = os.path.join(lkh_raw.WORK, f'rec-{len(p)}.tour'); lkh_raw.write_tour(f, t)
    t1 = time.time()
    o = lkh_raw.solve(p, INITIAL_TOUR_FILE=f, RUNS=1, TIME_LIMIT=endgame_s, SEED=1, CANDIDATE_SET_TYPE='POPMUSIC', MAX_CANDIDATES=5)
    rec.update({'ours_s': round(time.time() - t0, 1), 'ours_len': round(mix.length(p, o), 4)})
    print(json.dumps(rec), flush=True)
    budget = rec['ours_s']                   # plain LKH gets the same wall-clock (its preprocessing counts)
    t2 = time.time()
    o2 = lkh_raw.solve(p, RUNS=1, TIME_LIMIT=max(1, int(budget - 0.3 * budget)), SEED=1, CANDIDATE_SET_TYPE='POPMUSIC', MAX_CANDIDATES=5)
    rec.update({'lkh_s': round(time.time() - t2, 1), 'lkh_len': round(mix.length(p, o2), 4)})
    rec['ours_vs_lkh_pct'] = round(100 * (rec['ours_len'] / rec['lkh_len'] - 1), 3)
    print(json.dumps(rec), flush=True)
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rec.jsonl'), 'a').write(json.dumps(rec) + '\n')
