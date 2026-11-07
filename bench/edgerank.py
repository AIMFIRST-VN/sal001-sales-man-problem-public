"""Stage 0 of the learned edge ranker (Stockfish/NNUE route: candidates for LKH; AlphaGo route: MCTS
prior), on simple graphs first. Which candidate edges does an optimal tour use, and does a small net
rank them better than nearest-neighbour rank or LKH's alpha-nearness?

Instances: uniform, clustered and real-city windows (world.npy, local km plane), n = 200..1000; label
= LKH's tour (RUNS=1, practically optimal at this size). Candidates: the K nearest of each node.
Metric: recall@k = share of tour edges kept when each node keeps its k best candidates (LKH uses 5).

usage: edgerank.py gen NINST N        (work/edgerank/<kind>-<i>.npz, 8 LKH at a time)
       edgerank.py train               (train on 80%, report recall@k on the rest vs NN rank and alpha)"""
import glob, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
import lkh_raw
from world_windows import W

HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(lkh_raw.WORK, 'edgerank')
K = 10
ALPHA = os.environ.get('ALPHA') == '1'     # add LKH alpha ranks/values as inputs (NeuroLKH-style)


def instance(kind, n, rng, ll=None):
    if kind == 'uniform':
        return rng.random((n, 2)) * 1e6
    if kind == 'cluster':
        c = rng.random((max(3, n // 60), 2)) * 1e6
        return c[rng.integers(len(c), size=n)] + rng.normal(0, 2e4, (n, 2))
    while True:                                   # real cities: a window holding ~n of them
        a = ll[rng.integers(len(ll))]; r = 0.05
        while True:
            m = (np.abs(ll[:, 0] - a[0]) < r) & (np.abs(ll[:, 1] - a[1]) < r / max(np.cos(np.radians(a[0])), 0.2))
            if m.sum() >= n or r > 3:
                break
            r *= 1.3
        if m.sum() >= n:
            q = ll[m][rng.choice(m.sum(), n, replace=False)]
            return np.c_[q[:, 1] * np.cos(np.radians(a[0])), q[:, 0]] * 111_320.0   # metres


def read_cand(path, n, alpha=False):
    """LKH CANDIDATE_FILE -> list of alpha-ranked neighbour arrays (and their alpha values)."""
    t = open(path).read().split(); i = 1; out = [None] * n; al = [None] * n
    for _ in range(n):
        v, cnt = int(t[i]) - 1, int(t[i + 2]); i += 3
        out[v] = np.array([int(t[i + 2 * j]) - 1 for j in range(cnt)])
        al[v] = np.array([float(t[i + 2 * j + 1]) for j in range(cnt)]); i += 2 * cnt
    return (out, al) if alpha else out


def alpha_feats(cand, al, nb, d1):
    """Per (i, j in i's K nearest): alpha rank of j for i and of i for j (C = absent), alpha / d1_i."""
    n = len(nb); C = 5
    ra = [{int(j): (r, a) for r, (j, a) in enumerate(zip(cand[i], al[i]))} for i in range(n)]
    out = np.zeros((n, K, 4), np.float32)
    for i in range(n):
        for r, j in enumerate(nb[i]):
            j = int(j); x, y = ra[i].get(j), ra[j].get(i)
            out[i, r] = [(x[0] if x else C) / C, (y[0] if y else C) / C, float(x is not None or y is not None),
                         np.log1p(min(x[1] if x else 1e9, y[1] if y else 1e9) / d1[i])]
    return out


def gen(ninst, n):
    os.makedirs(D, exist_ok=True)
    ll = np.load(os.path.join(W, 'world.npy'))
    rng = np.random.default_rng(int(time.time()))
    for b in range(0, ninst, 8):
        batch = []
        for j in range(8):
            kind = ['uniform', 'cluster', 'real'][(b + j) % 3]
            p = instance(kind, n, rng, ll); tag = f'{kind}-{n}-{b + j}-{rng.integers(1e9)}'
            batch.append((tag, p))
        pars = [dict(RUNS=1, SEED=1, CANDIDATE_FILE=os.path.join(D, tag + '.cand')) for tag, _ in batch]
        tours = _solve_batch(batch, pars)
        for (tag, p), t, par in zip(batch, tours, pars):
            np.savez(os.path.join(D, tag + '.npz'), p=p, tour=t)
        print(b + 8, 'instances', flush=True)


def _solve_batch(batch, pars):
    import multiprocessing as mp
    ctx = mp.get_context('spawn'); jobs = []
    for (tag, p), par in zip(batch, pars):
        q = ctx.Queue(); pr = ctx.Process(target=lkh_raw._run, args=(*lkh_raw._texts(p, 1.0, 'EUC_2D', par), q))
        pr.start(); jobs.append((pr, q))
    out = []
    for pr, q in jobs:
        o = q.get(); pr.join(); out.append(o)
    return out


def features(p):
    """Per node i, its K nearest j: features of edge (i, j), shape (n, K, F); plus the neighbour ids."""
    tr = cKDTree(p); d, nb = tr.query(p, K + 1); d, nb = d[:, 1:], nb[:, 1:]
    n = len(p); rank_in = np.full((n, K), K, float)           # rank of i in j's list (K = not there)
    pos = {(int(j), int(i)): r for i in range(n) for r, j in enumerate(nb[i])}
    for i in range(n):
        for r, j in enumerate(nb[i]):
            rank_in[i, r] = pos.get((int(i), int(j)), K)
    d1 = d[:, :1]; dj1 = d[nb, 0]; med = np.median(d[:, 0])
    # angle of j around i relative to i's nearest neighbour (sparse directions matter in a tour)
    v = p[nb] - p[:, None]; ang = np.arctan2(v[..., 1], v[..., 0]); rel = np.abs(np.angle(np.exp(1j * (ang - ang[:, :1]))))
    F = np.stack([d / d1, d / dj1, d / d.mean(1, keepdims=True), np.log(d / med),
                  np.broadcast_to(np.arange(K), (n, K)) / K, rank_in / K, (rank_in < K).astype(float), rel / np.pi], -1)
    return F.astype(np.float32), nb


def labels(nb, tour):
    n = len(tour); e = set()
    for a, b in zip(tour, np.roll(tour, -1)):
        e.add((int(a), int(b))); e.add((int(b), int(a)))
    return np.array([[(i, int(j)) in e for j in nb[i]] for i in range(n)], np.float32)


def recall(score, nb, tour, ks=(2, 3, 4, 5)):
    """Share of tour edges (i, j) found in i's top-k OR j's top-k (LKH candidate sets are symmetrised)."""
    order = np.argsort(-score, 1); out = {}
    for k in ks:
        keep = set()
        for i in range(len(nb)):
            for j in nb[i][order[i, :k]]:
                keep.add((min(i, int(j)), max(i, int(j))))
        te = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in zip(tour, np.roll(tour, -1))]
        out[k] = np.mean([x in keep for x in te])
    return out


def alpha_recall(cand, tour, ks=(2, 3, 4, 5)):
    out = {}
    te = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in zip(tour, np.roll(tour, -1))]
    for k in ks:
        keep = {(min(i, int(j)), max(i, int(j))) for i in range(len(cand)) for j in cand[i][:k]}
        out[k] = np.mean([x in keep for x in te])
    return out


def pool(p, cand):
    """Candidate pool per node: its K nearest, then alpha's candidates not among them; padded to M (mask)."""
    tr = cKDTree(p); _, nn = tr.query(p, K + 1); nn = nn[:, 1:]; n = len(p); M = K + 5
    nb = np.zeros((n, M), np.int64); mask = np.zeros((n, M), bool)
    for i in range(n):
        lst = list(map(int, nn[i])) + [int(j) for j in cand[i] if int(j) not in set(nn[i].tolist())]
        lst = lst[:M]; nb[i, :len(lst)] = lst; nb[i, len(lst):] = lst[0]; mask[i, :len(lst)] = True
    return nb, mask, nn


def pool_feats(p, nb, mask, nn, cand, al):
    n, M = nb.shape; C = 5
    d = np.linalg.norm(p[nb] - p[:, None], axis=-1); d1 = np.linalg.norm(p[nn[:, 0]] - p, axis=-1)[:, None]
    nnr = [{int(j): r for r, j in enumerate(nn[i])} for i in range(n)]
    ra = [{int(j): (r, a) for r, (j, a) in enumerate(zip(cand[i], al[i]))} for i in range(n)]
    med = np.median(d1); F = np.zeros((n, M, 12), np.float32)
    v = p[nb] - p[:, None]; ang = np.arctan2(v[..., 1], v[..., 0])
    rel = np.abs(np.angle(np.exp(1j * (ang - ang[:, :1])))) / np.pi
    for i in range(n):
        for r in range(M):
            j = int(nb[i, r]); x, y = ra[i].get(j), ra[j].get(i)
            F[i, r] = [d[i, r] / d1[i, 0], d[i, r] / d1[j, 0], np.log(d[i, r] / med),
                       nnr[i].get(j, K) / K, nnr[j].get(i, K) / K, float(i in nnr[j]),
                       (x[0] if x else C) / C, (y[0] if y else C) / C, float(x is not None or y is not None),
                       np.log1p(min(x[1] if x else 1e9, y[1] if y else 1e9) / d1[i, 0]), rel[i, r], 0]
    F[..., 11] = (F[..., 9] - (F[..., 9] * mask).sum(1, keepdims=True) / mask.sum(1, keepdims=True))  # alpha vs node mean
    ctx = (F * mask[..., None]).sum(1, keepdims=True) / mask.sum(1)[:, None, None]                   # DeepSets node context
    return np.concatenate([F, np.broadcast_to(ctx, F.shape)], -1).astype(np.float32)


def train():
    import torch
    fs = sorted(glob.glob(os.path.join(D, '*.npz'))); rng = np.random.default_rng(0); rng.shuffle(fs)
    cut = int(0.8 * len(fs)); data = []
    for f in fs:
        z = np.load(f); p = z['p']; c, a = read_cand(f[:-4] + '.cand', len(p), True)
        nb, mask, nn = pool(p, c); F = pool_feats(p, nb, mask, nn, c, a)
        data.append((f, F, nb, mask, labels(nb, z['tour']) * mask, z['tour'], c, nn))
    X = torch.tensor(np.concatenate([x[1][x[3]] for x in data[:cut]]))
    Y = torch.tensor(np.concatenate([x[4][x[3]] for x in data[:cut]]))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; H = 128
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], H), torch.nn.ReLU(), torch.nn.Linear(H, H), torch.nn.ReLU(),
                              torch.nn.Linear(H, H), torch.nn.ReLU(), torch.nn.Linear(H, 1)).to(dev)
    EP = 60; opt = torch.optim.Adam(net.parameters(), 3e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP)
    X, Y = X.to(dev), Y.to(dev)
    for ep in range(EP):
        perm = torch.randperm(len(X), device=dev)
        for s in range(0, len(X), 8192):
            ix = perm[s:s + 8192]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X[ix]).squeeze(1), Y[ix])
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    print(f'train {cut} inst, {len(X)} edges, loss {loss.item():.4f}')
    res = {}
    for f, F, nb, mask, _, tour, c, nn in data[cut:]:
        kind = os.path.basename(f).split('-')[0]
        with torch.no_grad():
            s = net(torch.tensor(F).to(dev)).squeeze(-1).cpu().numpy()
        s[~mask] = -1e9
        nnscore = np.where(np.arange(nb.shape[1])[None] < K, -np.arange(nb.shape[1])[None], -1e9).repeat(len(nb), 0)
        r = {'nn': recall(nnscore.astype(float), nb, tour), 'alpha': alpha_recall(c, tour), 'net': recall(s, nb, tour)}
        res.setdefault(kind, []).append(r)
    for kind, rs in res.items():
        for m in ('nn', 'alpha', 'net'):
            v = [r[m] for r in rs]
            print(f'{kind:8s} {m:6s}', ' '.join(f'@{k}: {100 * (1 - np.mean([x[k] for x in v])):.3f}% missed' for k in v[0]))
    torch.save(net.state_dict(), os.path.join(D, 'net.pt'))


if __name__ == '__main__':
    if sys.argv[1] == 'gen':
        gen(int(sys.argv[2]), int(sys.argv[3]))
    else:
        train()
