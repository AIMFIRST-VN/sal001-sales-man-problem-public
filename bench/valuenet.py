"""T13 prototype value net: predict the remaining gain of a window of the current tour (how much shorter
the optimal tour is on the window's internal edges) from features of the current tour, chiefly the
stage-2 edge net's doubt about the tour's edges. Current tour = LKH after ONE trial (pi + alpha
candidates reused, no ascent); optimal = the label tour of the generated instance.

usage: valuenet.py tours [SHARD i/m]   (VM: work/vn/<tag>.cur.npy for generated n >= 2000)
       valuenet.py fit [NET]           (laptop: windows of 200 cities, ridge + small MLP, held-out instances)"""
import glob, os, sys
import numpy as np
from scipy.spatial import cKDTree
import gnnrank as g
import lkh_raw

DV = os.path.join(g.WK, 'vn'); WIN = 200


def gen_files():
    return sorted(f for f in glob.glob(os.path.join(g.DG, '*.npz')) if int(os.path.basename(f).split('-')[1]) >= 2000
                  and os.path.exists(g.a16_path('gen', f) + '.a16'))


def tours(shard):
    os.makedirs(DV, exist_ok=True); i, m = shard
    for f in gen_files()[i::m]:
        tag = os.path.basename(f)[:-4]; o = os.path.join(DV, tag + '.cur.npy')
        if os.path.exists(o):
            continue
        a = g.a16_path('gen', f); p = np.load(f)['p']
        t = lkh_raw.solve(p, 1.0, 'EUC_2D', RUNS=1, MAX_TRIALS=1, SEED=1, PI_FILE=a + '.pi', CANDIDATE_FILE=a + '.a16',
                          MAX_CANDIDATES=5)
        np.save(o, t); print(tag, flush=True)


def edge_len(p, t):
    return np.linalg.norm(p[t] - p[np.roll(t, -1)], axis=1)


def windows(f, sc, rng):
    """Per window (200 nearest cities of a random centre): features of the current tour, target gain."""
    z = np.load(f); p, opt = z['p'], z['tour']; tag = os.path.basename(f)[:-4]
    cur = np.load(os.path.join(DV, tag + '.cur.npy')); it = g.item('gen', f); nb, mask = it['nb'], it['mask']; n = len(p)
    med = np.median(cKDTree(p).query(p, 2)[0][:, 1])
    s = np.where(mask, sc, -np.inf); rank = np.argsort(np.argsort(-s, 1), 1)          # rank of each slot at its city
    al = g.alpha_list(it['alpha'])
    a, b = cur, np.roll(cur, -1)
    def slot(i, j):                                           # slot of j in i's pool, -1 if absent
        hit = (nb[i] == j[:, None]) & mask[i]; return np.where(hit.any(1), hit.argmax(1), -1)
    sab, sba = slot(a, b), slot(b, a)
    lg = np.maximum(np.where(sab >= 0, s[a, np.maximum(sab, 0)], -30), np.where(sba >= 0, s[b, np.maximum(sba, 0)], -30))
    rk = np.minimum(np.where(sab >= 0, rank[a, np.maximum(sab, 0)], 99), np.where(sba >= 0, rank[b, np.maximum(sba, 0)], 99))
    inal = np.array([bb in al[aa][:5] or aa in al[bb][:5] for aa, bb in zip(a, b)])
    doubt = 1 / (1 + np.exp(np.clip(lg, -30, 30)))           # 1 - P(edge optimal)
    lc, lo = edge_len(p, cur), edge_len(p, opt)
    def per_city(t, x):                                     # half of each incident edge's value, per city
        o = np.zeros(n); o[t] = 0.5 * (x + np.roll(x, 1)); return o
    hc, ho = per_city(cur, lc), per_city(opt, lo)
    dc, nt3, nt5, na = per_city(cur, doubt), per_city(cur, (rk >= 3) * 1.0), per_city(cur, (rk >= 5) * 1.0), per_city(cur, (~inal) * 1.0)
    _, near = cKDTree(p).query(p[rng.choice(n, max(4, n // WIN), replace=False)], WIN)
    X, Y = [], []
    for w in near:
        Y.append((hc[w].sum() - ho[w].sum()) / (med * WIN))
        X.append([dc[w].mean(), (dc[w] > 0.25).mean(), nt3[w].mean(), nt5[w].mean(), na[w].mean(), hc[w].mean() / med,
                  np.linalg.norm(p[w] - p[w].mean(0), axis=1).mean() / (med * np.sqrt(WIN))])
    return np.array(X), np.array(Y)


def fit(net='gnn.pt'):
    import torch
    fs = [f for f in gen_files() if os.path.exists(os.path.join(DV, os.path.basename(f)[:-4] + '.cur.npy'))]
    rng = np.random.default_rng(0); rng.shuffle(fs); net_ = g.load_net(net); data = []
    for f in fs:
        data.append(windows(f, g.score(net_, g.item('gen', f), 'cuda'), rng))
    cut = int(0.75 * len(data)); Xtr, Ytr = map(np.concatenate, zip(*data[:cut])); Xte, Yte = map(np.concatenate, zip(*data[cut:]))
    names = ['mean net doubt', 'share doubt>0.25', 'share not net top-3', 'share not net top-5', 'share not alpha-5', 'mean len/med', 'window spread']
    spear = lambda u, v: np.corrcoef(np.argsort(np.argsort(u)), np.argsort(np.argsort(v)))[0, 1]
    print(f'{len(fs)} instances ({cut} train), {len(Ytr)} / {len(Yte)} windows; target (gain / (median NN distance x {WIN})) '
          f'mean {Yte.mean():.4f}, sd {Yte.std():.4f}, share > 0: {(Yte > 1e-9).mean():.2f}')
    for i, nm in enumerate(names):
        print(f'  single feature {nm:22s} spearman {spear(Xte[:, i], Yte):+.3f}')
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; A = np.c_[(Xtr - mu) / sd, np.ones(len(Xtr))]
    w = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ Ytr); pr = np.c_[(Xte - mu) / sd, np.ones(len(Xte))] @ w
    print(f'  ridge: R2 {1 - ((pr - Yte) ** 2).mean() / Yte.var():.3f}, spearman {spear(pr, Yte):+.3f}')
    m = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
    opt = torch.optim.Adam(m.parameters(), 3e-3); xt, yt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32), torch.tensor(Ytr, dtype=torch.float32)
    for _ in range(2000):
        loss = ((m(xt).squeeze(1) - yt) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pm = m(torch.tensor((Xte - mu) / sd, dtype=torch.float32)).squeeze(1).numpy()
    print(f'  MLP:   R2 {1 - ((pm - Yte) ** 2).mean() / Yte.var():.3f}, spearman {spear(pm, Yte):+.3f}')
    top = np.argsort(-pm)[:len(pm) // 10]
    print(f'  top-10% windows by MLP hold {Yte[top].sum() / Yte[Yte > 0].sum():.1%} of the positive gain (random: 10%)')


if __name__ == '__main__':
    if sys.argv[1] == 'tours':
        tours([int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '0/1').split('/')])
    else:
        fit(*sys.argv[2:])
