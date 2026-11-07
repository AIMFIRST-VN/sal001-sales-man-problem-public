"""Stage 2 of the learned edge ranker: a sparse graph network (NeuroLKH-style residual gated GCN,
re-implemented here: the NeuroLKH repo carries no licence) on the candidate graph of each city =
its 16 nearest + LKH's alpha candidates, with the stage-1 edge features (edgerank.py) as inputs.
Output: a score per candidate edge; top-k per city -> LKH CANDIDATE_FILE.

Data: generated instances (uniform / cluster / real-city windows, n up to 5000, label = LKH tour) plus
the national TSPs with proven tours (tsp-data/national); HOLD national instances are never trained on.

usage: gnnrank.py prep NAME...          (national: work/nat/NAME.pi + .cand = alpha candidates)
       gnnrank.py gen NINST N...          (work/gr/<kind>-<n>-<i>.npz + .cand, 2 LKH at a time)
       gnnrank.py train [EPOCHS]          (work/gr/gnn.pt; prints missed tour edges @k vs alpha)
       gnnrank.py eval                    (held-out national instances: missed optimal edges @k)
       gnnrank.py cand NAME K OUT         (net top-K candidate file for LKH)"""
import glob, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
import lkh_raw
from edgerank import instance, read_cand, _solve_batch
from world_windows import W

NAT = os.environ.get('NAT', 'data/national'); WK = lkh_raw.WORK
DN, DG = os.path.join(WK, 'nat'), os.path.join(WK, 'gr')
OLD = os.environ.get('OLD', 'work/edgerank')          # stage-1 instances (n = 300..1000)
HOLD = ['vm22775', 'sw24978', 'it16862', 'mo14185', 'fi10639', 'ar9152', 'ca4663']
OPEN = ['bm33708', 'ch71009']                                   # tours not proven optimal
LIST = os.environ.get('LIST') == '1'
K, C, CP, CA = 16, 5, 8, 16       # nearest neighbours, LKH's alpha candidates, alpha ones in the pool, alpha ones read


def load_tsp(name):
    t = open(os.path.join(NAT, name + '.tsp')).read().split('NODE_COORD_SECTION')[1].split()
    return np.array([x for x in t if x != 'EOF'], float).reshape(-1, 3)[:, 1:]


def load_tour(name):
    t = open(os.path.join(NAT, name + '.tour')).read().split('TOUR_SECTION')[1].split()
    t = [int(x) for x in t[:t.index('-1')]] if '-1' in t else [int(x) for x in t if x.lstrip('-').isdigit()]
    return np.array(t) - 1


def prep(name):
    """One LKH ascent per national instance: penalties (PI_FILE) + alpha candidates (CANDIDATE_FILE)."""
    os.makedirs(DN, exist_ok=True); t0 = time.time()
    lkh_raw.solve(load_tsp(name), 1.0, 'EUC_2D', RUNS=1, MAX_TRIALS=0, SEED=1,
                  PI_FILE=os.path.join(DN, name + '.pi'), CANDIDATE_FILE=os.path.join(DN, name + '.cand'))
    print(name, f'{time.time() - t0:.0f} s', flush=True)


def a16_path(src, name):
    tag = name if src == 'nat' else os.path.basename(name)[:-4]
    return os.path.join(DN if src == 'nat' else os.path.join(DG, 'a16'), tag)


def alpha16(jobs):
    """Alpha values of each city's 16 alpha-nearest (no EXCESS cut) -> <tag>.a16; pi reused (nat) or computed."""
    os.makedirs(os.path.join(DG, 'a16'), exist_ok=True)
    todo = [(s, x) for s, x in jobs if not os.path.exists(a16_path(s, x) + '.a16')]
    for b in range(0, len(todo), 2):
        batch, pars = [], []
        for src, x in todo[b:b + 2]:
            p = load_tsp(x) if src == 'nat' else np.load(x)['p']; o = a16_path(src, x)
            batch.append((x, p)); pars.append(dict(RUNS=1, MAX_TRIALS=0, SEED=1, MAX_CANDIDATES=16, EXCESS=1e9,
                                                   PI_FILE=o + '.pi', CANDIDATE_FILE=o + '.a16'))
        _solve_batch(batch, pars); print('a16', b + len(batch), '/', len(todo), flush=True)


def gen(ninst, n):
    os.makedirs(DG, exist_ok=True)
    ll = np.load(os.path.join(W, 'world.npy')); rng = np.random.default_rng([int(time.time() * 1000) % 2**32, os.getpid()])
    for b in range(0, ninst, 2):
        batch = []
        for j in range(2):
            kind = ['uniform', 'cluster', 'real'][(b // 2 + j) % 3]
            batch.append((f'{kind}-{n}-{b + j}-{rng.integers(1e9)}', instance(kind, n, rng, ll)))
        pars = [dict(RUNS=1, SEED=1, CANDIDATE_FILE=os.path.join(DG, tag + '.cand')) for tag, _ in batch]
        tours = _solve_batch(batch, pars)
        for (tag, p), t in zip(batch, tours):
            np.savez(os.path.join(DG, tag + '.npz'), p=p, tour=t)
        print(n, b + 2, 'instances', flush=True)


def _look(keys, vals, q, default):
    """vals at q in sorted keys, default where absent."""
    i = np.minimum(np.searchsorted(keys, q), len(keys) - 1); hit = keys[i] == q
    return np.where(hit, vals[i], default), hit


def greedy(n, a, b, key):
    """Greedy-edge fragment set on pool edges (a, b) taken in key order: degree <= 2, no cycle. Bool per edge."""
    par = np.arange(n); deg = np.zeros(n, int); take = np.zeros(len(a), bool)

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for e in np.argsort(key, kind='stable'):
        i, j = a[e], b[e]
        if deg[i] < 2 and deg[j] < 2:
            ri, rj = find(i), find(j)
            if ri != rj:
                par[ri] = rj; deg[i] += 1; deg[j] += 1; take[e] = True
    return take


def graph(p, cand, al):
    """Candidate graph: per city its K nearest, then its first CP alpha candidates not among them (M = K + CP slots).
    cand/al: each city's CA alpha-nearest and their alpha values (a16 file). Returns nb (n, M), mask,
    inv (flat index of the reverse edge j->i, -1 if absent), edge feats (n, M, 15), node feats (n, 18)."""
    n = len(p); M = K + CP; ar = np.arange(n); cnt = np.array([len(c) for c in cand])
    dn, nn = cKDTree(p).query(p, K + 1)
    o = np.argsort(nn == ar[:, None], 1, kind='stable')[:, :K]                  # drop self (duplicates exist)
    nn, dn = np.take_along_axis(nn, o, 1), np.take_along_axis(dn, o, 1)
    ci = np.repeat(ar, cnt); cj = np.concatenate(cand).astype(np.int64)
    rk = np.concatenate([np.arange(c) for c in cnt]); av = np.concatenate(al).astype(float)
    nkey = (ar[:, None] * n + nn).ravel(); oo = np.argsort(nkey); nkey, nrank = nkey[oo], np.tile(np.arange(K), n)[oo]
    _, inn = _look(nkey, nrank, ci * n + cj, 0)
    ex = ~inn & (rk < CP); cs = np.cumsum(ex) - ex; slot = K + cs - np.repeat(cs[np.r_[0, np.cumsum(cnt)[:-1]]], cnt)
    nb = np.zeros((n, M), np.int64); nb[:, :K] = nn; mask = np.zeros((n, M), bool); mask[:, :K] = True
    nb[ci[ex], slot[ex]] = cj[ex]; mask[ci[ex], slot[ex]] = True
    nb = np.where(mask, nb, nn[:, :1]); I = np.broadcast_to(ar[:, None], (n, M)); J = nb
    pos = np.where(dn > 0, dn, np.inf).min(1)                  # nearest DISTINCT neighbour (national data has duplicates)
    med = np.median(pos[np.isfinite(pos)]); d1 = np.where(np.isfinite(pos), pos, med); eps = 1e-3 * med
    d = np.maximum(np.linalg.norm(p[J] - p[I], axis=-1), eps); dK = np.maximum(dn[:, -1], eps)
    akey = ci * n + cj; oa = np.argsort(akey); akey, ark, aav = akey[oa], rk[oa], av[oa]
    rij, _ = _look(nkey, nrank, I * n + J, K); rji, hji = _look(nkey, nrank, J * n + I, K)
    aij, gij = _look(akey, ark, I * n + J, CA); aji, gji = _look(akey, ark, J * n + I, CA)
    vij, _ = _look(akey, aav, I * n + J, np.inf); vji, _ = _look(akey, aav, J * n + I, np.inf)
    u = 100 * d1                                                  # LKH alpha is in units of 1/100 (PRECISION)
    amax = np.array([a.max() if len(a) else 0 for a in al], float); a5 = np.array([a[min(C, len(a)) - 1] if len(a) else 0 for a in al], float)
    has = gij | gji; amin = np.where(has, np.minimum(vij, vji), 1.5 * amax[:, None] + u[:, None])   # absent: beyond the 16th
    alf = np.log1p(amin / u[:, None])
    v = p[J] - p[I]; ang = np.arctan2(v[..., 1], v[..., 0])
    rel = np.abs(np.angle(np.exp(1j * (ang - ang[:, :1])))) / np.pi
    ue = mask & (I < J) | mask & ~_look(np.sort((I * n + J)[mask]), np.zeros(mask.sum()), J * n + I, 0)[1]   # each pair once
    ua, ub = I[ue], J[ue]; uk = np.minimum(ua, ub) * n + np.maximum(ua, ub)
    gd = greedy(n, ua, ub, d[ue]); ga = greedy(n, ua, ub, amin[ue] * 1e3 + d[ue] / d.max())
    gdk, gak = np.sort(uk[gd]), np.sort(uk[ga]); kk = np.minimum(I, J) * n + np.maximum(I, J)
    F = np.stack([np.isin(kk, gdk), np.isin(kk, gak),
                  d / d1[:, None], d / d1[J], np.log(d / med), rij / K, rji / K, hji.astype(float),
                  aij / CA, aji / CA, has.astype(float), alf, rel, alf - (alf * mask).sum(1, keepdims=True) / mask.sum(1, keepdims=True),
                  (aij < C).astype(float), (aji < C).astype(float), np.log1p(amin / (a5[:, None] + 0.01 * u[:, None]))], -1)
    F = np.clip(np.where(mask[..., None], F, 0), -60, 60)
    ctx = (F * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
    X = np.clip(np.c_[ctx, np.log(d1 / med), np.log(dK / med), mask.sum(1) / M], -60, 60)
    ekey = (I * n + J)[mask]; fl = np.flatnonzero(mask.ravel()); oe = np.argsort(ekey)
    inv, _ = _look(ekey[oe], fl[oe], (J * n + I).ravel(), -1); inv = np.where(mask.ravel(), inv, -1).reshape(n, M)
    return nb, mask, inv, F.astype(np.float16), X.astype(np.float32)


def tour_keys(tour):
    a, b = tour, np.roll(tour, -1); return np.minimum(a, b) * len(tour) + np.maximum(a, b)


def edge_labels(nb, tour):
    n = len(nb); I = np.arange(n)[:, None]; k = np.minimum(I, nb) * n + np.maximum(I, nb)
    return np.isin(k, tour_keys(tour))


def missed(keep_i, keep_j, tour):
    """Share (%) of tour edges not among the kept (i, j) pairs (either direction counts)."""
    n = len(tour); kk = np.unique(np.minimum(keep_i, keep_j) * n + np.maximum(keep_i, keep_j))
    return 100 * (1 - np.isin(tour_keys(tour), kk).mean())


def missed_net(score, nb, mask, tour, k):
    s = np.where(mask, score, -np.inf); top = np.argsort(-s, 1, kind='stable')[:, :k]
    ok = np.take_along_axis(mask, top, 1); I = np.broadcast_to(np.arange(len(nb))[:, None], top.shape)
    return missed(I[ok], np.take_along_axis(nb, top, 1)[ok], tour)


def missed_alpha(cand, tour, k):
    ci = np.concatenate([np.full(min(k, len(c)), i) for i, c in enumerate(cand)])
    return missed(ci, np.concatenate([c[:k] for c in cand]).astype(np.int64), tour)


def allocate(n, a, b, s, k):
    """Union-aware candidate lists: undirected pairs (a, b) by score s, best first, each placed in ONE
    endpoint's list (the one with more free slots) while either has fewer than k. Returns lists."""
    key = np.minimum(a, b) * n + np.maximum(a, b); o = np.lexsort((-s, key)); key, a, b, s = key[o], a[o], b[o], s[o]
    f = np.r_[True, key[1:] != key[:-1]]; a, b, s = a[f], b[f], s[f]          # best score per pair
    free = np.full(n, k); out = [[] for _ in range(n)]
    for e in np.argsort(-s, kind='stable'):
        i, j = int(a[e]), int(b[e])
        if free[i] or free[j]:
            if free[j] > free[i]:
                i, j = j, i
            out[i].append(j); free[i] -= 1
    return out


def lists_missed(lists, tour):
    ci = np.concatenate([np.full(len(l), i) for i, l in enumerate(lists)]); cj = np.concatenate([np.array(l, int) for l in lists])
    return missed(ci, cj, tour)


def alloc_net(score, nb, mask, k):
    n, M = nb.shape; I = np.broadcast_to(np.arange(n)[:, None], (n, M))
    return allocate(n, I[mask], nb[mask], score[mask], k)


def alloc_alpha(cand, al, d, k):
    """Alpha's own pairs (16 per city), smallest alpha first (ties: shorter edge)."""
    n = len(cand); a = np.repeat(np.arange(n), [len(c) for c in cand]); b = np.concatenate(cand).astype(np.int64)
    v = np.concatenate(al).astype(float); return allocate(n, a, b, -(v + d(a, b) * 1e-6), k)


def item(src, name):
    """Cached graph of one instance: national NAME or a generated npz path."""
    os.makedirs(os.path.join(DG, 'feat4'), exist_ok=True)
    tag = name if src == 'nat' else os.path.basename(name)[:-4]; cf = os.path.join(DG, 'feat4', tag + '.npz')
    if os.path.exists(cf):
        z = np.load(cf); return {k: z[k] for k in z.files} | {'tag': tag}
    if src == 'nat':
        p, tour = load_tsp(name), load_tour(name)
    else:
        z = np.load(name); p, tour = z['p'], z['tour']
    cand, al = read_cand(a16_path(src, name) + '.a16', len(p), True)
    nb, mask, inv, F, X = graph(p, cand, al)
    ac = np.full((len(p), C), -1); [ac.__setitem__((i, slice(0, len(c))), c[:C]) for i, c in enumerate(cand)]
    d = dict(nb=nb.astype(np.int32), mask=mask, inv=inv.astype(np.int32), F=F, X=X, tour=tour, alpha=ac, y=edge_labels(nb, tour) & mask)
    np.savez(cf, **d); return d | {'tag': tag}


def alpha_list(ac):
    return [r[r >= 0] for r in ac]


def make_net(fe, fx, H=64, L=8):
    import torch, torch.utils.checkpoint
    nn_ = torch.nn

    class Layer(nn_.Module):
        """Residual gated sparse GCN layer (NeuroLKH SGN / Joshi et al. style): attention over a city's
        candidate edges updates the city; city pair + reverse edge update the edge."""
        def __init__(s):
            super().__init__()
            s.U, s.V, s.G, s.A, s.B, s.D, s.R = [nn_.Linear(H, H) for _ in range(7)]
            for i, m in enumerate([s.U, s.V, s.G, s.A, s.B, s.D, s.R]):
                s.add_module('l%d' % i, m)
            s.nx, s.ne = nn_.LayerNorm(H), nn_.LayerNorm(H); s.rev0 = nn_.Parameter(torch.zeros(H))

        def forward(s, x, e, nb, mask, inv):
            at = lambda t: t.index_select(0, nb.view(-1)).view(*nb.shape, H)     # index_select: fast backward
            g = s.G(e).masked_fill(~mask[..., None], -1e4).softmax(1)
            x = x + torch.relu(s.nx(s.U(x) + (g * at(s.V(x))).sum(1)))
            r = torch.cat([s.R(e).reshape(-1, H), s.rev0[None].to(e.dtype)]).index_select(0, inv.view(-1)).view(e.shape)
            e = e + torch.relu(s.ne(s.A(e) + s.B(x)[:, None] + at(s.D(x)) + r))
            return x, e

    class Net(nn_.Module):
        def __init__(s):
            super().__init__()
            s.ein = nn_.Sequential(nn_.Linear(fe, H), nn_.ReLU(), nn_.Linear(H, H))
            s.xin = nn_.Sequential(nn_.Linear(fx, H), nn_.ReLU(), nn_.Linear(H, H))
            s.layers = nn_.ModuleList([Layer() for _ in range(L)])
            s.out = nn_.Sequential(nn_.Linear(H, H), nn_.ReLU(), nn_.Linear(H, 1))

        def forward(s, F, X, nb, mask, inv):
            """inv: flat reverse-edge index, len(nb) * M = placeholder."""
            e, x = s.ein(F), s.xin(X)
            for l in s.layers:
                x, e = (torch.utils.checkpoint.checkpoint(l, x, e, nb, mask, inv, use_reentrant=False)
                        if s.training else l(x, e, nb, mask, inv))
            return s.out(e).squeeze(-1)
    return Net()


def to_dev(items, dev):
    """Concatenate graphs into one (node ids offset); returns tensors for the net."""
    import torch
    off = 0; nbs, invs = [], []; M = K + C; tot = sum(len(it['nb']) for it in items)
    for it in items:
        n = len(it['nb']); nbs.append(it['nb'].astype(np.int64) + off)
        invs.append(np.where(it['inv'] >= 0, it['inv'].astype(np.int64) + off * M, tot * M)); off += n
    cat = lambda k, t: torch.tensor(np.concatenate([it[k] for it in items])).to(dev, t)
    return (cat('F', torch.float32), cat('X', torch.float32), torch.tensor(np.concatenate(nbs)).to(dev),
            cat('mask', torch.bool), torch.tensor(np.concatenate(invs)).to(dev), cat('y', torch.float32))


def score(net, it, dev):
    import torch
    net.eval()
    with torch.no_grad():
        F, X, nb, mask, inv, _ = to_dev([it], dev)
        with torch.autocast('cuda', torch.float16):
            return net(F, X, nb, mask, inv).float().cpu().numpy()


def report(net, items, dev, ks=(3, 4, 5), by=lambda t: t.split('-')[0]):
    res = {}
    for it in items:
        s = score(net, it, dev); al = alpha_list(it['alpha']); g = by(it['tag'])
        res.setdefault(g, []).append([[missed_alpha(al, it['tour'], k), missed_net(s, it['nb'], it['mask'], it['tour'], k)] for k in ks])
    for g, r in sorted(res.items()):
        r = np.array(r).mean(0)
        print(f'{g:10s}', ' '.join(f'@{k}: alpha {a:.3f}% net {b:.3f}%' for k, (a, b) in zip(ks, r)), flush=True)
    return res


def evaluate(net, names, dev='cuda', ks=(3, 4, 5)):
    """Held-out national instances: missed optimal edges (%), per-city top-k and union-aware allocation."""
    rows = []
    for x in names:
        it = item('nat', x); p = load_tsp(x); sc = score(net, it, dev); t = it['tour']
        cand, al = read_cand(a16_path('nat', x) + '.a16', len(p), True); dist = lambda a, b: np.linalg.norm(p[a] - p[b], axis=1)
        r = [x, len(p)]
        for k in ks:
            r += [missed_alpha(cand, t, k), missed_net(sc, it['nb'], it['mask'], t, k),
                  lists_missed(alloc_alpha(cand, al, dist, k), t), lists_missed(alloc_net(sc, it['nb'], it['mask'], k), t)]
        rows.append(r); print(' '.join([f'{x:8s} {len(p):6d}'] + [f'@{k}: {r[2 + 4 * i]:.3f} {r[3 + 4 * i]:.3f} | {r[4 + 4 * i]:.3f} {r[5 + 4 * i]:.3f}'
                                                              for i, k in enumerate(ks)]), flush=True)
    m = np.array([r[2:] for r in rows]).mean(0)
    print('mean', ' '.join(f'@{k}: {m[4 * i]:.3f} {m[4 * i + 1]:.3f} | {m[4 * i + 2]:.3f} {m[4 * i + 3]:.3f}' for i, k in enumerate(ks)),
          '   (alpha net | alpha-alloc net-alloc, % optimal edges missed)', flush=True)
    return rows


def train(epochs=30, H=64, L=8, nodes=12000):
    import torch
    torch.manual_seed(0); dev = 'cuda'
    fs = sorted(glob.glob(os.path.join(OLD, '*.npz')) + glob.glob(os.path.join(DG, '*.npz')))
    fs = [f for f in fs if os.path.exists(a16_path('gen', f) + '.a16')]
    rng = np.random.default_rng(0); rng.shuffle(fs); cut = int(0.9 * len(fs))
    nat = [os.path.basename(f)[:-5] for f in glob.glob(os.path.join(NAT, '*.tour'))]
    nat = [x for x in nat if x not in HOLD + OPEN and os.path.exists(os.path.join(DN, x + '.a16'))]
    t0 = time.time(); tr = [item('gen', f) for f in fs[:cut]] + [item('nat', x) for x in nat] * 3
    va = [item('gen', f) for f in fs[cut:]]; ho = [item('nat', x) for x in HOLD if os.path.exists(os.path.join(DN, x + '.a16'))]
    print(f'{len(tr)} train ({sum(len(i["nb"]) for i in tr)} cities, nat {nat}), {len(va)} val, {len(ho)} held out; '
          f'features {time.time() - t0:.0f} s', flush=True)
    net = make_net(tr[0]['F'].shape[-1], tr[0]['X'].shape[-1], H, L).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    steps = []
    for ep in range(epochs):
        order = rng.permutation(len(tr)); b, nn_ = [], 0
        for i in order:
            b.append(tr[i]); nn_ += len(tr[i]['nb'])
            if nn_ >= nodes:
                steps.append(b); b, nn_ = [], 0
        if b:
            steps.append(b)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=len(steps), pct_start=0.05)
    per = len(steps) // epochs; scaler = torch.amp.GradScaler()
    for s_, b in enumerate(steps):
        net.train(); F, X, nb, mask, inv, y = to_dev(b, dev)
        with torch.autocast('cuda', torch.float16):
            out = net(F, X, nb, mask, inv).float()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out[mask], y[mask])
        if LIST:                                                   # + listwise: softmax over a city's slots (NeuroLKH)
            ls = out.masked_fill(~mask, -1e4).log_softmax(1); w = y.sum(1, keepdim=True)
            loss = loss - ((ls * y).sum(1) / w.clamp(min=1).squeeze(1))[w.squeeze(1) > 0].mean() * 0.5
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
        if (s_ + 1) % per == 0:
            print(f'epoch {(s_ + 1) // per} loss {loss.item():.4f} {time.time() - t0:.0f} s', flush=True)
            if ((s_ + 1) // per) % 10 == 0 or s_ + 1 == len(steps):
                report(net, va[:60], dev); report(net, ho, dev, by=lambda t: t)
                torch.save(dict(model=net.state_dict(), H=H, L=L, fe=tr[0]['F'].shape[-1], fx=tr[0]['X'].shape[-1]), os.path.join(DG, 'gnn.pt'))


def load_net(name='gnn.pt', dev='cuda'):
    import torch
    z = torch.load(os.path.join(DG, name), map_location=dev)
    net = make_net(z['fe'], z['fx'], z['H'], z['L']).to(dev); net.load_state_dict(z['model']); return net


def write_cand(name, k, out, mode='net', net='gnn.pt', dev='cuda'):
    """LKH CANDIDATE_FILE: mode net = the net's top-k per city (neto: same set, LKH orders it by alpha); neta / alphaa = union-aware allocation
    (allocate()) of the net's / alpha's pairs. Alpha field = rank (LKH sorts a city's list by it)."""
    it = item('nat', name); nb, mask = it['nb'], it['mask']; n = len(nb)
    if mode == 'alphaa':
        p = load_tsp(name); cand, al = read_cand(a16_path('nat', name) + '.a16', n, True)
        lists = alloc_alpha(cand, al, lambda a, b: np.linalg.norm(p[a] - p[b], axis=1), k)
    else:
        s = np.where(mask, score(load_net(net, dev), it, dev), -np.inf)
        if mode in ('net', 'neto'):
            top = np.argsort(-s, 1, kind='stable')[:, :k]
            lists = [[int(nb[i, r]) for r in top[i] if mask[i, r]] for i in range(n)]
        else:
            lists = alloc_net(s, nb, mask, k)
            for i in range(n):                                     # never leave a city without a candidate
                if not lists[i]:
                    lists[i] = [int(nb[i, np.argmax(s[i])])]
    dad = {}
    for ln in open(a16_path('nat', name) + '.a16').read().split('\n')[1:]:
        t = ln.split()
        if len(t) >= 2 and t[0] != '-1':
            dad[int(t[0])] = t[1]
    av = lambda i, j, r: r                                     # alpha field: the net's rank ...
    if mode == 'neto':                                         # ... or the true alpha (LKH then orders by alpha)
        cand, al = read_cand(a16_path('nat', name) + '.a16', n, True); A = [dict(zip(c.tolist(), a.tolist())) for c, a in zip(cand, al)]
        av = lambda i, j, r: int(A[i].get(j, A[j].get(i, (max(A[i].values()) if A[i] else 0) + 1 + r)))
    with open(out, 'w') as f:
        f.write(f'{n}\n')
        for i in range(n):
            f.write(f'{i + 1} {dad.get(i + 1, 0)} {len(lists[i])} ' + ' '.join(f'{j + 1} {av(i, j, r)}' for r, j in enumerate(lists[i])) + '\n')
        f.write('-1\nEOF\n')
    return sum(len(l) for l in lists)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'prep':
        [prep(x) for x in sys.argv[2:]]
    elif cmd == 'a16':
        alpha16([('nat', x) for x in sys.argv[2:]] if len(sys.argv) > 2 else
                [('gen', f) for f in sorted(glob.glob(os.path.join(OLD, '*.npz')) + glob.glob(os.path.join(DG, '*.npz')))]
                [int(os.environ.get('SHARD', '0/1').split('/')[0])::int(os.environ.get('SHARD', '0/1').split('/')[1])])
    elif cmd == 'gen':
        [gen(int(sys.argv[2]), int(n)) for n in sys.argv[3:]]
    elif cmd == 'train':
        train(int(sys.argv[2]) if len(sys.argv) > 2 else 30)
    elif cmd == 'eval':
        evaluate(load_net(sys.argv[2] if len(sys.argv) > 2 else 'gnn.pt'), [x for x in HOLD if os.path.exists(a16_path('nat', x) + '.a16')])
    elif cmd == 'cand':                                            # cand NAME K OUT [MODE [NET]]
        print(write_cand(sys.argv[2], int(sys.argv[3]), sys.argv[4], *sys.argv[5:]), 'candidate entries')
    elif cmd == 'feats':                                           # build the feature caches (SHARD=i/m)
        sh = [int(x) for x in os.environ.get('SHARD', '0/1').split('/')]
        fs = sorted(f for f in glob.glob(os.path.join(OLD, '*.npz')) + glob.glob(os.path.join(DG, '*.npz')) if os.path.exists(a16_path('gen', f) + '.a16'))
        [item('gen', f) for f in fs[sh[0]::sh[1]]]
        [item('nat', x) for x in sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(DN, '*.a16')))[sh[0]::sh[1]]]
