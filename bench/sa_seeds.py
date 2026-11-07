"""Seed tours for the joint South Asia block ('sa' = BD + SL/TN + MY) by combining tours of the separate
blocks: start from the record, swap in block tours one block at a time (edge substitution: drop the
world tour's edges with both ends inside the block, add the block tour's edges except its fixed pairs),
keep the combination only if it is still ONE world tour, and write its 'sa' block order as
work/pilot-sa/combo<k>.tour (1-based lines), where eax_block.py (BLOCK=sa) picks it up.

usage: sa_seeds.py NCOMBOS TOP   (TOP best tours per separate block, record order always included)"""
import glob, os, sys
import numpy as np
from block import build, local_order, block_len, mask, write_tsp, write_tour, W, ROOT
import pilot

PARTS = {'bd': 'pilot-bd', 'sl_tn': 'pilot', 'my': 'pilot-my'}


def adjacency(t):
    nb = np.empty((len(t), 2), np.int64)
    nb[t, 0] = np.roll(t, 1); nb[t, 1] = np.roll(t, -1)
    return nb


def substitute(nb, cities, fixed, order):
    """Replace the block-internal edges of the world tour (adjacency nb) by the block tour's edges."""
    nb = nb.copy(); inX = np.zeros(len(nb), bool); inX[cities] = True
    fx = {frozenset(f) for f in fixed}
    add = {int(c): [] for c in cities}
    for a, b in zip(order.tolist(), np.roll(order, -1).tolist()):
        if frozenset((a, b)) not in fx:
            add[int(cities[a])].append(int(cities[b])); add[int(cities[b])].append(int(cities[a]))
    for c in cities.tolist():
        keep = [x for x in nb[c].tolist() if not inX[x]] + add[c]
        assert len(keep) == 2, 'degree'
        nb[c] = keep
    return nb


def to_tour(nb):
    """Walk the adjacency; None if it is not one Hamiltonian cycle."""
    n = len(nb); t = np.empty(n, np.int64); prev, cur = -1, 0
    for i in range(n):
        t[i] = cur
        a, b = nb[cur]; nxt = b if a == prev else a
        prev, cur = cur, nxt
        if cur == 0 and i < n - 1:
            return None
    return t if cur == 0 else None


def block_tours(b, ll, rec, top):
    boxes = pilot.BLOCKS[b]
    cities, fixed, seed = build(ll, rec, boxes); q = ll[cities]
    d = os.path.join(ROOT, 'work', PARTS[b]); out = [(block_len(q, fixed, seed)[0], seed)]
    for f in glob.glob(os.path.join(d, '*.tour')):
        if os.path.basename(f) in ('record.tour', 'prep.tour'):
            continue
        o = np.array([int(x) - 1 for x in open(f).read().split()])
        if len(o) == len(cities):
            L, nf = block_len(q, fixed, o)
            if nf == len(fixed):
                out.append((L, o))
    out.sort(key=lambda x: x[0])
    uniq, seen = [], set()
    for L, o in out:
        k = frozenset(frozenset((int(a), int(c))) for a, c in zip(o, np.roll(o, -1)))
        if k not in seen:
            seen.add(k); uniq.append((L, o))
    print(b, len(out), 'tours,', len(uniq), 'distinct; best +', uniq[0][0] - out[0][0] if uniq else None, flush=True)
    return cities, fixed, uniq[:top]


if __name__ == '__main__':
    ncombo, top = int(sys.argv[1]), int(sys.argv[2])
    ll = np.load(os.path.join(W, 'world.npy')); rec = np.load(os.path.join(W, 'world.7515755912.npy'))
    parts = {b: block_tours(b, ll, rec, top) for b in PARTS if os.path.isdir(os.path.join(ROOT, 'work', PARTS[b]))}
    sa_boxes = pilot.BLOCKS['sa']; sa_c, sa_f, sa_seed = build(ll, rec, sa_boxes); q = ll[sa_c]
    rec_len = block_len(q, sa_f, sa_seed)[0]
    d = os.path.join(ROOT, 'work', 'pilot-sa'); os.makedirs(d, exist_ok=True)
    write_tsp(os.path.join(d, 'block.tsp'), q, sa_f); write_tour(os.path.join(d, 'record.tour'), sa_seed)
    nb0 = adjacency(rec); rng = np.random.default_rng(7); seen = set(); k = tried = 0
    while k < ncombo and tried < 20 * ncombo:
        tried += 1
        pick = {b: int(min(rng.geometric(0.15) - 1, len(p[2]) - 1)) for b, p in parts.items()}   # favour the best
        key = tuple(sorted(pick.items()))
        if key in seen or all(v == 0 for v in pick.values()):
            continue
        seen.add(key)
        nb = nb0
        for b, (cities, fixed, tours) in parts.items():
            nb = substitute(nb, cities, fixed, tours[pick[b]][1])
        t = to_tour(nb)
        if t is None:
            continue
        o = local_order(sa_c, t, sa_boxes, ll); L, nf = block_len(q, sa_f, o)
        if nf != len(sa_f):
            continue
        with open(os.path.join(d, f'combo{k}.tour'), 'w') as f:
            f.write('\n'.join(str(x + 1) for x in o) + '\n')
        print(k, key, '+', L - rec_len, flush=True); k += 1
    print(f'{k} combos written of {tried} tried; record sa block length {rec_len}', flush=True)
