"""Optimality proof of a fixed-boundary block with Concorde. Concorde has no fixed edges, so each fixed
pair (a, b) gets a dummy node: 0 to a and b, BIG to everything else (as in GA-EAX); every finite tour then
carries all fixed pairs and its length = the block's real length. Written as EXPLICIT UPPER_ROW (exact
GEOM ints), solved with the record's block length + 1 as the upper bound. Concorde's optimum == record
-> the record is optimal inside this boundary; below the record -> a gain (map back and verify).

block.cyc is the record itself with its dummies (Concorde -t format); with -t block.cyc it is Concorde's
node order, which a checkable certificate needs (docs/proofs.md).

usage: BLOCK=jv concorde_block.py write          (work/concorde-<block>/block.tsp, ub.txt, block.cyc)
       BLOCK=jv concorde_block.py check SOLFILE  (map Concorde's tour back, exact length vs record)"""
import os, sys
import numpy as np
from block import build, block_len, W, ROOT
from world_windows import geom
import pilot

BIG = 10_000_000


def load():
    ll = np.load(os.path.join(W, 'world.npy')); rec = np.load(os.path.join(W, 'world.7515755912.npy'))
    cities, fixed, seed = build(ll, rec, pilot.PILOT)
    q = ll[cities]
    return q, fixed, block_len(q, fixed, seed)[0]


def write(path, q, fixed):
    n, k = len(q), len(fixed); N = n + k
    ends = {}
    for j, (a, b) in enumerate(fixed):
        ends.setdefault(a, []).append(n + j); ends.setdefault(b, []).append(n + j)
    with open(path, 'w') as f:
        f.write(f'NAME : {pilot.BNAME}\nTYPE : TSP\nDIMENSION : {N}\nEDGE_WEIGHT_TYPE : EXPLICIT\n'
                'EDGE_WEIGHT_FORMAT : UPPER_ROW\nEDGE_WEIGHT_SECTION\n')
        for i in range(N - 1):
            row = np.full(N - 1 - i, BIG, np.int64)
            if i < n:
                m = n - 1 - i
                if m:
                    row[:m] = geom(np.full(m, q[i, 0]), q[i + 1:, 0], np.full(m, q[i, 1]), q[i + 1:, 1])
                for d in ends.get(i, []):
                    row[d - i - 1] = 0
            f.write(' '.join(map(str, row.tolist())) + '\n')
        f.write('EOF\n')


def record_cycle(n, fixed):
    """The record (local order 0..n-1) with dummy n+j between the ends of fixed pair j."""
    at = {frozenset(f): n + j for j, f in enumerate(fixed)}; out = []
    for i in range(n):
        out.append(i)
        d = at.get(frozenset((i, (i + 1) % n)))
        if d is not None:
            out.append(d)
    assert len(out) == n + len(fixed), 'a fixed pair is not a record edge'
    return out


def check(sol, q, fixed):
    n = len(q); t = open(sol).read().split(); N = int(t[0]); o = np.array([int(x) for x in t[1:1 + N]])
    for i in np.where(o >= n)[0]:
        assert {int(o[i - 1]), int(o[(i + 1) % N])} == set(fixed[o[i] - n]), 'dummy off its fixed ends'
    return block_len(q, fixed, o[o < n])


if __name__ == '__main__':
    q, fixed, rec = load()
    d = os.path.join(ROOT, 'work', f'concorde-{pilot.BNAME}'); os.makedirs(d, exist_ok=True)
    if sys.argv[1] == 'write':
        write(os.path.join(d, 'block.tsp'), q, fixed)
        open(os.path.join(d, 'ub.txt'), 'w').write(f'{rec + 1}\n')
        cyc = record_cycle(len(q), fixed)
        open(os.path.join(d, 'block.cyc'), 'w').write(f'{len(cyc)}\n' + '\n'.join(map(str, cyc)) + '\n')
        print({'block': pilot.BNAME, 'cities': len(q), 'fixed': len(fixed), 'record': rec}, flush=True)
    else:
        L, nf = check(sys.argv[2], q, fixed)
        print({'block': pilot.BNAME, 'len': L, 'record': rec, 'fixed_ok': nf == len(fixed), 'gain_m': rec - L})
