"""Smoke test: build the pilot block, check the 3 record tours' boundaries, run LKH (GEOM + fixed edges)
from the record for 60 s and verify LKH's tour keeps the fixed edges and its length matches ours."""
import os, sys, time
import numpy as np
from block import build, boundary, local_order, block_len, write_tsp, write_tour, read_tour, BLOCK, W

PILOT = [(5.8, 10, 79.5, 82), (8, 13.5, 76, 80.4)]


LKH = os.path.join(os.path.dirname(BLOCK), '..', 'tools', 'LKH-3.0.8', 'LKH')


def lkh(tsp, init, tl, seed=1, out=None, extra=''):
    """Standalone LKH-3 (tools/LKH-3.0.8/LKH PARAMS PROBLEM OUT) on a block file; returns the local order."""
    import subprocess
    out = out or tsp.replace('.tsp', f'.s{seed}.out')
    par = tsp.replace('.tsp', f'.s{seed}.par')
    with open(par, 'w') as f:
        f.write(f"PROBLEM_FILE = :stdin:\nRUNS = 1\nSEED = {seed}\nTIME_LIMIT = {tl}\n"
                f"MAX_TRIALS = 1000000\nTRACE_LEVEL = 1\n" + (f"INITIAL_TOUR_FILE = {init}\n" if init else "") + extra)
    with open(par.replace('.par', '.log'), 'w') as log:
        subprocess.run([LKH, par, tsp, out], stdout=log, stderr=subprocess.STDOUT, check=True)
    return np.array([int(x) - 1 for x in open(out).read().split()])


if __name__ == '__main__':
    os.makedirs(BLOCK, exist_ok=True)
    ll = np.load(os.path.join(W, 'world.npy'))
    T = {n: np.load(os.path.join(W, f'world.{n}.npy')) for n in ('7515755912', '7515755956', '7515767286')}
    cities, fixed, seed = build(ll, T['7515755912'], PILOT)
    q = ll[cities]
    print('cities', len(cities), 'passes/fixed', len(fixed))
    b0 = boundary(ll, T['7515755912'], PILOT)
    for n, t in T.items():
        same = boundary(ll, t, PILOT) == b0
        L = block_len(q, fixed, local_order(cities, t, PILOT, ll)) if same else None
        print(n, 'same boundary' if same else 'DIFFERENT boundary', L)
    tsp = os.path.join(BLOCK, 'test.tsp'); init = os.path.join(BLOCK, 'test.init.tour')
    write_tsp(tsp, q, fixed); write_tour(init, seed)
    t0 = time.time(); o = lkh(tsp, init, int(sys.argv[1]) if len(sys.argv) > 1 else 60)
    print('lkh', round(time.time() - t0, 1), 's; len', len(o), block_len(q, fixed, o), 'record', block_len(q, fixed, seed))
    from world_windows import geom
    F = sum(int(geom(q[a, 0], q[b, 0], q[a, 1], q[b, 1])) for a, b in fixed)
    d = np.array([int(x) - 1 for x in open(os.path.join(BLOCK, 'd.out')).read().split()])
    print('fixed-edge total', F, '| fresh 5 s run: ours', block_len(q, fixed, d), '+F =', block_len(q, fixed, d)[0] + F,
          '| record +F =', block_len(q, fixed, seed)[0] + F)
