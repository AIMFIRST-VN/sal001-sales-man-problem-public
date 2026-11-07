"""Geographic window on a World TSP tour: ALL cities inside a lat/lon box, i.e. every pass the tour makes
through it. The outside parts of the tour are kept as they are: each outside path (end of pass i ->
start of pass i+1) becomes one dummy node with cost 0 to those two cities and BIG to everything else.
Any tour of (box cities + dummies) is then a valid world tour, and the passes may be re-paired freely
inside the box (the coupled moves a single stretch cannot make). Solved with GA-EAX (record seeded)
or LKH (from the record), exact GEOM metres.

usage: geo_window.py TOUR LAT0 LAT1 LON0 LON1 eax|lkh [POP KIDS | TIME_LIMIT]   (JSON to bench/geo_window.jsonl)"""
import json, os, subprocess, sys, time
import numpy as np
from world_windows import geom, W, HERE

ROOT = os.path.dirname(HERE)
EAX = os.path.join(ROOT, 'tools', 'ga-eax', 'jikken')
BIG = 10_000_000


def build(ll, tour, box):
    """-> cities (tour indices of box cities in tour order), passes [(a, b)] as positions in that list,
    and the matrix over box cities + one dummy per outside path, plus the seed order (the record)."""
    la0, la1, lo0, lo1 = box
    P = ll[tour]
    inside = (P[:, 0] >= la0) & (P[:, 0] < la1) & (P[:, 1] >= lo0) & (P[:, 1] < lo1)
    pos = np.where(inside)[0]
    if inside.all() or len(pos) < 5:
        raise ValueError('box must hold some, not all cities')
    runs = np.split(pos, np.where(np.diff(pos) > 1)[0] + 1)
    if inside[0] and inside[-1] and len(runs) > 1:         # a pass wrapping around the tour's start
        runs = [np.r_[runs[-1], runs[0]]] + runs[1:-1]
    cities = np.concatenate(runs)
    m, p = len(cities), len(runs)
    off = np.cumsum([0] + [len(r) for r in runs])
    q = ll[tour[cities]]
    N = m + p
    M = np.full((N, N), BIG, np.int64)
    M[:m, :m] = geom(q[:, None, 0], q[None, :, 0], q[:, None, 1], q[None, :, 1])
    np.fill_diagonal(M, 0)
    for i in range(p):                                      # dummy i = outside path end(pass i) -> start(pass i+1)
        d = m + i
        e, s = off[i + 1] - 1, off[(i + 1) % p]
        M[d, e] = M[e, d] = 0; M[d, s] = M[s, d] = 0
    seed = []
    for i in range(p):
        seed += list(range(off[i], off[i + 1])) + [m + i]
    return cities, runs, M, np.array(seed), m, p


def inner_len(M, order, m):
    """Length of a cyclic order over box cities + dummies, counting only real (box-box) edges."""
    a, b = order, np.roll(order, -1)
    real = (a < m) & (b < m)
    return int(M[a[real], b[real]].sum()), int(M[a, b].sum())


def solve_eax(M, seed, d, pop, kids):
    N = len(M)
    with open(os.path.join(d, 'w.tsp'), 'w') as f:
        f.write(f'NAME : w\nTYPE : TSP\nDIMENSION : {N}\nEDGE_WEIGHT_TYPE : EXPLICIT\n'
                'EDGE_WEIGHT_FORMAT : FULL_MATRIX\nEDGE_WEIGHT_SECTION\n')
        f.write('\n'.join(' '.join(map(str, r)) for r in M) + '\nEOF\n')
    with open(os.path.join(d, 'seed'), 'w') as f:
        f.write(f'{N} {int(M[seed, np.roll(seed, -1)].sum())}\n' + ' '.join(str(x + 1) for x in seed) + '\n')
    for x in ('out_Result', 'out_BestSol'):
        if os.path.exists(os.path.join(d, x)):
            os.remove(os.path.join(d, x))
    subprocess.run([EAX, '1', 'out', str(pop), str(kids), 'w.tsp', '-', 'seed'], cwd=d, stdout=subprocess.DEVNULL, check=True)
    return np.array([int(x) - 1 for x in open(os.path.join(d, 'out_BestSol')).read().split('\n')[1].split()])


def solve_lkh(M, seed, d, tl):
    from elkai import _elkai
    N = len(M)
    f = os.path.join(d, 'init.tour')
    with open(f, 'w') as fh:
        fh.write(f'TYPE : TOUR\nDIMENSION : {N}\nTOUR_SECTION\n' + '\n'.join(str(x + 1) for x in seed) + '\n-1\nEOF\n')
    params = f"PROBLEM_FILE = :stdin:\nRUNS = 1\nPRECISION = 1\nSEED = 1\nTIME_LIMIT = {tl}\nMAX_TRIALS = {10 * N}\nINITIAL_TOUR_FILE = {f}\n"
    prob = (f"TYPE : TSP\nDIMENSION : {N}\nEDGE_WEIGHT_TYPE : EXPLICIT\nEDGE_WEIGHT_FORMAT : FULL_MATRIX\n"
            "EDGE_WEIGHT_SECTION\n" + "\n".join(" ".join(map(str, r)) for r in M) + "\nEOF\n")
    return np.array([x - 1 for x in _elkai.solve_problem(params, prob)][:N])


def run(name, box, how, arg1=300, arg2=30, ll=None, tour=None):
    ll = np.load(os.path.join(W, 'world.npy')) if ll is None else ll
    tour = np.load(os.path.join(W, f'world.{name}.npy')) if tour is None else tour
    cities, runs, M, seed, m, p = build(ll, tour, box)
    tag = f"{name}_{box[0]}_{box[1]}_{box[2]}_{box[3]}_{how}"
    d = os.path.join(ROOT, 'work', 'geo', tag); os.makedirs(d, exist_ok=True)
    old, old_all = inner_len(M, seed, m)
    t0 = time.time()
    o = solve_eax(M, seed, d, arg1, arg2) if how == 'eax' else solve_lkh(M, seed, d, arg1)
    new, new_all = inner_len(M, o, m)
    ok = new_all < BIG                                     # no BIG edge used: every dummy kept its two ends
    r = {'tour': name, 'box': list(box), 'how': how, 'cities': m, 'passes': p, 'old': old, 'new': new,
         'gain': old - new if ok else None, 'valid': bool(ok), 's': round(time.time() - t0, 1)}
    if ok and new < old:
        np.save(os.path.join(d, 'improved_order.npy'), o); np.save(os.path.join(d, 'cities.npy'), cities)
    return r


if __name__ == '__main__':
    name = sys.argv[1]; box = tuple(float(x) for x in sys.argv[2:6]); how = sys.argv[6]
    args = [int(x) for x in sys.argv[7:]]
    r = run(name, box, how, *args)
    print(json.dumps(r), flush=True)
    open(os.path.join(HERE, 'geo_window.jsonl'), 'a').write(json.dumps(r) + '\n')
