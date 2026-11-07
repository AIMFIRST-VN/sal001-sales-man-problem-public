"""Nagata's GA-EAX (tools/ga-eax/jikken, patched: EXPLICIT matrix + seed tour) on one World TSP window:
a K-city stretch of a tour as a fixed-end path (dummy node), exact GEOM metres, the tour's own path
seeded into the population. Gain > 0 improves the whole tour.

usage: eax_window.py TOUR START K [POP KIDS]   (JSON line to bench/eax_window.jsonl)"""
import json, os, subprocess, sys, time
import numpy as np
from world_windows import geom, W, HERE

ROOT = os.path.dirname(HERE)
EAX = os.path.join(ROOT, 'tools', 'ga-eax', 'jikken')
BIG = 10_000_000                     # 10,000 km: more than any edge inside a window


def run(name, start, K, pop=100, kids=30, ll=None, tour=None):
    ll = np.load(os.path.join(W, 'world.npy')) if ll is None else ll
    tour = np.load(os.path.join(W, f'world.{name}.npy')) if tour is None else tour
    n = len(tour)
    idx = tour[(start + np.arange(K)) % n]
    q = ll[idx]; m = K
    D = geom(q[:, None, 0], q[None, :, 0], q[:, None, 1], q[None, :, 1]); np.fill_diagonal(D, 0)
    old = int(D[np.arange(m - 1), np.arange(1, m)].sum())
    M = np.full((m + 1, m + 1), BIG, np.int64); M[:m, :m] = D; M[m, m] = 0
    M[m, 0] = M[0, m] = M[m, m - 1] = M[m - 1, m] = 0
    d = os.path.join(ROOT, 'work', 'eax', f'{name}_{start}_{K}')
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'w.tsp'), 'w') as f:
        f.write(f'NAME : w\nTYPE : TSP\nDIMENSION : {m + 1}\nEDGE_WEIGHT_TYPE : EXPLICIT\n'
                'EDGE_WEIGHT_FORMAT : FULL_MATRIX\nEDGE_WEIGHT_SECTION\n')
        f.write('\n'.join(' '.join(map(str, r)) for r in M) + '\nEOF\n')
    with open(os.path.join(d, 'seed'), 'w') as f:            # the tour's own path + dummy, 1-based
        f.write(f'{m + 1} {old}\n' + ' '.join(map(str, range(1, m + 2))) + '\n')
    for x in ('out_Result', 'out_BestSol'):
        if os.path.exists(os.path.join(d, x)):
            os.remove(os.path.join(d, x))
    t0 = time.time()
    subprocess.run([EAX, '1', 'out', str(pop), str(kids), 'w.tsp', '-', 'seed'], cwd=d,
                   stdout=subprocess.DEVNULL, check=True)
    lines = open(os.path.join(d, 'out_BestSol')).read().split('\n')
    t = [int(x) - 1 for x in lines[1].split()]
    k = t.index(m); t = t[k + 1:] + t[:k]
    if t[0] != 0:
        t = t[::-1]
    t = np.array(t)
    new = int(D[t[:-1], t[1:]].sum())
    if new < old:
        np.save(os.path.join(d, 'improved.npy'), t)
    return {'tour': name, 'start': int(start), 'K': K, 'pop': pop, 'kids': kids, 'old': old, 'new': new,
            'gain': old - new, 'diff_edges': int(np.sum(np.abs(np.diff(t)) != 1)),
            'lat': round(float(q[:, 0].mean()), 2), 'lon': round(float(q[:, 1].mean()), 2),
            'eax_s': round(time.time() - t0, 1)}


if __name__ == '__main__':
    name, start, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    pop, kids = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (100, 30)
    r = run(name, start, K, pop, kids)
    print(json.dumps(r), flush=True)
    open(os.path.join(HERE, 'eax_window.jsonl'), 'a').write(json.dumps(r) + '\n')
