"""Does tile flow help LKH's endgame? Oracle test (flow taken from the reference tour = upper bound).

  popmusic   LKH, POPMUSIC candidates (5), as in the race
  knn        our candidate file: Delaunay + 5 nearest neighbours, ascent on, 5 kept
  knn+flow   same, minus edges between tiles the flow says are never crossed
All with the same TIME_LIMIT, two seeds, fresh process each. Gap vs the reference LKH tour.

usage: candtest.py TIME_LIMIT seed [seed ...]"""
import json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree, Delaunay
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'gpu'))
import lkh_raw, tiles

CDIR = os.path.join(lkh_raw.WORK, 'cand')


def write_cand(path, p, keep=None, k=5, maxc=10):
    """Delaunay edges (connected, contain the MST) + k nearest neighbours, nearest first."""
    n = len(p)
    dk, ik = cKDTree(p).query(p, k + 1)
    tri = Delaunay(p).simplices
    e = np.concatenate([np.c_[np.repeat(np.arange(n), k), ik[:, 1:].ravel()],
                        tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]])
    e = np.unique(np.sort(e, 1), axis=0)
    cand = [dict() for _ in range(n)]
    for i, j in e:
        if keep is None or keep(i, j):
            d = float(np.linalg.norm(p[i] - p[j])); cand[i][j] = d; cand[j][i] = d
    with open(path, 'w') as f:
        f.write(f'{n}\n')
        for i in range(n):
            c = sorted(cand[i].items(), key=lambda x: x[1])[:maxc]
            f.write(f'{i + 1} 0 {len(c)} ' + ' '.join(f'{j + 1} {r}' for r, (j, _) in enumerate(c)) + '\n')
        f.write('-1\nEOF\n')


if __name__ == '__main__':
    TL = int(sys.argv[1])
    os.makedirs(CDIR, exist_ok=True)
    for s in map(int, sys.argv[2:]):
        z = np.load(os.path.join(lkh_raw.WORK, 'tiledata', f'{s}.npz')); p, t = z['p'], z['t']
        L = tiles.tour_length(p, t)
        d = tiles.tokenize(p, t)
        lab, T = d['lab'], d['T']
        zero = set((d['pa'] * T + d['pb'])[d['y'] == 0].tolist())
        f1 = os.path.join(CDIR, f'{s}.knn'); f2 = os.path.join(CDIR, f'{s}.flow')
        write_cand(f1, p)
        write_cand(f2, p, keep=lambda i, j: lab[i] == lab[j] or
                   (min(lab[i], lab[j]) * T + max(lab[i], lab[j])) not in zero)
        base = dict(RUNS=1, TIME_LIMIT=TL)
        cfg = {'popmusic': dict(base, CANDIDATE_SET_TYPE='POPMUSIC', MAX_CANDIDATES=5),
               'knn': dict(base, CANDIDATE_FILE=f1, MAX_CANDIDATES=5),
               'knn+flow': dict(base, CANDIDATE_FILE=f2, MAX_CANDIDATES=5)}
        names, pars = [], []
        for name, c in cfg.items():
            for seed in (1, 2):
                names.append(name); pars.append(dict(c, SEED=seed))
        t0 = time.time()
        tours = lkh_raw.solve_many(p, pars)
        row = {'seed': s, 'n': len(p), 'TL': TL, 'wall': round(time.time() - t0, 1)}
        for name in cfg:
            row[name] = [round(100 * (tiles.tour_length(p, x) / L - 1), 3) for nm, x in zip(names, tours) if nm == name]
        print(json.dumps(row), flush=True)
        open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'candtest.jsonl'), 'a').write(json.dumps(row) + '\n')
