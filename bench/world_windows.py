"""Window sweep over a World TSP tour: cut it into consecutive K-city stretches (offset OFF), re-solve
every stretch from scratch as a fixed-end path with LKH on exact GEOM meters, and log per stretch:
the old and new path length (gain > 0 = an improvement of the whole tour, since ends stay fixed),
how many edges LKH's path differs from the tour's (disagreement), and where the stretch is.

usage: world_windows.py TOUR K OFF WORKERS [MAX_TRIALS]
       (TOUR e.g. 7515767286; JSON lines to bench/world_windows-<TOUR>-<K>-<OFF>.jsonl)"""
import json, os, sys, time
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(os.path.dirname(HERE), 'instances', 'world')
BIG = 30_000_000                     # > half the earth's circumference in metres; PRECISION = 1 keeps int32 safe


def geom(A, B, LA, LB):
    A, B, d = np.radians(A), np.radians(B), np.radians(LA) - np.radians(LB)
    q1 = np.cos(B) * np.sin(d); q2 = np.cos(A) * np.sin(B) - np.sin(A) * np.cos(B) * np.cos(d)
    q5 = np.sin(A) * np.sin(B) + np.cos(A) * np.cos(B) * np.cos(d)
    return (6378388.0 * np.arctan2(np.sqrt(q1 * q1 + q2 * q2), q5) + 1.0).astype(np.int64)


def job(args):
    from elkai import _elkai
    start, q, trials = args                  # q: (m, 2) lat/lon in tour order; ends q[0], q[-1] fixed
    m = len(q)
    D = geom(q[:, None, 0], q[None, :, 0], q[:, None, 1], q[None, :, 1])
    np.fill_diagonal(D, 0)
    old = int(D[np.arange(m - 1), np.arange(1, m)].sum())
    M = np.full((m + 1, m + 1), BIG, np.int64); M[:m, :m] = D; M[m, m] = 0
    M[m, 0] = M[0, m] = M[m, m - 1] = M[m - 1, m] = 0
    params = f"PROBLEM_FILE = :stdin:\nRUNS = 1\nPRECISION = 1\nSEED = 1\nMAX_TRIALS = {trials}\n"
    prob = (f"TYPE : TSP\nDIMENSION : {m + 1}\nEDGE_WEIGHT_TYPE : EXPLICIT\nEDGE_WEIGHT_FORMAT : FULL_MATRIX\n"
            "EDGE_WEIGHT_SECTION\n" + "\n".join(" ".join(map(str, r)) for r in M) + "\nEOF\n")
    t = [x - 1 for x in _elkai.solve_problem(params, prob)]
    t = t[:m + 1]
    k = t.index(m); t = t[k + 1:] + t[:k]
    if t[0] != 0:
        t = t[::-1]
    t = np.array(t)
    new = int(D[t[:-1], t[1:]].sum())
    e_old = {(min(i, i + 1), max(i, i + 1)) for i in range(m - 1)}
    e_new = {(min(a, b), max(a, b)) for a, b in zip(t[:-1].tolist(), t[1:].tolist())}
    return {'start': start, 'm': m, 'old': old, 'new': new, 'gain': old - new,
            'diff_edges': len(e_old - e_new), 'lat': round(float(q[:, 0].mean()), 2),
            'lon': round(float(q[:, 1].mean()), 2), 'order': t.tolist() if new < old else None}


if __name__ == '__main__':
    name, K, OFF, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    trials = int(sys.argv[5]) if len(sys.argv) > 5 else K
    ll = np.load(os.path.join(W, 'world.npy')); tour = np.load(os.path.join(W, f'world.{name}.npy'))
    n = len(tour)
    tour = np.roll(tour, -OFF)
    jobs = [(OFF + s, ll[tour[s:s + K]], trials) for s in range(0, n - 1, K - 1) if len(tour[s:s + K]) >= 5]
    out = os.path.join(HERE, f'world_windows-{name}-{K}-{OFF}.jsonl')
    t0 = time.time(); tot = 0; found = 0
    with mp.get_context('spawn').Pool(workers) as pool, open(out, 'w') as f:
        for r in pool.imap_unordered(job, jobs, chunksize=1):
            f.write(json.dumps(r) + '\n'); f.flush()
            if r['gain'] > 0:
                tot += r['gain']; found += 1
    print(json.dumps({'tour': name, 'K': K, 'off': OFF, 'windows': len(jobs), 'improving': found,
                      'total_gain_m': tot, 'wall_s': round(time.time() - t0, 1)}), flush=True)
