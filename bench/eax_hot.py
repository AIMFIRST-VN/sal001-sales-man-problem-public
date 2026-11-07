"""GA-EAX hotspot attack on the record: the same windows as world_hot.py (two longest passes of the tour
through each of the NCELLS hottest cells, K cities around each), one GA-EAX run per window.

usage: eax_hot.py TOUR NCELLS WORKERS POP KIDS K [K ...]   (JSON lines to bench/eax_window.jsonl)"""
import json, os, sys, time
import multiprocessing as mp
import numpy as np
import eax_window
from world_windows import W, HERE


def job(a):
    try:
        return eax_window.run(*a)
    except Exception as e:
        return {'error': repr(e), 'args': [str(x) for x in a]}


if __name__ == '__main__':
    name, ncells, workers, pop, kids = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    Ks = [int(x) for x in sys.argv[6:]]
    ll = np.load(os.path.join(W, 'world.npy')); tour = np.load(os.path.join(W, f'world.{name}.npy')); n = len(tour)
    cells = json.load(open(os.path.join(HERE, 'world_hotspots.json')))['cells'][:ncells]
    lat0 = np.floor(ll[tour, 0]).astype(int); lon0 = np.floor(ll[tour, 1]).astype(int)
    jobs = []
    for c in cells:
        pos = np.where((lat0 == c['lat']) & (lon0 == c['lon']))[0]
        runs = sorted(np.split(pos, np.where(np.diff(pos) > 1)[0] + 1), key=len, reverse=True)[:2] if len(pos) else []
        for run in runs:
            mid = int(run[len(run) // 2])
            jobs += [(name, (mid - K // 2) % n, K, pop, kids) for K in Ks]
    print(f'{len(jobs)} jobs', flush=True)
    t0 = time.time(); best = 0
    with mp.get_context('spawn').Pool(workers) as pool, open(os.path.join(HERE, 'eax_window.jsonl'), 'a') as f:
        for r in pool.imap_unordered(job, jobs):
            f.write(json.dumps(r) + '\n'); f.flush()
            if r.get('gain', 0) > 0:
                print('GAIN', json.dumps(r), flush=True); best = max(best, r['gain'])
            if 'error' in r:
                print('ERR', json.dumps(r), flush=True)
    print(json.dumps({'tour': name, 'jobs': len(jobs), 'best_gain_m': best, 'wall_s': round(time.time() - t0, 1)}), flush=True)
