"""Geographic-window attack on a tour: for each of the NCELLS hottest 1x1 degree cells, LKH (from the
tour) on boxes of SIZE degrees around it, shifted by half a box (4 variants), all passes coupled.

usage: geo_hot.py TOUR NCELLS WORKERS TIME_LIMIT SIZE   (JSON lines to bench/geo_window.jsonl)"""
import json, os, sys, time
import multiprocessing as mp
import numpy as np
import geo_window
from world_windows import W, HERE


def job(a):
    name, box, tl = a
    try:
        return geo_window.run(name, box, 'lkh', tl)
    except Exception as e:
        return {'tour': name, 'box': list(box), 'error': repr(e)}


if __name__ == '__main__':
    name, ncells, workers, tl, size = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
    cells = json.load(open(os.path.join(HERE, 'world_hotspots.json')))['cells'][:ncells]
    boxes = set()
    for c in cells:
        for dl in (0, size / 2):
            for dm in (0, size / 2):
                la0 = c['lat'] + 0.5 - size / 2 + dl - size / 4; lo0 = c['lon'] + 0.5 - size / 2 + dm - size / 4
                boxes.add((round(la0, 3), round(la0 + size, 3), round(lo0, 3), round(lo0 + size, 3)))
    jobs = [(name, b, tl) for b in sorted(boxes)]
    print(f'{len(jobs)} boxes', flush=True)
    t0 = time.time(); tot = []
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=1) as pool, open(os.path.join(HERE, 'geo_window.jsonl'), 'a') as f:
        for r in pool.imap_unordered(job, jobs):
            f.write(json.dumps(r) + '\n'); f.flush()
            if r.get('gain'):
                print('GAIN', json.dumps(r), flush=True); tot.append(r['gain'])
            if 'error' in r:
                print('ERR', json.dumps(r), flush=True)
    print(json.dumps({'tour': name, 'boxes': len(jobs), 'gains': tot, 'wall_s': round(time.time() - t0, 1)}), flush=True)
