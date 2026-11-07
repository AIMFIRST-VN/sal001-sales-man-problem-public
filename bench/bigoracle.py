"""Oracle candidate test at large n: reference = one long LKH run; then popmusic / Delaunay+5NN /
Delaunay+5NN minus flow-0 tile pairs (flow from the reference), short TIME_LIMIT, 2 seeds each.

usage: bigoracle.py N SEED REF_TL TL   (JSON line to bench/bigoracle.jsonl)"""
import json, os, sys, time
import numpy as np
import candtest, lkh_raw, tiledata
import tiles

if __name__ == '__main__':
    n, seed, ref_tl, tl = map(int, sys.argv[1:5])
    p = tiledata.random_map(seed, n)
    FAST = dict(CANDIDATE_SET_TYPE='POPMUSIC', MAX_CANDIDATES=5, RUNS=1)
    t0 = time.time()
    ref = lkh_raw.solve(p, **FAST, SEED=9, TIME_LIMIT=ref_tl)
    L = tiles.tour_length(p, ref)
    row = {'n': len(p), 'seed': seed, 'ref_tl': ref_tl, 'ref_s': round(time.time() - t0, 1), 'TL': tl}
    d = tiles.tokenize(p, ref); lab, T = d['lab'], d['T']
    zero = set((d['pa'] * T + d['pb'])[d['y'] == 0].tolist())
    f1 = os.path.join(candtest.CDIR, f'big{n}-{seed}.knn'); f2 = f1[:-4] + '.flow'
    os.makedirs(candtest.CDIR, exist_ok=True)
    candtest.write_cand(f1, p)
    candtest.write_cand(f2, p, keep=lambda i, j: lab[i] == lab[j] or (min(lab[i], lab[j]) * T + max(lab[i], lab[j])) not in zero)
    cfg = {'popmusic': dict(FAST, TIME_LIMIT=tl), 'knn': dict(RUNS=1, CANDIDATE_FILE=f1, MAX_CANDIDATES=5, TIME_LIMIT=tl),
           'knn+flow': dict(RUNS=1, CANDIDATE_FILE=f2, MAX_CANDIDATES=5, TIME_LIMIT=tl)}
    names, pars = [], []
    for k, c in cfg.items():
        for s in (1, 2):
            names.append(k); pars.append(dict(c, SEED=s))
    t1 = time.time()
    tours = lkh_raw.solve_many(p, pars)
    row['wall'] = round(time.time() - t1, 1)
    for k in cfg:
        row[k] = [round(100 * (tiles.tour_length(p, x) / L - 1), 4) for nm, x in zip(names, tours) if nm == k]
    print(json.dumps(row), flush=True)
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bigoracle.jsonl'), 'a').write(json.dumps(row) + '\n')
