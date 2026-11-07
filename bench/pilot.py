"""Pilot fresh runs on a fixed-boundary block (Sri Lanka + Tamil Nadu): many diverse good tours for the
merge / GA-EAX / pin statistics. Kinds:
  lkh   - plain LKH from scratch, own seed
  noise - LKH on coordinates jittered by SIGMA metres (a different good tour), then polished on the true map
Every job runs in CHUNK-second LKH chunks, each restarting from the previous chunk's tour, so a crash loses
at most one chunk. All chunks share one PI_FILE + CANDIDATE_FILE (ascent once). Exact GEOM score per chunk
appended to bench/pilot.jsonl; each job's latest tour in work/pilot/<job>.tour (local, 1-based lines).

usage: [BLOCK=sl_tn|bd] pilot.py WORKERS NLKH NNOISE CHUNKS CHUNK_S"""
import json, os, subprocess, sys, time
import multiprocessing as mp
import numpy as np
from block import build, block_len, write_tsp, write_tour, W, ROOT

BLOCKS = {'sl_tn': [(5.8, 10, 79.5, 82), (8, 13.5, 76, 80.4)],      # Sri Lanka + Tamil Nadu (pilot)
          'bd': [(20.5, 26.7, 88, 92.7)],                           # Bangladesh + West Bengal
          'my': [(3, 7.5, 99.5, 103.5)],                            # Malaysia + S Thailand
          'ht': [(17.5, 20.3, -75, -70.5)],                         # Haiti / W Hispaniola
          'tw': [(21.8, 25.5, 119.4, 122.2)],                       # Taiwan
          'gt': [(12.8, 15.5, -92.3, -86.8)],                       # Guatemala / El Salvador
          'jv': [(-8, -5.8, 104.8, 107.8)],                         # W Java
          'vn': [(16.5, 19.5, 104.5, 107)],                         # N Vietnam
          'sa': [(20.5, 26.7, 88, 92.7), (5.8, 10, 79.5, 82), (8, 13.5, 76, 80.4),   # joint South Asia:
                 (3, 7.5, 99.5, 103.5)]}                            # BD, SL, TN, Malaysia
BNAME = os.environ.get('BLOCK', 'sl_tn')
PILOT = BLOCKS[BNAME]
D = os.path.join(ROOT, 'work', 'pilot' if BNAME == 'sl_tn' else f'pilot-{BNAME}')
PFX = os.environ.get('PILOT_PREFIX', '')          # e.g. 'lap' for jobs run on the laptop
LKH = os.path.join(ROOT, 'tools', 'LKH-3.0.8', 'LKH')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   f"pilot{'' if BNAME == 'sl_tn' else '-' + BNAME}{'-' + PFX if PFX else ''}.jsonl")


def lkh(tsp, out, tag, seed, tl, init=None, shared=True):
    par = os.path.join(D, f'{tag}.par')
    with open(par, 'w') as f:
        f.write(f"PROBLEM_FILE = :stdin:\nRUNS = 1\nSEED = {seed}\nTIME_LIMIT = {tl}\nMAX_TRIALS = 100000000\n"
                + (f"PI_FILE = {D}/block.pi\nCANDIDATE_FILE = {D}/block.cand\n" if shared else "")
                + (f"INITIAL_TOUR_FILE = {init}\n" if init else ""))
    with open(os.path.join(D, f'{tag}.log'), 'w') as log:
        subprocess.run([LKH, par, tsp, out], stdout=log, stderr=subprocess.STDOUT, check=True)
    return np.array([int(x) - 1 for x in open(out).read().split()])


def job(a):
    kind, k, chunks, cs, q, fixed, sigma = a
    tag = f'{PFX}{kind}{k}'; tour = os.path.join(D, f'{tag}.tour'); init = os.path.join(D, f'{tag}.init')
    tsp = os.path.join(D, 'block.tsp')
    done = sum(1 for l in open(OUT) if f'"job": "{tag}"' in l) if os.path.exists(OUT) else 0   # resume after a crash
    res = []
    for c in range(done, chunks):
        t0 = time.time()
        if c == 0 and kind == 'noise':                      # a different good tour: solve the jittered map
            rng = np.random.default_rng(1000 + k)
            qn = q + rng.normal(0, sigma / 111200.0, q.shape) * np.c_[np.ones(len(q)), 1 / np.cos(np.radians(q[:, 0]))]
            ntsp = os.path.join(D, f'{tag}.tsp'); write_tsp(ntsp, qn, fixed)
            o = lkh(ntsp, tour, tag, k, cs, shared=False)
        else:
            if os.path.exists(tour):                        # previous chunk's tour -> TSPLIB initial tour
                write_tour(init, np.array([int(x) - 1 for x in open(tour).read().split()]))
            o = lkh(tsp, tour, tag, k * 100 + c, cs, init if os.path.exists(init) else None)
        L, nf = block_len(q, fixed, o)
        r = {'job': tag, 'kind': kind, 'chunk': c, 'len': L, 'fixed_ok': nf == len(fixed), 's': round(time.time() - t0, 1)}
        with open(OUT, 'a') as f:
            f.write(json.dumps(r) + '\n')
        res.append(r)
    return res


if __name__ == '__main__':
    workers, nlkh, nnoise, chunks, cs = (int(x) for x in sys.argv[1:6])
    os.makedirs(D, exist_ok=True)
    ll = np.load(os.path.join(W, 'world.npy')); rec = np.load(os.path.join(W, 'world.7515755912.npy'))
    cities, fixed, seed = build(ll, rec, PILOT); q = ll[cities]
    np.save(os.path.join(D, 'cities.npy'), cities)
    tsp = os.path.join(D, 'block.tsp'); write_tsp(tsp, q, fixed)
    write_tour(os.path.join(D, 'record.tour'), seed)
    print(json.dumps({'cities': len(q), 'fixed': len(fixed), 'record_len': block_len(q, fixed, seed)[0]}), flush=True)
    if not os.path.exists(os.path.join(D, 'block.cand')):   # shared ascent once (writes PI_FILE + CANDIDATE_FILE)
        lkh(tsp, os.path.join(D, 'prep.tour'), 'prep', 1, 1)
    sig = (25, 50, 100)
    k0 = int(os.environ.get('PILOT_K0', '1'))         # seed offset so laptop jobs differ from container jobs
    jobs = [('lkh', k, chunks, cs, q, fixed, 0) for k in range(k0, k0 + nlkh)] + \
           [('noise', k, chunks, cs, q, fixed, sig[k % 3]) for k in range(k0, k0 + nnoise)]
    best = None
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=1) as pool:
        for res in pool.imap_unordered(job, jobs, chunksize=1):
            if res:
                r = min(res, key=lambda x: x['len'])
                best = r if best is None or r['len'] < best['len'] else best
                print(json.dumps(res[-1]), flush=True)
    print(json.dumps({'done': len(jobs), 'best': best}), flush=True)
