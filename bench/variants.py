"""Circuit-board (VLSI) style LKH variants vs our opening on one instance, equal time, standalone LKH.
All variants share one ascent (PI_FILE) + POPMUSIC candidate file (5 per node), so only the start and
search differ. Time: ours gets T (its opening already cost OPEN_S), the LKH-built starts get T + OPEN_S.
  ours      our opening (work/<name>.prove.open.tour), POPMUSIC
  lkh       LKH's default start (WALK), POPMUSIC              = the race opponent
  boruvka   INITIAL_TOUR_ALGORITHM = QUICK-BORUVKA            (Helsgaun's choice for large VLSI)
  sierp     INITIAL_TOUR_ALGORITHM = SIERPINSKI               (space-filling curve, classic VLSI order)

usage: variants.py prep NAME                  (ascent + candidates once -> work/var/NAME.pi, .cand)
       variants.py run NAME WORKERS T OPEN_S SEEDS [variant ...]   (JSON lines to bench/variants.jsonl)"""
import json, os, subprocess, sys, time
import multiprocessing as mp
import tsplib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
D = os.path.join(ROOT, 'work', 'var')
LKH = os.path.join(ROOT, 'tools', 'LKH-3.0.8', 'LKH')
START = {'ours': None, 'lkh': None, 'boruvka': 'QUICK-BORUVKA', 'sierp': 'SIERPINSKI'}


def lkh(name, tag, lines):
    par = os.path.join(D, f'{tag}.par'); out = os.path.join(D, f'{tag}.out')
    with open(par, 'w') as f:
        f.write('PROBLEM_FILE = :stdin:\nRUNS = 1\nCANDIDATE_SET_TYPE = POPMUSIC\nMAX_CANDIDATES = 5\n'
                f'PI_FILE = {D}/{name}.pi\nCANDIDATE_FILE = {D}/{name}.cand\n' + ''.join(f'{k} = {v}\n' for k, v in lines.items()))
    t0 = time.time()
    with open(os.path.join(D, f'{tag}.log'), 'w') as log:
        subprocess.run([LKH, par, os.path.join(ROOT, 'instances', f'{name}.tsp'), out], stdout=log, stderr=subprocess.STDOUT, check=True)
    return [int(x) - 1 for x in open(out).read().split()], time.time() - t0


def job(a):
    name, v, seed, T, open_s = a
    p, ewt = tsplib.load(name)
    pars = {'SEED': seed, 'TIME_LIMIT': T if v == 'ours' else T + open_s}
    if v == 'ours':
        pars['INITIAL_TOUR_FILE'] = os.path.join(ROOT, 'work', f'{name}.prove.open.tour')
    elif START[v]:
        pars['INITIAL_TOUR_ALGORITHM'] = START[v]
    t, s = lkh(name, f'{name}.{v}.s{seed}', pars)
    return {'name': name, 'variant': v, 'seed': seed, 'T': pars['TIME_LIMIT'], 'len': tsplib.tsplib_len(p, t, ewt), 'wall_s': round(s, 1)}


if __name__ == '__main__':
    os.makedirs(D, exist_ok=True)
    if sys.argv[1] == 'prep':
        t, s = lkh(sys.argv[2], f'{sys.argv[2]}.prep', {'TIME_LIMIT': 1, 'MAX_TRIALS': 1})
        print(json.dumps({'prep_s': round(s, 1)}))
        sys.exit()
    name, workers, T, open_s, seeds = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    vs = sys.argv[7:] or list(START)
    jobs = [(name, v, s, T, open_s) for v in vs for s in range(1, seeds + 1)]
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=1) as pool, open(os.path.join(HERE, 'variants.jsonl'), 'a') as f:
        for r in pool.imap_unordered(job, jobs, chunksize=1):
            f.write(json.dumps(r) + '\n'); f.flush(); print(json.dumps(r), flush=True)
