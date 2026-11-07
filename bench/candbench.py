"""T12: LKH time/trials to target with net candidates vs alpha, same PI_FILE (no ascent in either arm),
same seeds. Arms: alpha<k> = LKH's own alpha CANDIDATE_FILE trimmed to k (MAX_CANDIDATES = k),
net<k> = gnnrank.py top-k file. Trace (TRACE_LEVEL 1) gives each improving trial: first trial/time
within 0.01 % of the optimum and at the optimum (STOP_AT_OPTIMUM ends the run there).

usage: candbench.py NAME[,NAME..] ARMS SEEDS TIME_LIMIT   e.g. candbench.py fi10639 alpha5,net5,neta5 1,2,3 600
       arms: alpha<k> (LKH's file), net<k> / neta<k> / alphaa<k> (work/NAME.ARM.cand from gnnrank.py cand)
       (appends one JSON line per run to work/candbench.jsonl; PAR LKH processes at a time, default 2)"""
import json, os, re, subprocess, sys, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import gnnrank as g

LKH = os.environ.get('LKH', 'tools/LKH-3.0.8/LKH'); D = os.path.join(g.WK, 'lkb')


def opt_len(name):
    p, t = g.load_tsp(name), g.load_tour(name)
    return int(np.floor(np.linalg.norm(p[t] - p[np.roll(t, -1)], axis=1) + 0.5).sum())


def run(name, arm, seed, tl, opt):
    k = int(arm[-1]); cand = os.path.join(g.DN, name + '.cand') if arm == f'alpha{k}' else os.path.join(g.WK, f'{name}.{arm}.cand')
    tag = f'{name}-{arm}-{seed}'; par = os.path.join(D, tag + '.par'); prob = os.path.join(D, name + '.tsp')
    with open(par, 'w') as f:
        f.write(f'PROBLEM_FILE = :stdin:\nRUNS = 1\nMAX_TRIALS = 1000000\nSEED = {seed}\nTIME_LIMIT = {tl}\nOPTIMUM = {opt}\n'
                f'PI_FILE = {os.path.join(g.DN, name + ".pi")}\nCANDIDATE_FILE = {cand}\nMAX_CANDIDATES = {k}\nTRACE_LEVEL = 1\n')
    t0 = time.time()
    pre = ['taskset', '-c', os.environ['CORES']] if os.environ.get('CORES') else ['nice', '-n', '19']
    pr = subprocess.run(pre + [LKH, par, prob, os.path.join(D, tag + '.tour')], capture_output=True, text=True); out = pr.stdout
    imp = [(int(a), int(b), float(c)) for a, b, c in re.findall(r'^\* (\d+): Cost = (\d+), .*Time = ([\d.]+) sec', out, re.M)]
    first = lambda tgt: next(((tr, t) for tr, c, t in imp if c <= tgt), (None, None))
    r = dict(name=name, arm=arm, seed=seed, tl=tl, opt=opt, best=imp[-1][1] if imp else None, trials_end=imp[-1][0] if imp else None,
             wall=round(time.time() - t0, 1), rc=pr.returncode, trace=imp)
    (r['trials_01'], r['t_01']), (r['trials_opt'], r['t_opt']) = first(int(opt * 1.0001)), first(opt)
    with open(os.path.join(g.WK, os.environ.get('OUT', 'candbench.jsonl')), 'a') as f:
        f.write(json.dumps(r) + '\n')
    print(json.dumps(r), flush=True); return r


if __name__ == '__main__':
    os.makedirs(D, exist_ok=True); names = sys.argv[1].split(','); arms = sys.argv[2].split(',')
    seeds = [int(s) for s in sys.argv[3].split(',')]; tl = float(sys.argv[4]); jobs = []
    for name in names:
        txt = open(os.path.join(g.NAT, name + '.tsp')).read()
        open(os.path.join(D, name + '.tsp'), 'w').write('TYPE : TSP\n' + txt[txt.index('DIMENSION'):])
        opt = opt_len(name); jobs += [(name, a, s, tl, opt) for s in seeds for a in arms]   # arms interleaved
    with ThreadPoolExecutor(int(os.environ.get('PAR', '2'))) as ex:
        list(ex.map(lambda j: run(*j), jobs))
