"""Public benchmark race: ours vs LKH on TSPLIB / national / VLSI instances (EUC_2D only).

Score = gap to the published optimum (TSPLIB nint metric) and wall-clock seconds, same machine.
  lkh-default  LKH defaults (alpha candidates, subgradient ascent), RUNS=1      (n <= 5000)
  lkh-fast     LKH, POPMUSIC candidates, TIME_LIMIT = T
  ours         recursive k-means split -> fixed-end LKH paths in parallel -> LKH from that
               tour with POPMUSIC candidates, TIME_LIMIT = T
T = max(5, n/200) s.

usage: tsplib.py WORKERS name [name ...]   (files in ../instances; JSON lines to bench/tsplib.jsonl)"""
import json, os, sys, time
import multiprocessing as mp
import numpy as np
import rec, lkh_raw

HERE = os.path.dirname(os.path.abspath(__file__))
INST = os.path.join(os.path.dirname(HERE), 'instances')
# Published optima (TSPLIB, Waterloo national + VLSI pages).
OPT = {'berlin52': 7542, 'lin318': 42029, 'pcb442': 50778, 'pr2392': 378032, 'fnl4461': 182566,
       'rl5915': 565530, 'usa13509': 19982859, 'd15112': 1573084, 'pla33810': 66048945,
       'qa194': 9352, 'uy734': 79114, 'zi929': 95345, 'lu980': 11340, 'bm33708': 959289,
       'xqf131': 564, 'pma343': 1368, 'xit1083': 3558, 'dca1389': 5085, 'xmc10150': 28387,
       'xrb14233': 45462, 'sw24978': 855597,
       # best known, not proven optimal (VLSI summary page, 2026-10-28)
       'rbz43748': 125183, 'fht47608': 125104, 'fna52057': 147789, 'dan59296': 165371,
       'ch71009': 4566506, 'sra104815': 251342, 'ara238025': 578761}


def load(name):
    lines = open(os.path.join(INST, name + '.tsp')).read().splitlines()
    head = {l.split(':')[0].strip(): l.split(':', 1)[1].strip() for l in lines if ':' in l and not l[:1].isdigit()}
    ewt = head.get('EDGE_WEIGHT_TYPE')
    assert ewt in ('EUC_2D', 'CEIL_2D'), ewt
    i = next(k for k, l in enumerate(lines) if l.strip().startswith('NODE_COORD_SECTION')) + 1
    pts = []
    for l in lines[i:]:
        f = l.split()
        if len(f) < 3 or f[0] == 'EOF':
            break
        pts.append((float(f[1]), float(f[2])))
    return np.array(pts), ewt


def tsplib_len(p, t, ewt):
    q = p[np.asarray(t)]
    d = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1)
    return int((np.ceil(d) if ewt == 'CEIL_2D' else np.rint(d)).sum())


def lkh(p, ewt, **par):
    t0 = time.time()
    o = lkh_raw.solve(p, scale=1.0, ewt=ewt, RUNS=1, SEED=1, **par)
    return o, time.time() - t0


if __name__ == '__main__':
    workers, names = int(sys.argv[1]), sys.argv[2:]
    os.makedirs(lkh_raw.WORK, exist_ok=True)
    for name in names:
        (p, ewt) = load(name); n = len(p); T = max(5, int(n / 200)); opt = OPT[name]
        gap = lambda t: round(100 * (tsplib_len(p, t, ewt) / opt - 1), 3)
        row = {'name': name, 'n': n, 'opt': opt, 'T': T}
        if n <= 5000:
            o, s = lkh(p, ewt)
            row['lkh-default'] = {'s': round(s, 1), 'gap': gap(o)}
        o, s = lkh(p, ewt, CANDIDATE_SET_TYPE='POPMUSIC', MAX_CANDIDATES=5, TIME_LIMIT=T)
        row['lkh-fast'] = {'s': round(s, 1), 'gap': gap(o)}
        t0 = time.time()
        with mp.Pool(workers) as pool:
            q, t, leaves = rec.opening([('uniform', p)], pool)
        s_open = time.time() - t0
        f = os.path.join(lkh_raw.WORK, f'{name}.open.tour'); lkh_raw.write_tour(f, t)
        o, s = lkh(p, ewt, INITIAL_TOUR_FILE=f, CANDIDATE_SET_TYPE='POPMUSIC', MAX_CANDIDATES=5, TIME_LIMIT=T)
        row['ours'] = {'s': round(s_open + s, 1), 'open_s': round(s_open, 1), 'open_gap': gap(t), 'gap': gap(o), 'leaves': leaves}
        print(json.dumps(row), flush=True)
        open(os.path.join(HERE, 'tsplib.jsonl'), 'a').write(json.dumps(row) + '\n')
