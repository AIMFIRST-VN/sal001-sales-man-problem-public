"""Full LKH-3 through elkai's raw entry point (_elkai.solve_problem): any parameter, incl.
INITIAL_TOUR_FILE, MERGE_TOUR_FILE, TIME_LIMIT, SEED. Files live in work/ (never /tmp).

Every solve runs in a FRESH (spawned) process: LKH keeps its parameters (INITIAL_TOUR_FILE,
TIME_LIMIT, CANDIDATE_SET_TYPE, ...) in C globals across calls, so a later call in the same process,
or a child forked from it, silently inherits them."""
import os
import multiprocessing as mp
import numpy as np
from elkai import _elkai

WORK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'work')


def write_tour(path, t):
    with open(path, 'w') as f:
        f.write(f"TYPE : TOUR\nDIMENSION : {len(t)}\nTOUR_SECTION\n")
        f.write("\n".join(str(int(i) + 1) for i in t) + "\n-1\nEOF\n")


def _run(params, prob, q):
    try:
        q.put(np.array(_elkai.solve_problem(params, prob)) - 1)
    except Exception as e:
        q.put(e)


def _texts(p, scale, ewt, par):
    """A list value repeats the key (e.g. MERGE_TOUR_FILE=[f1, f2, ...])."""
    params = "PROBLEM_FILE = :stdin:\n" + "".join(
        "".join(f"{k} = {x}\n" for x in (v if isinstance(v, list) else [v])) for k, v in par.items())
    prob = f"TYPE : TSP\nDIMENSION : {len(p)}\nEDGE_WEIGHT_TYPE : {ewt}\nNODE_COORD_SECTION\n"
    prob += "".join(f"{i + 1} {x * scale:.6f} {y * scale:.6f}\n" for i, (x, y) in enumerate(p))
    return params, prob


def solve_many(p, pars, scale=1e6, ewt='EUC_2D'):
    """One fresh process per parameter dict, all at once. Returns the tours in order."""
    ctx = mp.get_context('spawn')
    jobs = []
    for par in pars:
        q = ctx.Queue()
        pr = ctx.Process(target=_run, args=(*_texts(p, scale, ewt, par), q))
        pr.start()
        jobs.append((pr, q))
    out = []
    for pr, q in jobs:
        o = q.get(); pr.join()
        if isinstance(o, Exception):
            raise o
        out.append(o)
    return out


def solve(p, scale=1e6, ewt='EUC_2D', **par):
    """p: (n,2) coords. par: LKH parameters, e.g. INITIAL_TOUR_FILE='...', TIME_LIMIT=60, RUNS=1."""
    return solve_many(p, [par], scale, ewt)[0]


def path_inproc(p, a, b, **par):
    """Fixed-end path a -> b through p, IN THIS PROCESS (for pool workers, which may not spawn):
    coordinates + edge (a, b) fixed in a cycle, then that edge is cut. Safe across calls only if
    every call passes the same parameter keys (LKH keeps them as globals), as path_fast does."""
    n = len(p)
    if n < 4:
        rest = [i for i in range(n) if i not in (a, b)]
        return np.array([a] + rest + ([b] if b != a else []))
    s = p - p.min(0)
    s = s * (1e6 / max(s.max(), 1e-12))
    params = "PROBLEM_FILE = :stdin:\n" + "".join(f"{k} = {v}\n" for k, v in par.items())
    prob = f"TYPE : TSP\nDIMENSION : {n}\nEDGE_WEIGHT_TYPE : EUC_2D\nNODE_COORD_SECTION\n"
    prob += "".join(f"{i + 1} {x:.3f} {y:.3f}\n" for i, (x, y) in enumerate(s))
    prob += f"FIXED_EDGES_SECTION\n{a + 1} {b + 1}\n-1\nEOF\n"
    t = np.array(_elkai.solve_problem(params, prob)) - 1
    t = t[:n] if len(t) > n else t
    t = np.roll(t, -int(np.where(t == a)[0][0]))   # t[0] = a; the fixed neighbour b is t[1] or t[-1]
    return np.r_[t[0], t[:0:-1]] if t[1] == b else t


def path_fast(job):
    p, a, b = job
    return path_inproc(p, a, b, RUNS=1, CANDIDATE_SET_TYPE='POPMUSIC', MAX_CANDIDATES=5,
                       MAX_TRIALS=max(10, len(p) // 4), SEED=1)
