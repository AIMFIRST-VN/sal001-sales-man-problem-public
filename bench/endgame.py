"""Opening -> middlegame on the mixed map.

opening:    portal tour (seams.portal_tour) + parallel 2-opt
middlegame: POPMUSIC-style loop: random window size W in [300, 1200], random offset, the tour is
            cut into disjoint windows of W which LKH re-solves as fixed-end paths in parallel;
            a window is replaced only if its path gets shorter. Runs until the time budget.

usage: endgame.py BUDGET_S    (appends JSON lines to bench/endgame.jsonl)"""
import json, sys, time
import multiprocessing as mp
import numpy as np
import mix, seams

WHOLE_LKH = 36.0346                          # one LKH run on the whole map, 1124 s


def log(rec, f='bench/endgame.jsonl'):
    rec['gap'] = round(100 * (rec['len'] / WHOLE_LKH - 1), 3)
    print(json.dumps(rec), flush=True)
    open(f, 'a').write(json.dumps(rec) + '\n')


if __name__ == '__main__':
    budget = float(sys.argv[1])
    rng = np.random.default_rng(5)
    regs = mix.make_map()
    t0 = time.time()
    p, t = seams.portal_tour(regs)
    t = mix.polish(p, t)
    L = mix.length(p, t)
    log({'phase': 'opening', 's': round(time.time() - t0, 1), 'len': round(L, 4)})
    n = len(t)
    seglen = lambda s: np.linalg.norm(np.diff(p[s], axis=0), axis=1).sum()
    stale = 0
    with mp.get_context('spawn').Pool(16) as pool:
        r = 0
        while time.time() - t0 < budget:
            W = int(rng.integers(300, 1201))
            t = np.roll(t, -int(rng.integers(n)))           # random offset; windows never wrap
            starts = list(range(0, n - W + 1, W))
            sols = pool.map(seams.path_lkh, [p[t[s:s + W]] for s in starts])
            gain = 0.0
            for s, o in zip(starts, sols):
                seg = t[s:s + W]; new = seg[o]
                d = seglen(seg) - seglen(new)
                if d > 1e-12:
                    t[s:s + W] = new; gain += d
            L -= gain; r += 1
            stale = 0 if gain > 1e-9 else stale + 1
            if r % 5 == 0 or gain > 0.01:
                log({'phase': 'middle', 'round': r, 'W': W, 's': round(time.time() - t0, 1), 'len': round(mix.length(p, t), 4)})
    t = mix.polish(p, t)
    assert sorted(t) == list(range(n))
    np.save('bench/endgame-best.npy', t)
    log({'phase': 'end', 'rounds': r, 's': round(time.time() - t0, 1), 'len': round(mix.length(p, t), 4)})
