"""GA-EAX (tools/ga-eax-geom: GEOM + fixed edges as dummy nodes, multi-tour seed, checkpoint every 50
generations) on the pilot block, seeded with the record + fresh pilot tours. The best tour is read back
(final out_BestSol or the latest out.ckpt), every dummy is checked to sit between its two fixed ends, and
the exact real length is compared with the record's.

usage: [BLOCK=sl_tn|bd] eax_block.py TAG POP KIDS NSEEDS   (seeds: record + the NSEEDS best pilot tours; JSON to bench/eax_block.jsonl)
       eax_block.py read TAG               (score the latest checkpoint of a running/finished GA)"""
import glob, json, os, subprocess, sys, time
import numpy as np
from block import build, block_len, W, ROOT
from pilot import PILOT, D as PD

EAX = os.path.join(ROOT, 'tools', 'ga-eax-geom', 'jikken')
HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    ll = np.load(os.path.join(W, 'world.npy')); rec = np.load(os.path.join(W, 'world.7515755912.npy'))
    cities, fixed, seed = build(ll, rec, PILOT)
    return ll[cities], fixed, seed


def with_dummies(order, fixed, n):
    """Local order -> EAX order: dummy n+k between the ends of fixed edge k (they must be adjacent)."""
    pos = {frozenset(f): k for k, f in enumerate(fixed)}
    out = []
    for a, b in zip(order.tolist(), np.roll(order, -1).tolist()):
        out.append(a)
        k = pos.get(frozenset((a, b)))
        if k is not None:
            out.append(n + k)
    assert len(out) == n + len(fixed), 'a fixed edge is missing from the tour'
    return np.array(out)


def without_dummies(o, fixed, n):
    o = np.asarray(o); m = len(o)
    for i in np.where(o >= n)[0]:
        a, b = o[(i - 1) % m], o[(i + 1) % m]
        assert {int(a), int(b)} == set(fixed[o[i] - n]), 'dummy not between its fixed ends'
    return o[o < n]


def read_tour(path):
    t = open(path).read().split()
    if path.endswith('.ckpt'):
        t = t[1:]                            # generation number
    N = int(t[0]); return np.array([int(x) - 1 for x in t[2:2 + N]])


def score(tag):
    q, fixed, seed = load(); n = len(q)
    d = os.path.join(ROOT, 'work', 'eaxblock', tag)
    f = os.path.join(d, 'out_BestSol') if os.path.exists(os.path.join(d, 'out_BestSol')) else os.path.join(d, 'out.ckpt')
    o = without_dummies(read_tour(f), fixed, n)
    L, nf = block_len(q, fixed, o)
    return {'tag': tag, 'from': os.path.basename(f), 'len': L, 'record': block_len(q, fixed, seed)[0], 'fixed_ok': nf == len(fixed)}, o


if __name__ == '__main__':
    if sys.argv[1] == 'read':
        print(json.dumps(score(sys.argv[2])[0])); sys.exit()
    tag, pop, kids, nseeds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    q, fixed, seed = load(); n = len(q)
    d = os.path.join(ROOT, 'work', 'eaxblock', tag); os.makedirs(d, exist_ok=True)
    tours = [] if os.environ.get('NO_RECORD') else [seed]   # NO_RECORD=1: Nagata's recipe, GA first without the record
    cand = []
    for f in glob.glob(os.path.join(PD, '*.tour')):
        if os.path.basename(f) in ('record.tour', 'prep.tour'):
            continue
        o = np.array([int(x) - 1 for x in open(f).read().split()])
        L, nf = block_len(q, fixed, o)
        if nf == len(fixed) and len(o) == n:
            cand.append((L, f, o))
    tours += [o for _, _, o in sorted(cand, key=lambda x: x[0])[:nseeds]]
    with open(os.path.join(d, 'seeds'), 'w') as fs:
        for o in tours:
            e = with_dummies(o, fixed, n)
            fs.write(f'{len(e)} {block_len(q, fixed, o)[0]}\n' + ' '.join(str(x + 1) for x in e) + '\n')
    os.symlink(os.path.join(PD, 'block.tsp'), os.path.join(d, 'block.tsp')) if not os.path.exists(os.path.join(d, 'block.tsp')) else None
    for x in ('out_Result', 'out_BestSol', 'out.ckpt'):
        if os.path.exists(os.path.join(d, x)):
            os.remove(os.path.join(d, x))
    t0 = time.time()
    with open(os.path.join(d, 'eax.log'), 'w') as log:
        subprocess.run([EAX, '1', 'out', str(pop), str(kids), 'block.tsp', '-', 'seeds'], cwd=d, stdout=log, stderr=subprocess.STDOUT, check=True)
    r, o = score(tag); r.update({'pop': pop, 'kids': kids, 'seeds': len(tours), 's': round(time.time() - t0, 1)})
    if r['len'] < r['record']:
        np.save(os.path.join(d, 'improved_local.npy'), o)
    print(json.dumps(r)); open(os.path.join(HERE, 'eax_block.jsonl'), 'a').write(json.dumps(r) + '\n')
