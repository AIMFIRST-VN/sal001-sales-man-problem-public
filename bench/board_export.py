"""Game-board data for the 8 screened blocks: cities, the record's block tour, fixed outside passes, and
per city whether it is settled (same two neighbours in every record-length tour we hold) or open (some
equally long tour connects it differently). Tours used: the record, record-free GA-EAX ties
(work/eaxblock/<b>_norec300) and fresh pilot tours of exactly the record length.

usage: board_export.py OUT.json"""
import glob, json, os, sys
import numpy as np
from block import build, block_len, W, ROOT

BLOCKS = ['sl_tn', 'bd', 'my', 'tw', 'jv', 'ht', 'vn', 'gt']
NAMES = {'sl_tn': 'Sri Lanka + Tamil Nadu', 'bd': 'Bangladesh', 'my': 'Malaysia', 'tw': 'Taiwan',
         'jv': 'West Java', 'ht': 'Haiti', 'vn': 'North Vietnam', 'gt': 'Guatemala'}


def nbrs(o):
    o = np.asarray(o); nb = np.empty((len(o), 2), np.int64)
    nb[o, 0] = np.roll(o, 1); nb[o, 1] = np.roll(o, -1); nb.sort(1)
    return nb


if __name__ == '__main__':
    ll = np.load(os.path.join(W, 'world.npy')); rec = np.load(os.path.join(W, 'world.7515755912.npy'))
    out = []
    for b in BLOCKS:
        os.environ['BLOCK'] = b
        import importlib, pilot, eax_block
        importlib.reload(pilot); importlib.reload(eax_block)
        cities, fixed, seed = build(ll, rec, pilot.BLOCKS[b]); q = ll[cities]; n = len(q)
        R = block_len(q, fixed, seed)[0]
        tours = []
        for tag in (f'{b}_norec300',):
            try:
                _, o = eax_block.score(tag); tours.append(o)
            except Exception:
                pass
        for f in glob.glob(os.path.join(pilot.D, '*.tour')):
            try:
                o = np.array([int(x) - 1 for x in open(f).read().split()])
            except ValueError:
                continue
            if len(o) == n:
                tours.append(o)
        ties = [o for o in tours if block_len(q, fixed, o) == (R, len(fixed))]
        base = nbrs(seed); open_ = np.zeros(n, bool); alt = set()
        recE = {(min(a, c), max(a, c)) for a, c in zip(seed.tolist(), np.roll(seed, -1).tolist())}
        fx = {(min(f), max(f)) for f in fixed}
        for o in ties:
            open_ |= (nbrs(o) != base).any(1)
            alt |= {(min(a, c), max(a, c)) for a, c in zip(o.tolist(), np.roll(o, -1).tolist())} - recE - fx
        out.append({'id': b, 'name': NAMES[b], 'n': n, 'record_m': R, 'ties': len(ties), 'runs': len(tours) + 1,
                    'lat': np.round(q[:, 0], 4).tolist(), 'lon': np.round(q[:, 1], 4).tolist(),
                    'fixed': [list(map(int, f)) for f in fixed], 'open': np.where(open_)[0].tolist(),
                    'alt': [list(map(int, e)) for e in alt]})
        print(b, n, 'cities,', len(ties), 'ties,', int(open_.sum()), 'open,', len(alt), 'alt edges', flush=True)
    json.dump(out, open(sys.argv[1], 'w'), separators=(',', ':'))
