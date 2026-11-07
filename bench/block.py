"""Fixed-boundary block of the World TSP: all cities inside a union of lat/lon boxes, the outside of a
reference tour kept as it is. Each outside path (end of pass i -> start of pass i+1) becomes a FIXED edge
between those two cities (its real GEOM length is a constant, subtracted again), so any tour of the block
that keeps the fixed edges is a valid world tour with the same outside.

block_len(order) = length of the real (non-fixed) edges in exact GEOM metres; gain vs the record's block
order is a gain for the whole world tour."""
import os
import numpy as np
from world_windows import geom, W

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLOCK = os.path.join(ROOT, 'work', 'block')


def mask(ll, boxes):
    m = np.zeros(len(ll), bool)
    for la0, la1, lo0, lo1 in boxes:
        m |= (ll[:, 0] >= la0) & (ll[:, 0] < la1) & (ll[:, 1] >= lo0) & (ll[:, 1] < lo1)
    return m


def passes(tour, inside):
    """Runs of consecutive tour positions inside the block (a run wrapping the tour's start is merged)."""
    pos = np.where(inside[tour])[0]
    runs = np.split(pos, np.where(np.diff(pos) > 1)[0] + 1)
    if inside[tour[0]] and inside[tour[-1]] and len(runs) > 1:
        runs = [np.r_[runs[-1], runs[0]]] + runs[1:-1]
    return [tour[r] for r in runs]


def build(ll, tour, boxes):
    """-> cities (global ids, the tour's block order), fixed pairs (local idx), seed order (local)."""
    inside = mask(ll, boxes)
    runs = passes(tour, inside)
    cities = np.concatenate(runs)
    loc = {c: i for i, c in enumerate(cities.tolist())}
    fixed = [(loc[int(runs[i][-1])], loc[int(runs[(i + 1) % len(runs)][0])]) for i in range(len(runs))]
    return cities, fixed, np.arange(len(cities))


def boundary(ll, tour, boxes):
    """The set of outside connections of a tour: {frozenset(end_i, start_i+1)} in global ids."""
    runs = passes(tour, mask(ll, boxes))
    return {frozenset((int(runs[i][-1]), int(runs[(i + 1) % len(runs)][0]))) for i in range(len(runs))}


def local_order(cities, tour, boxes, ll):
    """A tour's own block order (its passes concatenated) in local indices."""
    loc = {c: i for i, c in enumerate(cities.tolist())}
    return np.array([loc[int(c)] for c in np.concatenate(passes(tour, mask(ll, boxes)))])


def block_len(q, fixed, order):
    """Real edge length of a cyclic local order; fixed edges excluded (they must all be present)."""
    a, b = order, np.roll(order, -1)
    fx = {frozenset(f) for f in fixed}
    isfx = np.array([frozenset((int(x), int(y))) in fx for x, y in zip(a, b)])
    d = geom(q[a, 0], q[b, 0], q[a, 1], q[b, 1])
    return int(d[~isfx].sum()), int(isfx.sum())


def write_tsp(path, q, fixed, name='block'):
    with open(path, 'w') as f:
        f.write(f'NAME : {name}\nTYPE : TSP\nDIMENSION : {len(q)}\nEDGE_WEIGHT_TYPE : GEOM\nNODE_COORD_SECTION\n')
        f.write(''.join(f'{i + 1} {a:.4f} {b:.4f}\n' for i, (a, b) in enumerate(q)))
        f.write('FIXED_EDGES_SECTION\n' + ''.join(f'{a + 1} {b + 1}\n' for a, b in fixed) + '-1\nEOF\n')


def write_tour(path, order):
    with open(path, 'w') as f:
        f.write(f'TYPE : TOUR\nDIMENSION : {len(order)}\nTOUR_SECTION\n' + '\n'.join(str(x + 1) for x in order) + '\n-1\nEOF\n')


def read_tour(path):
    lines = open(path).read().split('\n'); i = lines.index('TOUR_SECTION') + 1; out = []
    for x in lines[i:]:
        x = x.strip()
        if x == '-1' or x == 'EOF':
            break
        out.append(int(x) - 1)
    return np.array(out)
