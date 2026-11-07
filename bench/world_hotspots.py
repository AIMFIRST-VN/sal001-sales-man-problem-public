"""Where is the World TSP battleground? Compare the three record tours (Clarist 2021 -> Helsgaun 2021
-> Nagata 2025) on a 1x1 degree grid.

Per cell: cities, density (cities / km^2 of the cell), edges where the tours disagree (any pair),
improving pieces and their gain (meters, attributed to the cell of the piece's first city),
zero-gain pieces (equal-length alternatives = plateaus).
Score = disagreement per city, smoothed: P(cell still holds a gain) is taken proportional to how much
strong searchers still disagree there plus where gains were found before.

usage: world_hotspots.py   -> bench/world_hotspots.json (cells ranked)"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(os.path.dirname(HERE), 'instances', 'world')
ll = np.load(os.path.join(W, 'world.npy'))
n = len(ll)
TOURS = ['7515767286', '7515755956', '7515755912']


def wlen(a, b):
    A = np.radians(ll[a, 0]); B = np.radians(ll[b, 0]); d = np.radians(ll[a, 1]) - np.radians(ll[b, 1])
    q1 = np.cos(B) * np.sin(d); q2 = np.cos(A) * np.sin(B) - np.sin(A) * np.cos(B) * np.cos(d)
    q5 = np.sin(A) * np.sin(B) + np.cos(A) * np.cos(B) * np.cos(d)
    return (6378388.0 * np.arctan2(np.sqrt(q1 * q1 + q2 * q2), q5) + 1.0).astype(np.int64)


def edge_keys(t):
    a, b = t, np.roll(t, -1)
    return np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)


def pieces(t_old, t_new):
    """Components of the symmetric difference: list of (gain m, cities)."""
    ko, kn = edge_keys(t_old), edge_keys(t_new)
    out = np.setdiff1d(ko, kn); inn = np.setdiff1d(kn, ko)
    e = np.r_[out, inn]; a, b = e // n, e % n
    nodes, inv = np.unique(np.r_[a, b], return_inverse=True)
    par = np.arange(len(nodes))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    m = len(e)
    for i in range(m):
        ra, rb = f(inv[i]), f(inv[m + i])
        if ra != rb:
            par[ra] = rb
    root = np.array([f(i) for i in range(len(nodes))])
    w = wlen(a, b) * np.r_[np.ones(len(out), np.int64), -np.ones(len(inn), np.int64)]
    comp = root[inv[:m]]
    gain = np.bincount(comp, w, len(nodes))
    out_l = []
    for r in np.unique(comp):
        cities = nodes[root == r]
        out_l.append((int(gain[r]), cities))
    return out_l, np.unique(np.r_[a, b])


if __name__ == '__main__':
    T = [np.load(os.path.join(W, f'world.{k}.npy')) for k in TOURS]
    cell = (np.floor(ll[:, 0]).astype(int) + 90) * 360 + (np.floor(ll[:, 1]).astype(int) + 180)
    C = 180 * 360
    cities = np.bincount(cell, minlength=C)
    disagree = np.zeros(C); gain = np.zeros(C); npos = np.zeros(C); nzero = np.zeros(C)
    steps = {}
    for i in range(len(T) - 1):
        pcs, touched = pieces(T[i], T[i + 1])
        disagree += np.bincount(cell[touched], minlength=C)
        for g, cs in pcs:
            c0 = np.bincount(cell[cs]).argmax()
            if g > 0:
                gain[c0] += g; npos[c0] += 1
            elif g == 0:
                nzero[c0] += 1
        steps[f'{TOURS[i]}->{TOURS[i + 1]}'] = {'pieces': len(pcs), 'improving': sum(g > 0 for g, _ in pcs),
                                                'touched': int(len(touched))}
    lat = np.arange(C) // 360 - 90; lon = np.arange(C) % 360 - 180
    area = 111.2 ** 2 * np.cos(np.radians(lat + 0.5))
    rows = []
    for c in np.where(cities > 0)[0]:
        rows.append({'lat': int(lat[c]), 'lon': int(lon[c]), 'cities': int(cities[c]),
                     'density_km2': round(float(cities[c] / area[c]), 3),
                     'disagree_cities': int(disagree[c]), 'disagree_frac': round(float(disagree[c] / cities[c]), 4),
                     'gain_m': int(gain[c]), 'improving_pieces': int(npos[c]), 'zero_pieces': int(nzero[c])})
    # hotspot score: disagreement (with a floor of cities, so tiny cells do not win on noise) + past gains
    for r in rows:
        r['score'] = round(r['disagree_cities'] / (r['cities'] + 200) + r['gain_m'] / 1000, 4)
    rows.sort(key=lambda r: -r['score'])
    json.dump({'steps': steps, 'cells': rows}, open(os.path.join(HERE, 'world_hotspots.json'), 'w'))
    print(json.dumps(steps))
    tot = sum(r['cities'] for r in rows)
    print(f'{len(rows)} non-empty cells, {tot} cities')
    print('top 25 cells: lat lon | cities density/km2 | disagree% | gain m (+pieces) | ties')
    for r in rows[:25]:
        print(f"{r['lat']:4d} {r['lon']:5d} | {r['cities']:6d} {r['density_km2']:6.2f} | {100 * r['disagree_frac']:5.1f}% |"
              f" {r['gain_m']:5d} ({r['improving_pieces']}) | {r['zero_pieces']}")
    # how concentrated is the disagreement?
    d = np.sort(np.array([r['disagree_cities'] for r in rows]))[::-1]
    for k in (10, 50, 200):
        print(f'top {k} cells hold {100 * d[:k].sum() / d.sum():.1f}% of all disagreement')
    dens = np.array([r['density_km2'] for r in rows]); dis = np.array([r['disagree_frac'] for r in rows])
    cit = np.array([r['cities'] for r in rows])
    for lo_, hi_ in [(0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1), (1, 100)]:
        m = (dens >= lo_) & (dens < hi_)
        print(f'density {lo_}-{hi_}/km2: {m.sum()} cells, {cit[m].sum()} cities, disagreement {100 * (dis[m] * cit[m]).sum() / max(cit[m].sum(), 1):.2f}% of cities')
