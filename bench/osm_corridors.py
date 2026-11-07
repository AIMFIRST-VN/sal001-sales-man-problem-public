"""Do the contested edges of the World TSP record tours sit on the major corridors or between them?
Overlays OpenStreetMap main roads (motorway/trunk/primary) and river centrelines (waterway=river) on
the hot South Asia boxes and compares, per record-tour edge: crosses a river? near a main road?
against contested (not in all three record tours) vs settled (in all three).

usage: osm_corridors.py   (reads data/osm/*.osm.pbf; caches data/osm/lines.npz; JSON to bench/osm_corridors.json)"""
import json, os
import numpy as np
import osmium
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
W = os.path.join(ROOT, 'instances', 'world')
OSM = os.path.join(ROOT, 'data', 'osm')
ROADS = {'motorway', 'trunk', 'primary'}
BOXES = {'Bangladesh': (20.5, 26.7, 88, 92.7), 'Sri Lanka': (5.8, 10, 79.5, 82),
         'Tamil Nadu': (8, 13.5, 76, 80.4)}


class Lines(osmium.SimpleHandler):
    def __init__(self):
        super().__init__(); self.seg = {'road': [], 'river': []}

    def way(self, w):
        kind = 'road' if w.tags.get('highway') in ROADS else 'river' if w.tags.get('waterway') == 'river' else None
        if kind is None:
            return
        try:
            c = [(n.lat, n.lon) for n in w.nodes]
        except osmium.InvalidLocationError:
            return
        self.seg[kind] += [(a[0], a[1], b[0], b[1]) for a, b in zip(c[:-1], c[1:])]


def lines():
    f = os.path.join(OSM, 'lines.npz')
    if os.path.exists(f):
        z = np.load(f); return z['road'], z['river']
    h = Lines()
    for p in sorted(os.listdir(OSM)):
        if p.endswith('.osm.pbf'):
            h.apply_file(os.path.join(OSM, p), locations=True, idx='flex_mem'); print(p, {k: len(v) for k, v in h.seg.items()}, flush=True)
    road, river = (np.array(h.seg[k], np.float64).reshape(-1, 4) for k in ('road', 'river'))
    np.savez(f, road=road, river=river); return road, river


def xy(lat, lon, lat0):
    return np.c_[lon * 111.2 * np.cos(np.radians(lat0)), lat * 111.2]


def crosses(e, s):
    """Does each edge e (k, 4: x1 y1 x2 y2) properly intersect any segment in s? KD tree on segment midpoints."""
    if not len(s):
        return np.zeros(len(e), bool)
    mid = (s[:, :2] + s[:, 2:]) / 2; half = np.hypot(*(s[:, 2:] - s[:, :2]).T).max() / 2
    tree = cKDTree(mid); out = np.zeros(len(e), bool)
    em = (e[:, :2] + e[:, 2:]) / 2; er = np.hypot(*(e[:, 2:] - e[:, :2]).T) / 2

    def side(p, q, r):
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))
    for i, c in enumerate(tree.query_ball_point(em, er + half)):
        if not c:
            continue
        t = s[c]; a, b = e[i, :2], e[i, 2:]
        out[i] = np.any((side(a, b, t[:, :2]) != side(a, b, t[:, 2:])) & (side(t[:, :2], t[:, 2:], a) != side(t[:, :2], t[:, 2:], b)))
    return out


def densify(s, step=0.2):
    """Points every ~step km along segments (projected)."""
    L = np.hypot(*(s[:, 2:] - s[:, :2]).T); k = np.maximum(1, np.ceil(L / step)).astype(int)
    i = np.repeat(np.arange(len(s)), k); f = (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)) / np.repeat(k, k)
    return s[i, :2] + f[:, None] * (s[i, 2:] - s[i, :2])


def main():
    ll = np.load(os.path.join(W, 'world.npy'))
    tours = [np.load(os.path.join(W, f'world.{t}.npy')) for t in ('7515755912', '7515755956', '7515767286')]
    E = [{(min(a, b), max(a, b)) for a, b in zip(t.tolist(), np.roll(t, -1).tolist())} for t in tours]
    road, river = lines()
    res = {}
    for name, (la0, la1, lo0, lo1) in BOXES.items():
        lat0 = (la0 + la1) / 2
        ins = lambda q: (q[:, 0] >= la0) & (q[:, 0] < la1) & (q[:, 1] >= lo0) & (q[:, 1] < lo1)
        rec = np.array([e for e in E[0] if ins(ll[list(e)]).all()])
        cont = np.array([(a, b) not in E[1] or (a, b) not in E[2] for a, b in rec.tolist()])
        alt = np.array([e for e in (E[1] | E[2]) - E[0] if ins(ll[list(e)]).all()])       # edges the others use instead
        proj = lambda s: np.c_[xy(s[:, 0], s[:, 1], lat0), xy(s[:, 2], s[:, 3], lat0)]
        sel = lambda s: s[((s[:, 0] >= la0 - .2) & (s[:, 0] < la1 + .2) & (s[:, 1] >= lo0 - .2) & (s[:, 1] < lo1 + .2))]
        R, V = proj(sel(road)), proj(sel(river))
        rt = cKDTree(densify(R)) if len(R) else None
        r = {'road_segments': len(R), 'river_segments': len(V)}
        for tag, ed in (('record', rec), ('alternative', alt)):
            e = np.c_[xy(ll[ed[:, 0], 0], ll[ed[:, 0], 1], lat0), xy(ll[ed[:, 1], 0], ll[ed[:, 1], 1], lat0)]
            cr = crosses(e, V)
            dr = rt.query((e[:, :2] + e[:, 2:]) / 2)[0] if rt else np.full(len(e), np.inf)
            r[tag] = {'edges': len(e), 'cross_river': float(cr.mean()), 'near_road_1km': float((dr < 1).mean())}
            if tag == 'record':
                for k, m in (('crossing', cr), ('near_road', dr < 1), ('elsewhere', ~cr & (dr >= 1))):
                    r[f'contested_share_{k}'] = round(float(cont[m].mean()), 4) if m.any() else None
                r['contested_share_all'] = round(float(cont.mean()), 4)
                r['contested_cross_river'] = float(cr[cont].mean()); r['settled_cross_river'] = float(cr[~cont].mean())
                r['contested_near_road'] = float((dr[cont] < 1).mean()); r['settled_near_road'] = float((dr[~cont] < 1).mean())
        res[name] = r; print(name, json.dumps(r), flush=True)
    json.dump(res, open(os.path.join(HERE, 'osm_corridors.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
