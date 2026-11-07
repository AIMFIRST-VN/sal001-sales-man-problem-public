"""World TSP (1,904,711 locations, GEOM lat/lon degrees) and regional samples of it.

sample(n, seed): the n locations nearest (on the sphere) to a random location, projected to a local
plane in km (equirectangular around the centre; fine for regional windows).
usage: world.py N SEED TL   time LKH (POPMUSIC) on one sample; JSON line to bench/worldtime.jsonl"""
import gzip, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), 'instances', 'world', 'world.tsp.gz')
NPY = SRC[:-7] + '.npy'


def load():
    if not os.path.exists(NPY):
        rows = []
        with gzip.open(SRC, 'rt') as f:
            for l in f:
                if l.startswith('NODE_COORD_SECTION'):
                    break
            for l in f:
                x = l.split()
                if len(x) < 3:
                    break
                rows.append((float(x[1]), float(x[2])))
        np.save(NPY, np.array(rows))
    return np.load(NPY)                                  # (n, 2) lat, lon in degrees


def sample(n, seed, ll=None):
    ll = load() if ll is None else ll
    lat, lon = np.radians(ll[:, 0]), np.radians(ll[:, 1])
    xyz = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    c = np.random.default_rng(seed).integers(len(ll))
    idx = np.argpartition(-(xyz @ xyz[c]), n)[:n]
    la, lo = lat[idx], lon[idx]
    dlo = (lo - lon[c] + np.pi) % (2 * np.pi) - np.pi
    return np.c_[6371 * dlo * np.cos(lat[c]), 6371 * (la - lat[c])], idx


if __name__ == '__main__':
    import lkh_raw
    n, seed, tl = map(int, sys.argv[1:4])
    t0 = time.time()
    p, idx = sample(n, seed)
    row = {'n': n, 'seed': seed, 'TL': tl, 'sample_s': round(time.time() - t0, 1),
           'center_latlon': [round(float(x), 2) for x in load()[idx].mean(0)]}
    t1 = time.time()
    t = lkh_raw.solve(p, scale=100.0, RUNS=1, SEED=1, TIME_LIMIT=tl, TRACE_LEVEL=1,
                      CANDIDATE_SET_TYPE='POPMUSIC', MAX_CANDIDATES=5)
    q = p[t]
    row.update({'lkh_wall_s': round(time.time() - t1, 1),
                'len_km': round(float(np.linalg.norm(np.roll(q, -1, 0) - q, axis=1).sum()), 1)})
    print(json.dumps(row), flush=True)
    open(os.path.join(HERE, 'worldtime.jsonl'), 'a').write(json.dumps(row) + '\n')
