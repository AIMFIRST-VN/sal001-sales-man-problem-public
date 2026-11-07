"""How LKH's time and quality scale with n (1 run, coordinates API), uniform random cities.
Quality is reported against the 0.7124*sqrt(n*A) asymptotic optimum (Beardwood-Halton-Hammersley,
with the usual boundary correction), so no exact reference is needed at large n."""
import json, math, random, sys, time, elkai
out = []
for n in [int(a) for a in sys.argv[1:]]:
    rnd = random.Random(n)
    pts = {str(i): (rnd.random() * 1e6, rnd.random() * 1e6) for i in range(n)}
    t = time.time()
    tour = elkai.Coordinates2D(pts).solve_tsp(runs=1)
    dt = time.time() - t
    tour = tour[:n]
    L = sum(math.dist(pts[tour[i]], pts[tour[(i + 1) % n]]) for i in range(n)) / 1e6
    bhh = 0.7124 * math.sqrt(n) * (1 + 0.33 / n ** 0.5)   # finite-n estimate for the unit square
    row = {"n": n, "s": round(dt, 1), "len": round(L, 3), "vs_bhh": round(100 * (L / bhh - 1), 2)}
    out.append(row); print(json.dumps(row), flush=True)
