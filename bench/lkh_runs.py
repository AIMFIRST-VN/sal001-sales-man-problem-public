# Near-optimal reference tours from LKH (Helsgaun) through the elkai wrapper.
import json, math, time, elkai, sys
inst = json.load(open(sys.argv[1]))
out = []
for it in inst:
    c = it["cities"]; n = len(c)
    d = [[int(round(1e6 * math.dist(a, b))) for b in c] for a in c]
    t = time.time()
    order = elkai.DistanceMatrix(d).solve_tsp(runs=int(__import__("os").environ.get("RUNS","10")))
    dt = time.time() - t
    order = order[:n] if len(order) > n else order
    L = sum(math.dist(c[order[i]], c[order[(i + 1) % n]]) for i in range(n))
    out.append({"n": n, "seed": it["seed"], "len": L, "ms": 1000 * dt, "order": order})
    print(n, it["seed"], round(L, 4), f"{1000*dt:.0f}ms", file=sys.stderr)
json.dump(out, open(sys.argv[2], "w"))
