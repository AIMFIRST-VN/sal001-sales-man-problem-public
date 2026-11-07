# Christofides (networkx, exact matching) and OR-Tools (guided local search, 2 s) on the shared instances.
import json, math, time, sys
import networkx as nx
from networkx.algorithms.approximation import christofides
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

inst = json.load(open("bench/instances.json"))
out = []
for it in inst:
    c = it["cities"]; n = len(c)
    L = lambda o: sum(math.dist(c[o[i]], c[o[(i + 1) % len(o)]]) for i in range(len(o)))
    row = {"n": n, "seed": it["seed"]}
    if n <= 200:
        G = nx.complete_graph(n)
        for i, j in G.edges: G[i][j]["weight"] = math.dist(c[i], c[j])
        t = time.time(); o = christofides(G)[:-1]; row["christofides"] = {"len": L(o), "ms": 1000 * (time.time() - t)}
    d = [[int(1e6 * math.dist(a, b)) for b in c] for a in c]
    mgr = pywrapcp.RoutingIndexManager(n, 1, 0); rt = pywrapcp.RoutingModel(mgr)
    cb = rt.RegisterTransitCallback(lambda a, b: d[mgr.IndexToNode(a)][mgr.IndexToNode(b)])
    rt.SetArcCostEvaluatorOfAllVehicles(cb)
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.seconds = 2
    t = time.time(); sol = rt.SolveWithParameters(p)
    o, idx = [], rt.Start(0)
    while not rt.IsEnd(idx): o.append(mgr.IndexToNode(idx)); idx = sol.Value(rt.NextVar(idx))
    row["ortools"] = {"len": L(o), "ms": 1000 * (time.time() - t)}
    out.append(row); print(n, it["seed"], file=sys.stderr)
json.dump(out, open("bench/classic.json", "w"))
