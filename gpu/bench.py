"""GPU benchmark: replica populations and sub-trusses against LKH.
usage: python gpu/bench.py <instances.json> <lkh.json> <n> <config-json>"""
import json, sys, time, torch
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from chain import run, run_multilevel

inst, ref = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
n, cfg = int(sys.argv[3]), json.loads(sys.argv[4])
dev = torch.device('cuda')
ml = cfg.pop('multilevel', False)
for x, r in zip(inst, ref):
    if x['n'] != n: continue
    c = torch.tensor(x['cities'], device=dev, dtype=torch.float32)
    torch.cuda.synchronize(); t = time.time()
    loop, orders, lens = (run_multilevel if ml else run)(c, **cfg)
    torch.cuda.synchronize(); dt = time.time() - t
    lens = lens.double().cpu()
    print(json.dumps({'n': n, 'seed': x['seed'], 'cfg': sys.argv[4], 'best_gap': round(100 * (lens.min().item() / r['len'] - 1), 2),
                      'mean_gap': round(100 * (lens.mean().item() / r['len'] - 1), 2), 's': round(dt, 1)}), flush=True)
