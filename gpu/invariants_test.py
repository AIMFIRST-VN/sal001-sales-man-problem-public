"""Pattern recognition from invariants alone: train on 270 generated maps, test on the 36 benchmark
maps and the 12 blind maps; then throughput on 1.9M random points."""
import json, sys, time
import torch
from invariants import city_features, map_features

dev = 'cuda'
torch.set_num_threads(8)


def feats(maps):
    return torch.stack([map_features(city_features(torch.tensor(m['cities'], device=dev, dtype=torch.float64))) for m in maps])


tr = json.load(open('bench/patterns-train.json'))
te = json.load(open('bench/patterns.json'))
bl = json.load(open('bench/blind/maps.json')); ans = json.load(open('bench/blind/.answers.json'))
for m in bl:
    m['kind'] = ans[m['id']]
kinds = sorted({m['kind'] for m in tr})
t0 = time.time()
Xtr, Xte, Xbl = feats(tr), feats(te), feats(bl)
print(f'features for {len(tr) + len(te) + len(bl)} maps: {time.time() - t0:.2f} s')
mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-9)
Z = lambda X: (X - mu) / sd
ytr = torch.tensor([kinds.index(m['kind']) for m in tr], device=dev)
# small classifier: logistic regression (softmax) on the 24 standardised features
W = torch.zeros(Xtr.shape[1], len(kinds), device=dev, dtype=torch.float64, requires_grad=True)
bias = torch.zeros(len(kinds), device=dev, dtype=torch.float64, requires_grad=True)
opt = torch.optim.LBFGS([W, bias], max_iter=500)
def closure():
    opt.zero_grad()
    loss = torch.nn.functional.cross_entropy(Z(Xtr) @ W + bias, ytr) + 1e-3 * (W ** 2).sum()
    loss.backward(); return loss
opt.step(closure)
for name, X, maps in [('benchmark 36', Xte, te), ('blind 12', Xbl, bl)]:
    pred = (Z(X) @ W + bias).argmax(1).tolist()
    ok = sum(kinds[p] == m['kind'] for p, m in zip(pred, maps))
    print(f'{name}: {ok}/{len(maps)} correct')
    for p, m in zip(pred, maps):
        if kinds[p] != m['kind']:
            print(f"   {m.get('id', m['kind'] + str(m.get('seed')))}: true {m['kind']}, predicted {kinds[p]}")
# throughput at World TSP size
c = torch.rand(1_904_711, 2, device=dev, dtype=torch.float32)
torch.cuda.synchronize(); t0 = time.time()
f = torch.cat([city_features(c[s:s + 200_000]) for s in range(0, c.shape[0], 200_000)])
torch.cuda.synchronize()
print(f'per-city invariants for 1,904,711 points: {time.time() - t0:.1f} s on the GPU (chunked; neighbours within each chunk)')
