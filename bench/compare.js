// node bench/compare.js <method> -> JSON lines {method, n, seed, len, ms}
const E = require('../src/engine.js'), H = require('./heuristics.js');
const I = require('./instances.json');
const method = process.argv[2], maxN = +(process.argv[3] || 500);
const M = {
  'nearest-neighbour': c => H.nearestNeighbour(c),
  'greedy-edge': c => H.greedyEdge(c),
  '2-opt': c => E.twoOpt(c, H.nearestNeighbour(c)),
  '2-opt+or-opt': c => H.orOpt(c, E.twoOpt(c, H.nearestNeighbour(c))),
  'chain-3rd': c => E.runHeadless(c, { order: 3 }).order,
  'chain-2nd': c => E.runHeadless(c, { order: 2 }).order,
  'chain-sub-3rd': c => E.runHeadless(c, { order: 3, multilevel: true }).order,
  'chain-sub-2nd': c => E.runHeadless(c, { order: 2, multilevel: true }).order,
  'chain-sub-2nd+2-opt': c => E.twoOpt(c, E.runHeadless(c, { order: 2, multilevel: true }).order),
  'chain-sub-2nd+or-opt': c => H.orOpt(c, E.twoOpt(c, E.runHeadless(c, { order: 2, multilevel: true }).order)),
};
for (const x of I) {
  if (x.n > maxN) continue;
  const t = Date.now(), o = M[method](x.cities);
  if (new Set(o).size !== x.n) throw new Error(`${method} returned an invalid tour`);
  console.log(JSON.stringify({ method, n: x.n, seed: x.seed, len: E.routeLength(x.cities, o), ms: Date.now() - t }));
}
