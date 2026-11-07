// node bench/patterns-run.js <method> -> JSON lines per instance: gap vs LKH
const E = require('../src/engine.js'), H = require('./heuristics.js');
const I = require('./patterns.json'), R = require('./patterns-lkh.json');
const M = {
  '1st': c => E.runHeadless(c, { order: 1 }).order,
  '2nd': c => E.runHeadless(c, { order: 2 }).order,
  '3rd': c => E.runHeadless(c, { order: 3 }).order,
  'sub-2nd-kmeans': c => E.runHeadless(c, { order: 2, multilevel: true }).order,
  'sub-2nd-gravity': c => E.runHeadless(c, { order: 2, multilevel: true, clusterer: 'gravity' }).order,
  'sub-3rd-gravity': c => E.runHeadless(c, { order: 3, multilevel: true, clusterer: 'gravity' }).order,
  '2nd-stiff': c => E.runHeadless(c, { order: 2, EI: 2e-5, EIfade: true }).order,
  '2-opt': c => E.twoOpt(c, H.nearestNeighbour(c)),
};
const m = process.argv[2];
I.forEach((x, i) => {
  const t = Date.now(), o = M[m](x.cities);
  console.log(JSON.stringify({ method: m, kind: x.kind, seed: x.seed, gap: E.routeLength(x.cities, o) / R[i].len - 1, ms: Date.now() - t }));
});
