// Same chain start, different finishers: 2-opt (tactics), Or-opt, tablebase (exact windows), both.
const E = require('../src/engine.js'), H = require('./heuristics.js');
const I = require('./instances.json'), R = require('./lkh.json');
const start = process.argv[2] || 'chain';
const by = {};
I.forEach((x, i) => {
  if (x.n < 20 || x.n > 200) return;
  const c = x.cities;
  const s = start === 'chain' ? E.runHeadless(c, { order: 2, multilevel: true }).order : H.nearestNeighbour(c);
  const F = {
    'none': o => o,
    '2-opt': o => E.twoOpt(c, o),
    'or-opt': o => H.orOpt(c, E.twoOpt(c, o)),
    'tablebase': o => H.tablebase(c, o),
    '2-opt+tablebase': o => H.tablebase(c, E.twoOpt(c, o)),
    'or-opt+tablebase': o => H.tablebase(c, H.orOpt(c, E.twoOpt(c, o))),
  };
  for (const [name, f] of Object.entries(F)) {
    const t = Date.now(), o = f(s);
    const r = ((by[name] ||= {})[x.n] ||= { g: [], ms: [] });
    r.g.push(E.routeLength(c, o) / R[i].len - 1); r.ms.push(Date.now() - t);
  }
});
for (const [name, v] of Object.entries(by))
  console.log((start + ' + ' + name).padEnd(30), Object.entries(v).map(([n, r]) => `n=${n}: ${(100 * r.g.reduce((a, b) => a + b) / r.g.length).toFixed(2)}% ${Math.round(r.ms.reduce((a, b) => a + b) / r.ms.length)}ms`).join('   '));
