// Runs every experiment the page reports, and writes results.json for it.
const E = require('./engine.js');
const out = { orders: [], bcs: [], multilevel: [], stiffness: [] };
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const stat = a => ({ mean: +(100 * mean(a)).toFixed(2), optimal: a.filter(g => g < 1e-6).length, worst: +(100 * Math.max(...a)).toFixed(2), trials: a.length });
const refs = {};
const ref = (n, s, closed) => (refs[`${n}/${s}/${closed}`] ??= E.referenceRoute(E.randomCities(n, s), closed));

for (const n of [8, 10, 12, 20, 30, 50]) {
  const trials = n <= 12 ? 25 : n <= 30 ? 12 : 6, g = { 1: [], 2: [], 3: [] };
  for (let s = 1; s <= trials; s++) {
    const c = E.randomCities(n, s), r = ref(n, s, true);
    for (const o of [1, 2, 3]) g[o].push(E.runHeadless(c, { order: o }).len / r.len - 1);
  }
  out.orders.push({ n, exact: n <= 13, first: stat(g[1]), second: stat(g[2]), third: stat(g[3]) });
  console.log('orders', JSON.stringify(out.orders.at(-1)));
}
for (const bc of ['loop', 'depot', 'path']) {
  const g = [];
  for (let s = 1; s <= 25; s++) {
    const c = E.randomCities(10, s), r = ref(10, s, bc !== 'path');
    g.push(E.runHeadless(c, { bc }).len / r.len - 1);
  }
  out.bcs.push({ bc, n: 10, ...stat(g) });
  console.log('bc', JSON.stringify(out.bcs.at(-1)));
}
for (const n of [20, 30, 50]) {
  const trials = n <= 30 ? 12 : 6, a = [], b = [], wa = [], wb = [];
  for (let s = 1; s <= trials; s++) {
    const c = E.randomCities(n, s), r = ref(n, s, true);
    const x = E.runHeadless(c, {}), y = E.runHeadless(c, { multilevel: true });
    a.push(x.len / r.len - 1); b.push(y.len / r.len - 1); wa.push(x.work); wb.push(y.work);
  }
  out.multilevel.push({ n, single: stat(a), multi: stat(b), workRatio: +(mean(wb) / mean(wa)).toFixed(2) });
  console.log('multi', JSON.stringify(out.multilevel.at(-1)));
}
for (const [EI, fade] of [[0, true], [0.00002, false], [0.0001, false], [0.00002, true], [0.0001, true]]) {
  const g = [];
  for (let s = 1; s <= 25; s++) g.push(E.runHeadless(E.randomCities(10, s), { EI, EIfade: fade }).len / ref(10, s, true).len - 1);
  out.stiffness.push({ EI, fade, ...stat(g) });
  console.log('EI', JSON.stringify(out.stiffness.at(-1)));
}
require('fs').writeFileSync(__dirname + '/results.json', JSON.stringify(out, null, 1));
