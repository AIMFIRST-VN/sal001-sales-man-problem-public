const E = require('../src/engine.js'), { crossings } = require('./crossings.js');
const I = require('./instances.json'), R = require('./lkh.json');
const cfg = JSON.parse(process.argv[2]), lo = +(process.argv[3] || 20), hi = +(process.argv[4] || 100);
let chainX = 0, cnt = 0, gap = 0, t = Date.now();
I.forEach((x, i) => {
  if (x.n < lo || x.n > hi) return;
  const r = E.runHeadless(x.cities, cfg); cnt++; gap += r.len / R[i].len - 1;
  chainX += crossings(r.sim.loop, r.sim.loop.map((_, i) => i)) > 0;
});
console.log(JSON.stringify(cfg).padEnd(44), 'self-crossing', (chainX + '/' + cnt).padEnd(6), 'mean gap', (100 * gap / cnt).toFixed(1) + '%', Math.round((Date.now() - t) / cnt) + 'ms/inst');
