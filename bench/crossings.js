const E = require('../src/engine.js');
const I = require('./instances.json'), R = require('./lkh.json');
function crossings(c, o) {
  const n = o.length, P = i => c[o[i % n]];
  const ccw = (a, b, d) => (d[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (d[0] - a[0]);
  let k = 0;
  for (let i = 0; i < n; i++) for (let j = i + 2; j < n; j++) {
    if (i === 0 && j === n - 1) continue;
    const a = P(i), b = P(i + 1), x = P(j), y = P(j + 1);
    if (ccw(a, b, x) * ccw(a, b, y) < 0 && ccw(x, y, a) * ccw(x, y, b) < 0) k++;
  }
  return k;
}
module.exports = { crossings };
if (require.main === module) {
  for (const cfg of JSON.parse(process.argv[2])) {
    let tot = 0, withX = 0, cnt = 0, gapX = 0, gapNoX = 0, nx = 0, nn = 0;
    I.forEach((x, i) => {
      if (x.n < 20 || x.n > 100) return;
      const r = E.runHeadless(x.cities, cfg), k = crossings(x.cities, r.order), g = r.len / R[i].len - 1;
      tot += k; cnt++; if (k) { withX++; gapX += g; nx++; } else { gapNoX += g; nn++; }
    });
    console.log(JSON.stringify(cfg), `tours with crossings ${withX}/${cnt}, mean crossings ${(tot / cnt).toFixed(1)}, gap with ${(100 * gapX / (nx || 1)).toFixed(1)}% vs without ${(100 * gapNoX / (nn || 1)).toFixed(1)}%`);
  }
}
