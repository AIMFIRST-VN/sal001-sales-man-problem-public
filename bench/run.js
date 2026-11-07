// node bench/run.js '<label>' '<json opts>' [maxN]  -> one JSON line per size: mean gap vs LKH, ms
const E = require('../src/engine.js');
const I = require('./instances.json'), R = require('./lkh.json');
const [label, json, maxN] = [process.argv[2], process.argv[3] || '{}', +(process.argv[4] || 200)];
const opts = JSON.parse(json), by = {};
I.forEach((x, i) => {
  if (x.n > maxN) return;
  const t = Date.now(), r = E.runHeadless(x.cities, Object.assign({}, opts));
  (by[x.n] ||= []).push({ gap: r.len / R[i].len - 1, ms: Date.now() - t });
});
for (const n in by) {
  const a = by[n], m = k => a.reduce((s, v) => s + v[k], 0) / a.length;
  console.log(JSON.stringify({ label, n: +n, gap: +(100 * m('gap')).toFixed(2), ms: Math.round(m('ms')), opt: a.filter(v => v.gap < 1e-6).length + '/' + a.length }));
}
