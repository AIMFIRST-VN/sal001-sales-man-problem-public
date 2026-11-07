// Does a prior carved into the table help? kNN grooves, perfect (LKH) grooves, noisy grooves.
const E = require('../src/engine.js');
const I = require('./instances.json'), R = require('./lkh.json');
const which = process.argv[2], order = +(process.argv[3] || 2), maxN = +(process.argv[4] || 100);
const seg = (c, i, j) => [c[i][0], c[i][1], c[j][0], c[j][1]];
function knn(c, k) {
  const set = new Set();
  c.forEach((p, i) => c.map((q, j) => [Math.hypot(p[0] - q[0], p[1] - q[1]), j]).sort((a, b) => a[0] - b[0]).slice(1, k + 1).forEach(([, j]) => set.add(i < j ? `${i},${j}` : `${j},${i}`)));
  return [...set].map(s => s.split(',').map(Number));
}
const by = {};
I.forEach((x, idx) => {
  if (x.n < 20 || x.n > maxN) return;
  const c = x.cities, opt = R[idx].order, r = E.rng(x.seed * 13);
  let edges = null;
  if (which === 'knn3') edges = knn(c, 3);
  if (which === 'knn5') edges = knn(c, 5);
  if (which === 'oracle') edges = opt.map((v, i) => [v, opt[(i + 1) % opt.length]]);
  if (which === 'noisy') {
    // a realistic learned heat map: 80% of the true edges, plus as many wrong kNN edges
    const truth = new Set(opt.map((v, i) => { const w = opt[(i + 1) % opt.length]; return v < w ? `${v},${w}` : `${w},${v}`; }));
    const kept = [...truth].filter(() => r() < 0.8).map(s => s.split(',').map(Number));
    const wrong = knn(c, 5).filter(([a, b]) => !truth.has(`${a},${b}`)).sort(() => r() - 0.5).slice(0, kept.length);
    edges = [...kept, ...wrong];
  }
  const grooves = edges ? edges.map(([a, b]) => seg(c, a, b)) : null;
  const res = E.runHeadless(c, { order, grooves, multilevel: process.argv[5] === 'ml' });
  (by[x.n] ||= []).push(res.len / R[idx].len - 1);
});
console.log(which.padEnd(7), 'order', order, process.argv[5] || '', Object.entries(by).map(([n, a]) => `n=${n}: ${(100 * a.reduce((s, v) => s + v, 0) / a.length).toFixed(1)}%`).join('  '));
