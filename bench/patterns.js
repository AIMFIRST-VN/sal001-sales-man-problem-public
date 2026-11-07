// Structured instance families (n = 100), including semi-overlapping mixtures.
const E = require('../src/engine.js');
const clamp = v => Math.min(0.95, Math.max(0.05, v));
function gen(kind, seed, n = 100) {
  const r = E.rng(seed * 7919 + kind.length), g = () => Math.sqrt(-2 * Math.log(r() || 1e-9)) * Math.cos(2 * Math.PI * r());
  const pts = [], push = (x, y) => pts.push([clamp(x), clamp(y)]);
  const ring = (k, cx, cy, R, noise) => { for (let i = 0; i < k; i++) { const a = 2 * Math.PI * r(); push(cx + R * Math.cos(a) + noise * g(), cy + R * Math.sin(a) + noise * g()); } };
  const blob = (k, cx, cy, s) => { for (let i = 0; i < k; i++) push(cx + s * g(), cy + s * g()); };
  const line = (k, x1, y1, x2, y2, noise) => { for (let i = 0; i < k; i++) { const u = r(); push(x1 + u * (x2 - x1) + noise * g(), y1 + u * (y2 - y1) + noise * g()); } };
  const grid = (k, x0, y0, w) => { const m = Math.ceil(Math.sqrt(k)); for (let i = 0; i < k; i++) push(x0 + w * ((i % m) + 0.5) / m + 0.004 * g(), y0 + w * (Math.floor(i / m) + 0.5) / m + 0.004 * g()); };
  switch (kind) {
    case 'uniform': for (let i = 0; i < n; i++) push(0.08 + 0.84 * r(), 0.08 + 0.84 * r()); break;
    case 'ring': ring(n, 0.5, 0.5, 0.38, 0.01); break;
    case 'two-rings': ring(60, 0.5, 0.5, 0.4, 0.008); ring(40, 0.5, 0.5, 0.2, 0.008); break;
    case 'clusters': for (let c = 0; c < 6; c++) blob(n / 6 | 0, 0.15 + 0.7 * r(), 0.15 + 0.7 * r(), 0.035); while (pts.length < n) blob(1, 0.5, 0.5, 0.2); break;
    case 'grid': grid(n, 0.1, 0.1, 0.8); break;
    case 'lines': for (let k = 0; k < 4; k++) line(25, 0.1 + 0.8 * r(), 0.1 + 0.8 * r(), 0.1 + 0.8 * r(), 0.1 + 0.8 * r(), 0.006); break;
    case 'ring+clusters': ring(50, 0.5, 0.5, 0.33, 0.01); for (let c = 0; c < 3; c++) { const a = 2 * Math.PI * r(); blob(16 + (c === 0 ? 2 : 0), 0.5 + 0.33 * Math.cos(a), 0.5 + 0.33 * Math.sin(a), 0.05); } break;
    case 'grid+blob': grid(64, 0.1, 0.1, 0.8); blob(36, 0.35 + 0.3 * r(), 0.35 + 0.3 * r(), 0.07); break;
    case 'lines+clusters': for (let k = 0; k < 3; k++) line(20, 0.1 + 0.8 * r(), 0.1 + 0.8 * r(), 0.1 + 0.8 * r(), 0.1 + 0.8 * r(), 0.006); for (let c = 0; c < 4; c++) blob(10, 0.15 + 0.7 * r(), 0.15 + 0.7 * r(), 0.04); break;
  }
  return pts.slice(0, n);
}
const kinds = ['uniform', 'ring', 'two-rings', 'clusters', 'grid', 'lines', 'ring+clusters', 'grid+blob', 'lines+clusters'];
const out = [];
for (const kind of kinds) for (let s = 1; s <= 4; s++) out.push({ kind, n: 100, seed: s, cities: gen(kind, s) });
require('fs').writeFileSync(__dirname + '/patterns.json', JSON.stringify(out));
console.log(out.length, 'instances');
