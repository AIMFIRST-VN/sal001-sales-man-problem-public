// Collect every benchmark into src/results2.json for the page.
const fs = require('fs'), dir = __dirname;
const I = require('./instances.json'), R = require('./lkh.json');
const key = (n, s) => `${n}/${s}`, lkh = {};
R.forEach(r => (lkh[key(r.n, r.seed)] = r));
const rows = {};
const add = (method, n, seed, len, ms) => {
  const r = (rows[method] ||= {})[n] ||= { gaps: [], ms: [] };
  r.gaps.push(len / lkh[key(n, seed)].len - 1); r.ms.push(ms);
};
R.forEach(r => add('LKH (10 runs)', r.n, r.seed, r.len, r.ms));
if (fs.existsSync(dir + '/classic.json')) for (const r of require('./classic.json')) {
  if (r.christofides) add('Christofides', r.n, r.seed, r.christofides.len, r.christofides.ms);
  add('OR-Tools guided local search (2 s)', r.n, r.seed, r.ortools.len, r.ortools.ms);
}
for (const f of fs.readdirSync(dir).filter(f => f.startsWith('cmp-') && f.endsWith('.jsonl')))
  for (const l of fs.readFileSync(dir + '/' + f, 'utf8').split('\n').filter(Boolean)) {
    const x = JSON.parse(l); add(x.method, x.n, x.seed, x.len, x.ms);
  }
const out = {};
for (const [m, byN] of Object.entries(rows)) {
  out[m] = {};
  for (const [n, r] of Object.entries(byN)) {
    const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
    out[m][n] = { gap: +(100 * mean(r.gaps)).toFixed(2), ms: Math.round(mean(r.ms)), k: r.gaps.length };
  }
}
const clusters = {};
for (const f of fs.readdirSync(dir).filter(f => f.startsWith('cluster-')))
  for (const l of fs.readFileSync(dir + '/' + f, 'utf8').split('\n').filter(l => l.startsWith('{'))) {
    const x = JSON.parse(l); (clusters[x.label] ||= {})[x.n] = { gap: x.gap, ms: x.ms };
  }
const variants = fs.existsSync(dir + '/variants.json') ? require('./variants.json') : null;
fs.writeFileSync(dir + '/../src/results2.json', JSON.stringify({ compare: out, clusters, variants }, null, 1));
const ns = [10, 20, 50, 100, 200, 500];
console.log('method'.padEnd(36) + ns.map(n => ('n=' + n).padStart(17)).join(''));
for (const [m, v] of Object.entries(out).sort((a, b) => (a[1][100]?.gap ?? 99) - (b[1][100]?.gap ?? 99)))
  console.log(m.padEnd(36) + ns.map(n => (v[n] ? `${v[n].gap.toFixed(1)}% ${v[n].ms}ms` : '-').padStart(17)).join(''));
for (const [m, v] of Object.entries(clusters)) console.log(m.padEnd(36) + ns.map(n => (v[n] ? `${v[n].gap.toFixed(1)}% ${v[n].ms}ms` : '-').padStart(17)).join(''));
