// Prize-collecting (unequal weights) and walls (forbidden straight lines), exact checks at n = 10.
const E = require('../src/engine.js');
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
function distToPolygon(p, poly) {
  let best = Infinity;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length], ex = b[0] - a[0], ey = b[1] - a[1], L2 = ex * ex + ey * ey;
    const u = L2 ? Math.max(0, Math.min(1, ((p[0] - a[0]) * ex + (p[1] - a[1]) * ey) / L2)) : 0;
    best = Math.min(best, dist(p, [a[0] + u * ex, a[1] + u * ey]));
  }
  return best;
}
// Energy of a configuration: counterweight T lifts with the loop length, every unreached weight hangs short by its distance.
function energyOf(c, w, T, visit) {
  const sub = visit.map(i => c[i]), hk = sub.length >= 3 ? E.heldKarp(sub) : { order: sub.map((_, i) => i), len: sub.length === 2 ? 2 * dist(sub[0], sub[1]) : 0 };
  const poly = hk.order.map(i => sub[i]);
  let e = T * hk.len;
  c.forEach((p, i) => { if (!visit.includes(i)) e += w[i] * distToPolygon(p, poly); });
  return e;
}

const out = { prize: [], walls: [] };
const T1 = 0.3;
for (let s = 1; s <= 20; s++) {
  const c = E.randomCities(10, s), r = E.rng(s * 77);
  const w = c.map(() => +(0.05 + 0.6 * r()).toFixed(2));
  const sim = E.makeSim(c, { order: 3, weights: w, T1 });
  while (!sim.done) E.step(sim);
  const visit = c.map((p, i) => i).filter(i => E.nearestOnChain(sim.loop, true, c[i]).d < 0.01);
  const eg = energyOf(c, w, T1, visit);
  let best = Infinity, bestSet = null;
  for (let m = 1; m < 1 << 10; m++) {
    const v = [...Array(10).keys()].filter(i => m & (1 << i));
    if (v.length < 3) continue;
    const e = energyOf(c, w, T1, v);
    if (e < best) { best = e; bestSet = v; }
  }
  out.prize.push({ seed: s, gap: eg / best - 1, visited: visit.length, optVisited: bestSet.length, sameSet: visit.join() === bestSet.join() });
}
for (let s = 1; s <= 20; s++) {
  const c = E.randomCities(10, s), med = E.geometricMedian(c), r = E.rng(s * 91), walls = [];
  const opt = E.heldKarp(c).order;
  for (let tries = 0; walls.length < 2 && tries < 500; tries++) {
    // a wall straight across one edge of the wall-free optimum, so it has to change
    const e = Math.floor(r() * 10), p = c[opt[e]], q = c[opt[(e + 1) % 10]], f = 0.3 + 0.4 * r();
    const x = p[0] + f * (q[0] - p[0]), y = p[1] + f * (q[1] - p[1]), a = Math.atan2(q[1] - p[1], q[0] - p[0]) + Math.PI / 2, L = 0.3;
    const w = [x - L / 2 * Math.cos(a), y - L / 2 * Math.sin(a), x + L / 2 * Math.cos(a), y + L / 2 * Math.sin(a)];
    const mid = [(w[0] + w[2]) / 2, (w[1] + w[3]) / 2];
    if (dist(mid, med) < 0.12 || walls.some(v => E.segmentsCross([v[0], v[1]], [v[2], v[3]], [w[0], w[1]], [w[2], w[3]])) || c.some(p => distToPolygon(p, [[w[0], w[1]], [w[2], w[3]]]) < 0.02)) continue;
    walls.push(w);
  }
  const dm = E.geodesicMatrix(c, walls), ref = E.heldKarp(c, true, dm);
  const run = E.runHeadless(c, { order: Number(process.env.ORDER || 2), walls });
  const lenG = E.routeLength(c, run.order, true, dm);
  const naive = E.heldKarp(c); // optimum if the walls were ignored, then forced around them
  out.walls.push({ seed: s, gap: lenG / ref.len - 1, ignoreWallsGap: E.routeLength(c, naive.order, true, dm) / ref.len - 1, walls });
}
const m = (a, k) => a.reduce((x, y) => x + y[k], 0) / a.length;
console.log('prize-collecting: mean energy gap', (100 * m(out.prize, 'gap')).toFixed(2) + '%', 'exact optimum', out.prize.filter(x => x.gap < 1e-6).length + '/20', 'same city set', out.prize.filter(x => x.sameSet).length + '/20', 'visited avg', m(out.prize, 'visited').toFixed(1), 'vs opt', m(out.prize, 'optVisited').toFixed(1));
console.log('walls: mean gap', (100 * m(out.walls, 'gap')).toFixed(2) + '%', 'optimal', out.walls.filter(x => x.gap < 1e-6).length + '/20', '| plain TSP tour walked around walls:', (100 * m(out.walls, 'ignoreWallsGap')).toFixed(2) + '%');
require('fs').writeFileSync(__dirname + '/variants.json', JSON.stringify(out));
