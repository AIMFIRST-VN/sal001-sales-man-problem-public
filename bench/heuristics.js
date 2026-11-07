// Classical tour-construction and local-search heuristics, for comparison with the chain.
const { twoOpt, routeLength } = require('../src/engine.js');
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

function nearestNeighbour(c) {
  const n = c.length, used = new Uint8Array(n), o = [0];
  used[0] = 1;
  for (let k = 1; k < n; k++) {
    const p = c[o[k - 1]];
    let b = -1, bd = Infinity;
    for (let j = 0; j < n; j++) if (!used[j]) { const d = dist(p, c[j]); if (d < bd) { bd = d; b = j; } }
    o.push(b); used[b] = 1;
  }
  return o;
}

// Greedy edge matching: take the shortest edges that keep degree <= 2 and close no early cycle.
function greedyEdge(c) {
  const n = c.length, E = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) E.push([dist(c[i], c[j]), i, j]);
  E.sort((a, b) => a[0] - b[0]);
  const deg = new Uint8Array(n), par = [...Array(n).keys()], adj = c.map(() => []);
  const find = x => (par[x] === x ? x : (par[x] = find(par[x])));
  let taken = 0;
  for (const [, i, j] of E) {
    if (deg[i] > 1 || deg[j] > 1) continue;
    const a = find(i), b = find(j);
    if (a === b && taken < n - 1) continue;
    par[a] = b; deg[i]++; deg[j]++; adj[i].push(j); adj[j].push(i);
    if (++taken === n) break;
  }
  const o = [0];
  let prev = -1, cur = 0;
  while (o.length < n) { const nx = adj[cur][0] !== prev ? adj[cur][0] : adj[cur][1]; o.push(nx); prev = cur; cur = nx; }
  return o;
}

// Or-opt: move chains of 1-3 cities to a better place, alternating with 2-opt until stable.
function orOpt(c, order) {
  let o = order.slice(), improved = true;
  const n = o.length;
  while (improved) {
    improved = false;
    for (let len = 1; len <= 3; len++) {
      for (let i = 0; i < n; i++) {
        const seg = []; for (let k = 0; k < len; k++) seg.push(o[(i + k) % n]);
        const prev = o[(i - 1 + n) % n], next = o[(i + len) % n];
        const gain = dist(c[prev], c[seg[0]]) + dist(c[seg[len - 1]], c[next]) - dist(c[prev], c[next]);
        const rest = o.filter(v => !seg.includes(v));
        let best = 1e-12, bi = -1, rev = false;
        for (let j = 0; j < rest.length; j++) {
          const a = c[rest[j]], b = c[rest[(j + 1) % rest.length]], base = dist(a, b);
          const d1 = gain - (dist(a, c[seg[0]]) + dist(c[seg[len - 1]], b) - base);
          const d2 = gain - (dist(a, c[seg[len - 1]]) + dist(c[seg[0]], b) - base);
          if (d1 > best) { best = d1; bi = j; rev = false; }
          if (d2 > best) { best = d2; bi = j; rev = true; }
        }
        if (bi >= 0) {
          const s = rev ? seg.slice().reverse() : seg;
          o = [...rest.slice(0, bi + 1), ...s, ...rest.slice(bi + 1)];
          improved = true;
        }
      }
    }
    if (improved) o = twoOpt(c, o);
  }
  return o;
}

module.exports = { nearestNeighbour, greedyEdge, orOpt, routeLength };

// Endgame tablebase: slide a window of k consecutive cities along the tour, solve each window
// exactly (Held-Karp path with both ends fixed) and splice in the perfect sub-route.
function tablebase(c, order, k = 9) {
  const { heldKarp } = require('../src/engine.js');
  let o = order.slice(), improved = true;
  const n = o.length;
  while (improved) {
    improved = false;
    for (let i = 0; i < n; i++) {
      const idx = []; for (let t = 0; t < k; t++) idx.push(o[(i + t) % n]);
      const sub = [idx[0], idx[k - 1], ...idx.slice(1, k - 1)].map(v => c[v]);
      const cur = routeLength(c, idx, false), best = heldKarp(sub, false);
      if (best.len < cur - 1e-12) {
        const map = [idx[0], idx[k - 1], ...idx.slice(1, k - 1)];
        const path = best.order.map(j => map[j]);
        for (let t = 0; t < k; t++) o[(i + t) % n] = path[t];
        improved = true;
      }
    }
  }
  return o;
}
module.exports.tablebase = tablebase;
