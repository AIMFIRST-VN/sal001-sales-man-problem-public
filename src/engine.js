// Gravity TSP engine: a chain on a table, pulled taut by a counterweight (tension T),
// with a weight hanging through a hole at every city. Each city string ends in a
// frictionless ring that slides along the chain, so it pulls on the chain's nearest
// point. The chain settles where the gravitational potential energy
//   E = T * L(chain) + g * sum_i m_i * dist(city_i, chain)
// is minimal. Lowering the counterweight (T high -> low) anneals from the Varignon
// point (geometric median) out to a route through every hole.
//
// Model order (how much nonlinearity the structure has):
//   1  linear: linear springs, every city tied to a fixed bead -> one equilibrium
//   2  second order: linear springs, but rings slide (forces follow the deformed shape)
//   3  third order: constant-tension cable (large displacement) + sliding rings + shaking
// Boundary conditions:
//   loop   closed chain, all joints free            -> classic TSP tour
//   depot  closed chain, bead 0 fixed on city 0     -> tour from a fixed depot
//   path   open chain, ends fixed on cities 0 and 1 -> shortest path 0 -> ... -> 1

function rng(seed) {
  let s = (seed >>> 0) || 1;
  return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}

function gauss(r) {
  return Math.sqrt(-2 * Math.log(r() || 1e-12)) * Math.cos(2 * Math.PI * r());
}

function randomCities(n, seed) {
  const r = rng(seed * 2654435761);
  for (let k = 0; k < 5; k++) r();
  const c = [];
  for (let i = 0; i < n; i++) c.push([0.08 + 0.84 * r(), 0.08 + 0.84 * r()]);
  return c;
}

// Varignon frame: the knot of strings with weights m_i settles at the weighted geometric median.
function geometricMedian(c, w) {
  w = w || c.map(() => 1);
  let x = 0, y = 0, W = 0;
  c.forEach((p, i) => { x += w[i] * p[0]; y += w[i] * p[1]; W += w[i]; });
  x /= W; y /= W;
  for (let it = 0; it < 200; it++) {
    let nx = 0, ny = 0, s = 0;
    c.forEach((p, i) => {
      const d = Math.hypot(p[0] - x, p[1] - y) || 1e-9;
      nx += (w[i] * p[0]) / d; ny += (w[i] * p[1]) / d; s += w[i] / d;
    });
    x = nx / s; y = ny / s;
  }
  return [x, y];
}

const DEFAULTS = {
  order: 3, bc: "loop", contact: false, walls: [], grooves: null, grooveDepth: 0.5, grooveWidth: 0.02, mg: 1, weights: null, EI: 0, EIfade: true,
  T0: null, T1: 0.12, r0: 0.05, maxSub: 40, steps: 4000, settle: 600, dt: 0.0025, shake: 0.0006, beadsPerCity: 5,
  seed: 7, initLoop: null,
};

function makeSim(cities, opts = {}) {
  const o = Object.assign({}, DEFAULTS, opts);
  const n = cities.length;
  const w = o.weights || cities.map(() => 1);
  if (o.T0 == null) o.T0 = 0.35 * w.reduce((a, b) => a + b, 0);
  const M = Math.max(30, o.beadsPerCity * n);
  const closed = o.bc !== "path";
  const med = geometricMedian(cities, w);
  // Fixed mounts: bead index -> city index.
  const pins = o.bc === "depot" ? [[0, 0]] : o.bc === "path" ? [[0, 0], [M - 1, 1]] : [];
  let loop;
  if (o.initLoop) {
    loop = resample(o.initLoop, M, closed);
  } else if (o.bc === "path") {
    const a = cities[0], b = cities[1];
    loop = [];
    for (let i = 0; i < M; i++) {
      const u = i / (M - 1);
      // a shallow bow through the median, so the chain starts near the Varignon point
      const k = 4 * u * (1 - u);
      loop.push([(1 - u) * a[0] + u * b[0] + k * (med[0] - (a[0] + b[0]) / 2), (1 - u) * a[1] + u * b[1] + k * (med[1] - (a[1] + b[1]) / 2)]);
    }
  } else {
    loop = [];
    for (let i = 0; i < M; i++) {
      const a = (2 * Math.PI * i) / M;
      loop.push([med[0] + o.r0 * Math.cos(a), med[1] + o.r0 * Math.sin(a)]);
    }
  }
  const pinned = new Set(pins.map(p => p[1]));
  for (const [b, c] of pins) loop[b] = cities[c].slice();
  // 1st order: every free city is tied to a fixed bead, chosen by its angle around the median.
  let attach = null;
  if (o.order === 1) {
    attach = cities.map((c, i) => {
      if (pinned.has(i)) return -1;
      const t = ((Math.atan2(c[1] - med[1], c[0] - med[0]) + 2 * Math.PI) % (2 * Math.PI)) / (2 * Math.PI);
      return Math.min(M - 2, Math.max(1, Math.round(t * M) % M));
    });
  }
  return { cities, w, loop, M, closed, pins, pinned, median: med, attach, opts: o, k: 0, T: o.T0, rand: rng(o.seed), done: false };
}

function tensionAt(sim) {
  const { T0, T1, steps } = sim.opts;
  return T0 * Math.pow(T1 / T0, Math.min(1, sim.k / steps));
}

// Nearest point on the chain: segment index j, fraction u, distance d, point q.
function nearestOnChain(loop, closed, p) {
  const M = loop.length, S = closed ? M : M - 1;
  let best = { j: 0, u: 0, d: Infinity, q: loop[0] };
  for (let j = 0; j < S; j++) {
    const a = loop[j], b = loop[(j + 1) % M];
    const ex = b[0] - a[0], ey = b[1] - a[1];
    const L2 = ex * ex + ey * ey;
    let u = L2 > 0 ? ((p[0] - a[0]) * ex + (p[1] - a[1]) * ey) / L2 : 0;
    u = u < 0 ? 0 : u > 1 ? 1 : u;
    const qx = a[0] + u * ex, qy = a[1] + u * ey;
    const d = Math.hypot(p[0] - qx, p[1] - qy);
    if (d < best.d) best = { j, u, d, q: [qx, qy] };
  }
  return best;
}

// Same, but only near segment `hint` (the chain moves little between steps).
function nearestNear(loop, closed, p, hint, W) {
  const M = loop.length, S = closed ? M : M - 1;
  let best = { j: 0, u: 0, d: Infinity, q: loop[0] };
  for (let o = -W; o <= W; o++) {
    let j = hint + o;
    if (closed) j = ((j % M) + M) % M; else if (j < 0 || j >= S) continue;
    const a = loop[j], b = loop[(j + 1) % M];
    const ex = b[0] - a[0], ey = b[1] - a[1];
    const L2 = ex * ex + ey * ey;
    let u = L2 > 0 ? ((p[0] - a[0]) * ex + (p[1] - a[1]) * ey) / L2 : 0;
    u = u < 0 ? 0 : u > 1 ? 1 : u;
    const qx = a[0] + u * ex, qy = a[1] + u * ey;
    const d = Math.hypot(p[0] - qx, p[1] - qy);
    if (d < best.d) best = { j, u, d, q: [qx, qy] };
  }
  return best;
}

function cumulative(loop, closed) {
  const M = loop.length, S = closed ? M : M - 1, cum = [0];
  for (let i = 0; i < S; i++) {
    const a = loop[i], b = loop[(i + 1) % M];
    cum.push(cum[i] + Math.hypot(b[0] - a[0], b[1] - a[1]));
  }
  return cum;
}

// Redistribute beads evenly by arc length; bead 0 (and the last bead of an open chain) stay put.
function resample(loop, M, closed) {
  const n = loop.length, cum = cumulative(loop, closed), L = cum[cum.length - 1];
  if (L < 1e-9) return Array.from({ length: M }, (_, i) => loop[Math.min(n - 1, i)].slice());
  const out = [];
  let j = 0;
  for (let i = 0; i < M; i++) {
    const s = closed ? (L * i) / M : (L * i) / (M - 1);
    while (j < cum.length - 2 && cum[j + 1] < s) j++;
    const a = loop[j], b = loop[(j + 1) % n];
    const seg = cum[j + 1] - cum[j];
    const u = seg > 0 ? Math.min(1, (s - cum[j]) / seg) : 0;
    out.push([a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])]);
  }
  return out;
}

// One annealing step = one counterweight level. Explicit integration is only stable
// when the time step is small against the chain's stiffness (tension T over bead
// spacing h, or the spring constant), so the step is split into substeps.
function step(sim) {
  const { opts, closed, M } = sim;
  const T = (sim.T = tensionAt(sim));
  const h = Math.max(1e-5, cumulative(sim.loop, closed).at(-1) / M);
  let stiff = opts.order === 3 ? (2.5 * T) / h : (4 * T * M) / 2.5;
  if (opts.contact) stiff += (40 * T) / h;
  const n = Math.min(opts.maxSub, Math.max(1, Math.ceil(opts.dt * stiff)));
  for (let s = 0; s < n; s++) substep(sim, opts.dt / n, T, n);
  sim.k++;
  if (!sim.attach && sim.k % 10 === 0) sim.loop = resample(sim.loop, M, closed);
  if (sim.k >= opts.steps + opts.settle) sim.done = true;
}

function substep(sim, dt, T, nsub) {
  const { cities, opts, closed, M } = sim;
  const loop = sim.loop;
  const F = new Float64Array(2 * M);
  // Links. 3rd order: counterweight gives constant tension T (energy T * length).
  // 1st/2nd order: linear springs (energy k/2 * sum of squared link lengths).
  const kH = (T * M) / 2.5;
  const S = closed ? M : M - 1;
  for (let i = 0; i < S; i++) {
    const k = (i + 1) % M, a = loop[i], b = loop[k];
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const d = Math.hypot(dx, dy);
    if (d < 1e-12) continue;
    const fx = opts.order === 3 ? (T * dx) / d : kH * dx, fy = opts.order === 3 ? (T * dy) / d : kH * dy;
    F[2 * i] += fx; F[2 * i + 1] += fy;
    F[2 * k] -= fx; F[2 * k + 1] -= fy;
  }
  // Rotational stiffness at the joints (EI): discrete beam, 4th difference of bead positions.
  // EI = 0 means every joint rotates freely. With EIfade the stiffness relaxes during annealing.
  const EI = opts.EI * (opts.EIfade ? Math.max(0, 1 - sim.k / opts.steps) : 1);
  if (EI > 0) {
    const h = Math.max(1e-3, cumulative(loop, closed).at(-1) / M), kb = EI / (h * h * h);
    const lo = closed ? 0 : 2, hi = closed ? M : M - 2;
    for (let i = lo; i < hi; i++) {
      const a = loop[(i - 2 + M) % M], b = loop[(i - 1 + M) % M], c = loop[i], d = loop[(i + 1) % M], e = loop[(i + 2) % M];
      F[2 * i] -= kb * (a[0] - 4 * b[0] + 6 * c[0] - 4 * d[0] + e[0]);
      F[2 * i + 1] -= kb * (a[1] - 4 * b[1] + 6 * c[1] - 4 * d[1] + e[1]);
    }
  }
  // Self-contact: the chain cannot pass through itself. Beads that are far apart along
  // the chain but close on the table push each other apart (spatial hash, so O(M)).
  if (opts.contact) {
    const h = cumulative(loop, closed).at(-1) / M, rc = 1.2 * h, kc = 40 * T / Math.max(h, 1e-4);
    const cell = new Map(), key = (x, y) => x * 73856093 ^ y * 19349663;
    for (let i = 0; i < M; i++) {
      const k = key(Math.floor(loop[i][0] / rc), Math.floor(loop[i][1] / rc));
      (cell.get(k) || cell.set(k, []).get(k)).push(i);
    }
    for (let i = 0; i < M; i++) {
      const cx = Math.floor(loop[i][0] / rc), cy = Math.floor(loop[i][1] / rc);
      for (let ox = -1; ox <= 1; ox++) for (let oy = -1; oy <= 1; oy++) {
        const list = cell.get(key(cx + ox, cy + oy));
        if (!list) continue;
        for (const j of list) {
          if (j <= i) continue;
          let gap = Math.abs(i - j);
          if (closed) gap = Math.min(gap, M - gap);
          if (gap < 3) continue;
          const dx = loop[i][0] - loop[j][0], dy = loop[i][1] - loop[j][1], d = Math.hypot(dx, dy);
          if (d >= rc || d < 1e-12) continue;
          const f = (kc * (rc - d)) / d;
          F[2 * i] += f * dx; F[2 * i + 1] += f * dy;
          F[2 * j] -= f * dx; F[2 * j + 1] -= f * dy;
        }
      }
    }
  }
  // Fabric: grooves carved into the table along candidate edges (a learned heat map, or
  // k-nearest neighbours as a stand-in). Inside a groove a bead is pulled to its centre line.
  // The grooves flatten out as the counterweight comes down, so the final tour is pure length.
  if (opts.grooves) {
    const depth = opts.grooveDepth * Math.max(0, 1 - sim.k / opts.steps), wg = opts.grooveWidth;
    if (depth > 0) for (let i = 0; i < M; i++) {
      const p = loop[i];
      let bd = wg, bq = null;
      for (const g of opts.grooves) {
        const ex = g[2] - g[0], ey = g[3] - g[1], L2 = ex * ex + ey * ey;
        const u = Math.max(0, Math.min(1, ((p[0] - g[0]) * ex + (p[1] - g[1]) * ey) / L2));
        const qx = g[0] + u * ex, qy = g[1] + u * ey, d = Math.hypot(p[0] - qx, p[1] - qy);
        if (d < bd) { bd = d; bq = [qx, qy]; }
      }
      if (bq && bd > 1e-9) {
        const f = (depth * T) / wg;
        F[2 * i] += (f * (bq[0] - p[0])) / bd; F[2 * i + 1] += (f * (bq[1] - p[1])) / bd;
      }
    }
  }
  // Hanging weights: each pulls toward its hole with force m_i * g.
  const eps = 0.004;
  cities.forEach((c, i) => {
    if (sim.pinned.has(i)) return;
    if (sim.attach) {
      // 1st order: linear spring from the hole to its fixed bead.
      const b = sim.attach[i], s = 20 * opts.mg * sim.w[i];
      F[2 * b] += s * (c[0] - loop[b][0]); F[2 * b + 1] += s * (c[1] - loop[b][1]);
      return;
    }
    const full = !sim.hint || sim.k % 20 === 0 || M < 60;
    const nb = full ? nearestOnChain(loop, closed, c) : nearestNear(loop, closed, c, sim.hint[i], 8);
    (sim.hint ||= new Int32Array(cities.length))[i] = nb.j;
    if (nb.d < 1e-12) return;
    const f = opts.mg * sim.w[i] * Math.min(1, nb.d / eps);
    const ux = ((c[0] - nb.q[0]) / nb.d) * f, uy = ((c[1] - nb.q[1]) / nb.d) * f;
    const k = (nb.j + 1) % M;
    F[2 * nb.j] += (1 - nb.u) * ux; F[2 * nb.j + 1] += (1 - nb.u) * uy;
    F[2 * k] += nb.u * ux; F[2 * k + 1] += nb.u * uy;
  });
  // Overdamped motion (heavy friction), with a little table shaking that fades out.
  const shake = opts.order < 3 ? 0 : (opts.shake * Math.max(0, 1 - sim.k / opts.steps)) / Math.sqrt(nsub);
  // A bead may not move further than a fraction of the bead spacing per step, or it hops
  // past its neighbours and the chain tangles (a numerical artefact, not physics).
  const maxMove = Math.min(0.004, 0.3 * cumulative(loop, closed).at(-1) / M);
  for (let i = 0; i < M; i++) {
    let mx = dt * F[2 * i], my = dt * F[2 * i + 1];
    const m = Math.hypot(mx, my);
    if (m > maxMove) { mx *= maxMove / m; my *= maxMove / m; }
    const nx = loop[i][0] + mx + (shake ? shake * gauss(sim.rand) : 0);
    const ny = loop[i][1] + my + (shake ? shake * gauss(sim.rand) : 0);
    // Walls are rigid: a bead may not move if that would push one of its links through a wall.
    if (opts.walls.length) {
      const p = [nx, ny], prev = loop[(i - 1 + M) % M], next = loop[(i + 1) % M];
      const before = linkHits(opts.walls, loop[i], prev, next, i, M, closed);
      if (linkHits(opts.walls, p, prev, next, i, M, closed) > before) continue;
    }
    loop[i][0] = nx; loop[i][1] = ny;
  }
  for (const [b, c] of sim.pins) loop[b] = cities[c].slice();
}

function segmentsCross(a, b, c, d) {
  const o = (p, q, r) => (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0]);
  return o(a, b, c) * o(a, b, d) < 0 && o(c, d, a) * o(c, d, b) < 0;
}

function linkHits(walls, p, prev, next, i, M, closed) {
  let k = 0;
  for (const w of walls) {
    const a = [w[0], w[1]], b = [w[2], w[3]];
    if ((closed || i > 0) && segmentsCross(p, prev, a, b)) k++;
    if ((closed || i < M - 1) && segmentsCross(p, next, a, b)) k++;
  }
  return k;
}

// Shortest distances between cities when walls block straight lines (visibility graph).
function geodesicMatrix(c, walls) {
  const nodes = c.map(p => p.slice()), pad = 0.004;
  for (const w of walls) {
    const dx = w[2] - w[0], dy = w[3] - w[1], L = Math.hypot(dx, dy), ux = dx / L, uy = dy / L;
    for (const [x, y, sgn] of [[w[0], w[1], -1], [w[2], w[3], 1]])
      for (const side of [-1, 1]) nodes.push([x + sgn * ux * pad - side * uy * pad, y + sgn * uy * pad + side * ux * pad]);
  }
  const N = nodes.length, D = nodes.map(() => new Float64Array(N).fill(Infinity));
  for (let i = 0; i < N; i++) {
    D[i][i] = 0;
    for (let j = i + 1; j < N; j++) {
      if (walls.some(w => segmentsCross(nodes[i], nodes[j], [w[0], w[1]], [w[2], w[3]]))) continue;
      D[i][j] = D[j][i] = Math.hypot(nodes[i][0] - nodes[j][0], nodes[i][1] - nodes[j][1]);
    }
  }
  for (let k = 0; k < N; k++) for (let i = 0; i < N; i++) for (let j = 0; j < N; j++)
    if (D[i][k] + D[k][j] < D[i][j]) D[i][j] = D[i][k] + D[k][j];
  return c.map((_, i) => c.map((_, j) => D[i][j]));
}

function energy(sim) {
  const L = cumulative(sim.loop, sim.closed).at(-1);
  let D = 0;
  sim.cities.forEach((c, i) => { if (!sim.pinned.has(i)) D += sim.w[i] * nearestOnChain(sim.loop, sim.closed, c).d; });
  return { L, D, E: sim.T * L + sim.opts.mg * D };
}

// Read the route off the chain: cities in the order their rings sit along it.
function tourFromLoop(sim) {
  const { cities, median } = sim;
  if (sim.attach) {
    const a = cities.map((c, i) => ({ i, b: sim.attach[i], t: Math.atan2(c[1] - median[1], c[0] - median[0]) }));
    for (const [b, c] of sim.pins) a[c].b = b;
    a.sort((x, y) => x.b - y.b || x.t - y.t);
    return a.map(x => x.i);
  }
  const cum = cumulative(sim.loop, sim.closed);
  const pos = cities.map((c, i) => {
    const nb = nearestOnChain(sim.loop, sim.closed, c);
    return { i, s: cum[nb.j] + nb.u * (cum[nb.j + 1] - cum[nb.j]) };
  });
  for (const [b, c] of sim.pins) pos[c].s = b === 0 ? -1 : Infinity;
  pos.sort((a, b) => a.s - b.s);
  return pos.map(p => p.i);
}

function routeLength(c, order, closed = true, dm = null) {
  let L = 0;
  const S = closed ? order.length : order.length - 1;
  for (let i = 0; i < S; i++) {
    const p = order[i], q = order[(i + 1) % order.length];
    L += dm ? dm[p][q] : Math.hypot(c[q][0] - c[p][0], c[q][1] - c[p][1]);
  }
  return L;
}

// Exact optimum by Held-Karp dynamic programming (fine up to ~13 cities).
// closed: tour through all cities; open: path from city 0 to city 1.
function heldKarp(c, closed = true, dm = null) {
  const n = c.length;
  const d = dm || c.map(a => c.map(b => Math.hypot(a[0] - b[0], a[1] - b[1])));
  // free cities: everything except 0 (and 1 for a path)
  const free = closed ? [...Array(n).keys()].slice(1) : [...Array(n).keys()].slice(2);
  const m = free.length, S = 1 << m;
  if (m === 0) return { order: closed ? [0] : [0, 1], len: closed ? 0 : d[0][1] };
  const dp = new Float64Array(S * m).fill(Infinity), par = new Int8Array(S * m).fill(-1);
  for (let j = 0; j < m; j++) dp[(1 << j) * m + j] = d[0][free[j]];
  for (let s = 1; s < S; s++) {
    for (let j = 0; j < m; j++) {
      const v = dp[s * m + j];
      if (!(s & (1 << j)) || v === Infinity) continue;
      for (let k = 0; k < m; k++) {
        if (s & (1 << k)) continue;
        const ns = s | (1 << k), nv = v + d[free[j]][free[k]];
        if (nv < dp[ns * m + k]) { dp[ns * m + k] = nv; par[ns * m + k] = j; }
      }
    }
  }
  const end = closed ? 0 : 1;
  let best = Infinity, last = -1;
  for (let j = 0; j < m; j++) {
    const v = dp[(S - 1) * m + j] + d[free[j]][end];
    if (v < best) { best = v; last = j; }
  }
  const order = [];
  let s = S - 1, j = last;
  while (j >= 0) { order.push(free[j]); const p = par[s * m + j]; s &= ~(1 << j); j = p; }
  order.push(0);
  order.reverse();
  if (!closed) order.push(1);
  return { order, len: best };
}

// 2-opt local search; for a path the two end cities stay at the ends.
function twoOpt(c, order, closed = true) {
  const o = order.slice(), n = o.length;
  const D = (i, j) => Math.hypot(c[o[i]][0] - c[o[j]][0], c[o[i]][1] - c[o[j]][1]);
  let improved = true;
  while (improved) {
    improved = false;
    for (let i = 0; i < n - 2; i++) {
      for (let j = i + 2; j < (closed ? n : n - 1); j++) {
        if (closed && i === 0 && j === n - 1) continue;
        const delta = D(i, j) + D(i + 1, (j + 1) % n) - D(i, i + 1) - D(j, (j + 1) % n);
        if (delta < -1e-12) {
          for (let a = i + 1, b = j; a < b; a++, b--) { const t = o[a]; o[a] = o[b]; o[b] = t; }
          improved = true;
        }
      }
    }
  }
  return o;
}

// Exact optimum when small enough, else the best of 40 random restarts of 2-opt.
function referenceRoute(c, closed = true) {
  if (c.length <= 13) return Object.assign(heldKarp(c, closed), { exact: true });
  let best = null;
  const r = rng(12345);
  for (let t = 0; t < 40; t++) {
    const mid = [...Array(c.length).keys()].slice(closed ? 1 : 2);
    for (let i = mid.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [mid[i], mid[j]] = [mid[j], mid[i]]; }
    const o = twoOpt(c, closed ? [0, ...mid] : [0, ...mid, 1], closed), L = routeLength(c, o, closed);
    if (!best || L < best.len) best = { order: o, len: L };
  }
  return Object.assign(best, { exact: false });
}

// Sub-trusses: group cities into clusters (k-means), hang a coarse chain on the cluster
// centres with weight = cluster size, then use its shape as the starting shape of the fine chain.
function kmeans(c, k, seed = 3) {
  const r = rng(seed);
  let cent = [];
  const idx = [...Array(c.length).keys()];
  for (let i = 0; i < k; i++) cent.push(c[idx.splice(Math.floor(r() * idx.length), 1)[0]].slice());
  let lab = c.map(() => 0);
  for (let it = 0; it < 30; it++) {
    lab = c.map(p => { let b = 0, bd = Infinity; cent.forEach((q, j) => { const d = (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2; if (d < bd) { bd = d; b = j; } }); return b; });
    const sum = cent.map(() => [0, 0, 0]);
    c.forEach((p, i) => { sum[lab[i]][0] += p[0]; sum[lab[i]][1] += p[1]; sum[lab[i]][2]++; });
    cent = sum.map((s, j) => (s[2] ? [s[0] / s[2], s[1] / s[2]] : cent[j]));
  }
  const size = cent.map((_, j) => lab.filter(l => l === j).length);
  const keep = size.map((s, j) => s > 0 ? j : -1).filter(j => j >= 0);
  return { centers: keep.map(j => cent[j]), sizes: keep.map(j => size[j]), labels: lab };
}

// Newtonian clustering: every city is a mass that attracts all others (softened 1/r^2,
// overdamped so nothing orbits). Bodies that touch merge into one at their centre of mass.
// Dense groups collapse first, so the clusters follow the density of the cities.
function gravityClusters(c, k, w) {
  let bodies = c.map((p, i) => ({ x: p[0], y: p[1], m: w ? w[i] : 1, members: [i] }));
  const soft = 0.01;
  let rMerge = 0.004;
  for (let it = 0; it < 20000 && bodies.length > k; it++) {
    const n = bodies.length, fx = new Float64Array(n), fy = new Float64Array(n);
    let closest = Infinity;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const dx = bodies[j].x - bodies[i].x, dy = bodies[j].y - bodies[i].y, r2 = dx * dx + dy * dy;
      closest = Math.min(closest, Math.sqrt(r2));
      const f = 1 / Math.pow(r2 + soft * soft, 1.5);
      fx[i] += bodies[j].m * f * dx; fy[i] += bodies[j].m * f * dy;
      fx[j] -= bodies[i].m * f * dx; fy[j] -= bodies[i].m * f * dy;
    }
    let maxF = 1e-12;
    for (let i = 0; i < n; i++) maxF = Math.max(maxF, Math.hypot(fx[i], fy[i]));
    const dt = (0.2 * Math.max(closest, rMerge)) / maxF;
    bodies.forEach((b, i) => { b.x += dt * fx[i]; b.y += dt * fy[i]; });
    // merge touching bodies, closest pairs first, until k bodies remain
    const pairs = [];
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const d = Math.hypot(bodies[j].x - bodies[i].x, bodies[j].y - bodies[i].y);
      if (d < rMerge) pairs.push([d, i, j]);
    }
    pairs.sort((a, b) => a[0] - b[0]);
    const gone = new Set();
    let count = n;
    for (const [, i, j] of pairs) {
      if (count <= k || gone.has(i) || gone.has(j)) continue;
      const a = bodies[i], b = bodies[j], m = a.m + b.m;
      a.x = (a.x * a.m + b.x * b.m) / m; a.y = (a.y * a.m + b.y * b.m) / m; a.m = m;
      a.members.push(...b.members); gone.add(j); count--;
    }
    bodies = bodies.filter((_, i) => !gone.has(i));
  }
  const labels = new Array(c.length);
  bodies.forEach((b, j) => b.members.forEach(i => (labels[i] = j)));
  // the cluster node sits at the centroid of its cities, not where the collapse left it
  const centers = bodies.map(b => { let x = 0, y = 0; b.members.forEach(i => { x += c[i][0]; y += c[i][1]; }); return [x / b.members.length, y / b.members.length]; });
  return { centers, sizes: bodies.map(b => b.members.length), labels };
}

// Recursive: clusters of clusters until the coarsest level has at most ~12 nodes.
function solveLevels(cities, weights, opts) {
  const n = cities.length, W = weights.reduce((a, b) => a + b, 0);
  let init = null, work = 0;
  if (n > 14) {
    const k = Math.max(4, Math.round(n / (opts.clusterSize || 5)));
    const km = opts.clusterer === "gravity" ? gravityClusters(cities, k, weights) : kmeans(cities, k);
    const sizes = km.centers.map((_, j) => weights.reduce((a, w, i) => a + (km.labels[i] === j ? w : 0), 0));
    const sub = solveLevels(km.centers, sizes, opts);
    init = sub.sim.loop; work += sub.work;
  }
  const o = Object.assign({}, opts, { bc: "loop", weights, initLoop: init });
  if (init) { o.T0 = 0.08 * W; o.steps = opts.fineSteps || 2000; }
  const sim = makeSim(cities, o);
  while (!sim.done) step(sim);
  return { sim, work: work + sim.k * n };
}

function runHeadless(cities, opts = {}) {
  let sim, work;
  if (opts.multilevel) ({ sim, work } = solveLevels(cities, cities.map(() => 1), opts));
  else { sim = makeSim(cities, opts); while (!sim.done) step(sim); work = sim.k * cities.length; }
  const order = tourFromLoop(sim);
  return { sim, order, len: routeLength(cities, order, sim.closed), work };
}

if (typeof module !== "undefined") {
  module.exports = { rng, randomCities, geometricMedian, makeSim, step, energy, tourFromLoop, routeLength, heldKarp, twoOpt, referenceRoute, runHeadless, nearestOnChain, kmeans, gravityClusters, solveLevels, geodesicMatrix, segmentsCross };
}
