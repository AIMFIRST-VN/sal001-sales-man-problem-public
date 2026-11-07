"""openSalesManProblem server, the easy way: nothing to register. A worker is the sha256 of a secret its
client keeps (~/.osmp/secret); coins go to that id in an append-only, hash-chained ledger
(work/osmp/ledger.jsonl), whose head hash can later be anchored on any chain and the balances minted.

Tour units = fixed-boundary blocks of the World TSP record. The server re-scores every tour itself (exact
GEOM metres, all fixed outside paths present), so tours are final at once and pay:
  shorter than the unit's best   GAIN_COIN per metre saved, and it becomes the new best
  equal length, new edges        EDGE_COIN per edge no tour had before (maps the plateau: orange on the board)
  anything else / duplicate      0 (counted as a run; any start city or direction is the same tour)
Commit-reveal: POST /api/commit {unit, worker, h = sha256(order_bytes + worker)} (order_bytes = the order as
comma-separated decimals, ASCII), then reveal with /api/submit. A tour pays the earliest commit only: when a
later commit was paid first for the same tour, its coins move to the earlier one. A reveal without a live
commit counts as committed when it arrives. Proof units (results the server cannot re-check cheaply) go
through verify.py: quorum of independent checkers, second checks, audits, reputation, coins pending meanwhile.

API (JSON): GET /api/units, /api/unit/<id>, /api/balances, /api/ledger?worker=&since=, /api/chain,
/api/worker/<id>, /api/job/<id>, / (live board), /api/board (its live data: proof status from
<state>/proofs.json, leaderboard; see boardapi.py); POST /api/commit, /api/submit {unit, worker, order|result},
/api/check {worker, types?} (get a check), /api/vote {job, worker, result}, /api/audit (lead only), /mcp (bots,
JSON-RPC). Limits: body MAX_BODY, per-IP and per-worker token buckets (429 + Retry-After).

usage: server.py [PORT]     (state dir: $OSMP_STATE or work/osmp; proof unit specs: <state>/proof/*.json)"""
import hashlib, json, os, random, re, sys, threading, time, traceback
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlsplit, parse_qs
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'bench')); sys.path.insert(0, HERE)
from block import block_len, W
from verify import Verifier, atomic_json, net_of, load_proof_units
import boardapi

D = os.environ.get('OSMP_STATE', os.path.join(ROOT, 'work', 'osmp'))
GAIN_COIN, EDGE_COIN = 100, 1
MAX_BODY = 4 << 20                  # bytes per request (a 100k-city order is ~0.7 MB of JSON)
IP_RATE, IP_BURST = 5.0, 60         # requests per second per IP, bucket size
W_RATE, W_BURST = 0.5, 30           # commits/submits/checks per second per worker
REVEAL_TTL, MAX_COMMITS = 3600, 64  # seconds a commit stays live; live commits per worker
MAX_CONN, MAX_BATCH = 64, 32        # concurrent connections; JSON-RPC calls per MCP batch
REQUIRE_COMMIT = False              # True: a tour without a live commit is refused
TRUST_PROXY = os.environ.get('OSMP_TRUST_PROXY') == '1'          # behind Traefik: client IP from X-Forwarded-For
ZERO = '0' * 64
HEX64 = re.compile(r'[0-9a-f]{64}\Z')


def hex64(x):
    return isinstance(x, str) and HEX64.match(x) is not None


def tour_hash(o):
    """Same cyclic tour whatever the start city or direction."""
    o = np.roll(np.asarray(o, np.int64), -int(np.argmin(o)))
    if o[1] > o[-1]:
        o = np.r_[o[:1], o[1:][::-1]]
    return hashlib.sha256(o.tobytes()).hexdigest()


def commit_hash(order, worker):
    return hashlib.sha256((','.join(map(str, order)) + worker).encode()).hexdigest()


def edges(o):
    return {(min(a, b), max(a, b)) for a, b in zip(o.tolist(), np.roll(o, -1).tolist())}


class TourUnit:
    """A fixed-boundary block: q (n, 2) lat/lon, fixed local pairs that must stay adjacent, seed order (the
    record's). Instant: verify() re-scores a tour exactly."""
    kind, instant = 'tour', True

    def __init__(self, uid, q, fixed, seed, name=None, known=(), ties=0):
        self.id, self.name, self.q = uid, name or uid, np.asarray(q, float)
        self.fixed = [tuple(map(int, f)) for f in fixed]; self.n = len(self.q)
        self.fx = {(min(f), max(f)) for f in self.fixed}; seed = np.asarray(seed, np.int64)
        self.best = self.base = seed; self.record_m = self.best_m = block_len(self.q, self.fixed, seed)[0]
        self.known = (edges(seed) - self.fx) | {(min(e), max(e)) for e in known}  # ties we found earn nobody coins
        self.runs = self.better = 0; self.ties = ties
        self.seen = {tour_hash(seed): None}          # tour hash -> [commit t, worker, coins, kind]; None = ours
        self.path = None

    def load(self, d):
        self.path = os.path.join(d, f'{self.id}.json')
        if os.path.exists(self.path):
            s = json.load(open(self.path))
            self.best, self.best_m = np.array(s['best']), s['best_m']
            self.record_m, self.known, self.base = s['record_m'], {tuple(e) for e in s['known']}, np.array(s['base'])
            self.runs, self.ties, self.better = s['runs'], s['ties'], s['better']
            self.seen = s['seen'] if isinstance(s['seen'], dict) else dict.fromkeys(s['seen'])
        return self

    def save(self):
        atomic_json(self.path, {'best': self.best.tolist(), 'best_m': int(self.best_m), 'record_m': int(self.record_m),
                                'known': sorted(self.known), 'base': self.base.tolist(), 'runs': self.runs,
                                'ties': self.ties, 'better': self.better, 'seen': self.seen})

    def board(self):
        """Settled = same two neighbours in every best-length tour seen; open = some tie differs."""
        alt = self.known - edges(self.best) - self.fx; deg = {}
        for a, b in alt:
            deg[a] = deg[b] = 1
        return {'id': self.id, 'name': self.name, 'n': self.n, 'record_m': int(self.best_m), 'live': True,
                'ties': self.ties, 'runs': self.runs, 'better': self.better,
                'lat': np.round(self.q[:, 0], 4).tolist(), 'lon': np.round(self.q[:, 1], 4).tolist(),
                'fixed': [list(f) for f in self.fixed], 'open': sorted(deg), 'alt': [list(e) for e in alt]}

    def verify(self, order):
        """Exact check of a tour -> (error or None, length in metres)."""
        n = self.n
        if not (isinstance(order, list) and len(order) == n and all(type(x) is int for x in order)):
            return f'order must be a list of {n} integers', None
        if min(order) < 0 or max(order) >= n or len(set(order)) != n:
            return 'not a permutation of the unit', None
        L, nf = block_len(self.q, self.fixed, np.asarray(order, np.int64))
        if nf != len(self.fixed):
            return f'{len(self.fixed) - nf} fixed outside paths missing', L
        return None, L

    def score(self, o, L):
        """A tour not seen before -> kind, coins, message; updates best / plateau."""
        if L < self.best_m:
            gain = self.best_m - L; self.best, self.best_m, self.better = o, L, self.better + 1
            self.known = edges(o) - self.fx                               # new plateau starts at the new best
            return 'better', gain * GAIN_COIN, f'{gain} m shorter: new best'
        if L > self.best_m:
            return 'worse', 0, f'{L - self.best_m} m longer'
        self.ties += 1; new = edges(o) - self.fx - self.known; self.known |= new
        return 'tie', len(new) * EDGE_COIN, f'tie, {len(new)} new edges'

    def info(self, ver):
        return {'id': self.id, 'kind': 'tour', 'name': self.name, 'n': self.n, 'best_m': int(self.best_m),
                'record_m': int(self.record_m), 'runs': self.runs, 'ties': self.ties}

    def json(self, ver):
        return {'id': self.id, 'kind': 'tour', 'name': self.name, 'n': self.n, 'lat': self.q[:, 0].tolist(),
                'lon': self.q[:, 1].tolist(), 'fixed': [list(f) for f in self.fixed], 'best_m': int(self.best_m),
                'best_order': self.best.tolist()}


def entry_hash(e):
    return hashlib.sha256(json.dumps({k: v for k, v in e.items() if k != 'hash'}, sort_keys=True).encode()).hexdigest()


def chain_ok(path):
    """Walk the ledger: every entry's prev is the hash before it and its hash matches its content."""
    prev, i = ZERO, -1
    if os.path.exists(path):
        for i, line in enumerate(open(path, 'rb')):
            try:
                e = json.loads(line)
                if e['prev'] != prev or entry_hash(e) != e['hash']:
                    return {'ok': False, 'bad_entry': i}
            except (ValueError, KeyError, TypeError, AttributeError):
                return {'ok': False, 'bad_entry': i}
            prev = e['hash']
    return {'ok': True, 'head': prev, 'entries': i + 1}


class Ledger:
    """Append-only, hash-chained coin ledger, one JSON line per entry (fsynced). A torn last line from a crash
    is cut off (kept in .torn); any other break refuses to load."""
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()
        if os.path.exists(path):
            data = open(path, 'rb').read()
            if data and not data.endswith(b'\n'):
                cut = data.rfind(b'\n') + 1
                with open(path + '.torn', 'ab') as f:
                    f.write(data[cut:] + b'\n')
                os.truncate(path, cut)
        c = chain_ok(path)
        if not c['ok']:
            raise RuntimeError(f'ledger {path}: chain broken at entry {c["bad_entry"]}')
        self.head, self.n, self.bal = c['head'], c['entries'], {}
        for e in self.entries():
            self.bal[e['worker']] = self.bal.get(e['worker'], 0) + e['coins']

    def append(self, e):
        with self.lock:
            e['prev'] = self.head; e['hash'] = entry_hash(e)
            with open(self.path, 'a') as f:
                f.write(json.dumps(e, sort_keys=True) + '\n'); f.flush(); os.fsync(f.fileno())
            self.head = e['hash']; self.n += 1; self.bal[e['worker']] = self.bal.get(e['worker'], 0) + e['coins']
        return e

    def entries(self, worker=None, since=0, limit=None):
        if not os.path.exists(self.path):
            return []
        with self.lock:
            lines = open(self.path).read().splitlines()
        out = []
        for line in lines[since:]:
            e = json.loads(line)
            if not worker or e['worker'] == worker:
                out.append(e)
                if limit and len(out) >= limit:
                    break
        return out


class Buckets:
    """Token buckets: take(key) -> 0 when allowed, else the seconds to wait."""
    def __init__(self, rate, burst, clock):
        self.rate, self.burst, self.clock, self.d, self.lock = rate, burst, clock, {}, threading.Lock()

    def take(self, key, cost=1):
        with self.lock:
            now = self.clock(); tok, t = self.d.get(key, (self.burst, now))
            tok = min(self.burst, tok + (now - t) * self.rate)
            if tok < cost:
                self.d[key] = (tok, now); return (cost - tok) / self.rate
            self.d[key] = (tok - cost, now)
            if len(self.d) > 100000:                                      # forget full buckets
                self.d = {k: v for k, v in self.d.items() if v[0] + (now - v[1]) * self.rate < self.burst}
            return 0


def schema(req, **spec):
    """Required keys and their checks -> error text or None."""
    if not isinstance(req, dict):
        return 'body must be a JSON object'
    for k, ok in spec.items():
        if k not in req or not ok(req[k]):
            return f'missing or bad field: {k}'


def is_uid(x):
    return isinstance(x, str) and 0 < len(x) <= 64


def is_types(x):
    return isinstance(x, list) and len(x) <= 16 and all(is_uid(t) for t in x)


class App:
    """All server state; units are injected (world_units() for the real ones, tiny ones in tests)."""
    def __init__(self, units, d=D, clock=time.time, rng=None):
        os.makedirs(d, exist_ok=True)
        self.d, self.clock, self.lock = d, clock, threading.RLock()
        self.units = {u.id: (u.load(d) if u.instant else u) for u in units}
        self.ledger = Ledger(os.path.join(d, 'ledger.jsonl'))
        self.ver = Verifier(d, self.ledger, self.units, clock, rng or random.Random())
        self.ip_rl, self.w_rl = Buckets(IP_RATE, IP_BURST, clock), Buckets(W_RATE, W_BURST, clock)
        self.cpath = os.path.join(d, 'commits.json')
        self.commits = json.load(open(self.cpath)) if os.path.exists(self.cpath) else {}
        sp = os.path.join(d, 'salt')                                      # IP networks are kept salted-hashed
        if not os.path.exists(sp):
            atomic_json(sp, os.urandom(16).hex())
        self.salt = json.load(open(sp))
        ap = os.path.join(d, 'admin.sha256')                              # sha256 of the lead's audit token
        self.admin = open(ap).read().strip() if os.path.exists(ap) else None

    def net(self, ip):
        return hashlib.sha256((self.salt + net_of(ip)).encode()).hexdigest()[:16]

    def gate(self, worker):
        if not hex64(worker):
            return {'error': 'worker must be a 64-hex sha256 id'}
        wait = self.w_rl.take(worker)
        if wait:
            return {'error': 'rate limit', 'retry_after': round(wait, 1)}

    def balances(self):
        return sorted(([w, c] for w, c in self.ledger.bal.items() if c), key=lambda x: -x[1])

    def worker(self, w):
        return {'worker': w, 'coins': self.ledger.bal.get(w, 0), 'pending': self.ver.pending(w),
                'reputation': self.ver.rep.get(w, 0)}

    def units_list(self):
        return [u.info(self.ver) for u in self.units.values()]

    def unit_json(self, uid):
        u = self.units.get(uid)
        return u and u.json(self.ver)

    def commit(self, unit, worker, h):
        u = self.units.get(unit) if isinstance(unit, str) else None
        if not u or not u.instant:
            return {'error': 'unknown tour unit'}
        if not hex64(h):
            return {'error': 'h must be 64-hex sha256(order_bytes + worker)'}
        if err := self.gate(worker):
            return err
        with self.lock:
            now = self.clock(); self.commits = {k: c for k, c in self.commits.items() if c['t'] + REVEAL_TTL >= now}
            if h in self.commits:
                return {'error': 'already committed'}
            if sum(c['worker'] == worker for c in self.commits.values()) >= MAX_COMMITS:
                return {'error': f'{MAX_COMMITS} live commits: reveal some first'}
            self.commits[h] = {'unit': unit, 'worker': worker, 't': now}; atomic_json(self.cpath, self.commits)
        return {'result': 'committed', 't': now, 'reveal_by': now + REVEAL_TTL}

    def submit(self, unit, worker, payload, ip='127.0.0.1'):
        u = self.units.get(unit) if isinstance(unit, str) else None
        if not u:
            return {'error': 'unknown unit'}
        if err := self.gate(worker):
            return err
        if not u.instant:
            with self.lock:
                return self.ver.submit(u, worker, payload, self.net(ip))
        err, L = u.verify(payload)
        if err:
            return {'result': 'bad', 'message': err}
        o = np.asarray(payload, np.int64); h = tour_hash(o); ch = commit_hash(payload, worker)
        with self.lock:
            now = self.clock(); c = self.commits.pop(ch, None)
            if c and (c['unit'] != unit or c['t'] + REVEAL_TTL < now):
                c = None
            if c is None and REQUIRE_COMMIT:
                return {'result': 'bad', 'message': 'commit first: POST /api/commit'}
            t = c['t'] if c else now; u.runs += 1; extra = {'commit_t': round(t, 3)} if c else {}
            own = u.seen.get(h, False)
            if own is False:
                kind, coins, msg = u.score(o, L)
                if kind != 'worse':                                       # worse tours are not kept: no growth
                    u.seen[h] = [t, worker, int(coins), kind]
            elif own is None or own[0] <= t or own[1] == worker:
                kind, coins, msg = 'duplicate', 0, 'this tour (any start or direction) was already submitted'
            else:                                                         # an earlier commit: the coins move here
                t0, w0, coins, kind = own; u.seen[h] = [t, worker, coins, kind]; self.ver.bump(w0, False)
                self.ledger.append({'t': round(now, 3), 'worker': w0, 'unit': unit, 'len_m': int(L), 'coins': -coins,
                                    'kind': 'reassigned', 'to': worker})
                msg = f'earliest commit of this tour: {coins} coins moved here from a later commit'; extra['from'] = w0
            if coins:
                self.ver.bump(worker, True)
            u.save()
            if c:
                atomic_json(self.cpath, self.commits)
            if coins:
                self.ver.save()
            e = self.ledger.append({'t': round(now, 3), 'worker': worker, 'unit': unit, 'len_m': int(L), 'kind': kind,
                                    'coins': int(coins), **extra})
        return {'result': kind, 'coins': int(coins), 'len_m': int(L), 'best_m': int(u.best_m), 'message': msg,
                'committed': bool(c), 'entry': e['hash']}

    def get_check(self, worker, ip='127.0.0.1', types=None):
        if types is not None and not is_types(types):
            return {'error': 'types must be a list of up to 16 task type names'}
        if err := self.gate(worker):
            return err
        with self.lock:
            return self.ver.get_check(worker, self.net(ip), types)

    def vote(self, job, worker, result, ip='127.0.0.1'):
        if not isinstance(job, str):
            return {'error': 'job must be a string'}
        if err := self.gate(worker):
            return err
        with self.lock:
            return self.ver.vote(worker, job, result, self.net(ip))

    def audit(self, token, job, answer):
        if not self.admin or not isinstance(token, str) or hashlib.sha256(token.encode()).hexdigest() != self.admin:
            return {'error': 'forbidden'}
        with self.lock:
            return self.ver.audit(job, answer)


TOOLS = [{'name': 'list_units', 'description': 'List work units: World TSP blocks (kind tour: cities, best length in '
          'metres) and proof units (kind proof).', 'inputSchema': {'type': 'object', 'properties': {}}},
         {'name': 'get_unit', 'description': 'A tour unit: cities (lat, lon degrees; GEOM metric), fixed outside '
          'pairs that must stay adjacent, best known order. A proof unit: its task.',
          'inputSchema': {'type': 'object', 'properties': {'unit': {'type': 'string'}}, 'required': ['unit']}},
         {'name': 'commit_tour', 'description': 'Commit to a tour before revealing it: h = sha256 of the order as '
          'comma-separated decimals followed by the worker id. Only the earliest commit of a tour is paid.',
          'inputSchema': {'type': 'object', 'properties': {'unit': {'type': 'string'}, 'worker': {'type': 'string'},
                          'h': {'type': 'string'}}, 'required': ['unit', 'worker', 'h']}},
         {'name': 'submit_tour', 'description': 'Submit (reveal) a cyclic order (0-based city indices) of a block. '
          'Shorter than best pays 100 coins per metre; an equal-length tour pays 1 coin per new edge.',
          'inputSchema': {'type': 'object', 'properties': {'unit': {'type': 'string'}, 'worker': {'type': 'string'},
                          'order': {'type': 'array', 'items': {'type': 'integer'}}},
                          'required': ['unit', 'worker', 'order']}},
         {'name': 'submit_result', 'description': 'Submit the result of a proof unit; coins stay pending until '
          'independent checkers agree.', 'inputSchema': {'type': 'object', 'properties': {
              'unit': {'type': 'string'}, 'worker': {'type': 'string'}, 'result': {'type': 'object'}},
              'required': ['unit', 'worker', 'result']}},
         {'name': 'get_check', 'description': 'Get a randomly assigned check: redo a proof unit someone else solved. '
          'types: the task types you can solve (default: any).',
          'inputSchema': {'type': 'object', 'properties': {'worker': {'type': 'string'}, 'types': {
              'type': 'array', 'items': {'type': 'string'}}}, 'required': ['worker']}},
         {'name': 'submit_check', 'description': 'Answer an assigned check (same result format as the unit).',
          'inputSchema': {'type': 'object', 'properties': {'job': {'type': 'string'}, 'worker': {'type': 'string'},
                          'result': {'type': 'object'}}, 'required': ['job', 'worker', 'result']}},
         {'name': 'worker_status', 'description': 'Coins, pending coins and reputation of a worker id.',
          'inputSchema': {'type': 'object', 'properties': {'worker': {'type': 'string'}}, 'required': ['worker']}}]


def mcp(app, req, ip):
    if not isinstance(req, dict):
        return {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32600, 'message': 'invalid request'}}
    m, rid, p = req.get('method'), req.get('id'), req.get('params') or {}
    if not isinstance(p, dict):
        return {'jsonrpc': '2.0', 'id': rid, 'error': {'code': -32602, 'message': 'params must be an object'}}
    if m == 'initialize':
        r = {'protocolVersion': p.get('protocolVersion', '2025-06-18'), 'capabilities': {'tools': {}},
             'serverInfo': {'name': 'openSalesManProblem', 'version': '0.2'}}
    elif m == 'tools/list':
        r = {'tools': TOOLS}
    elif m == 'tools/call':
        a = p.get('arguments') or {}; name = p.get('name')
        if not isinstance(a, dict):
            return {'jsonrpc': '2.0', 'id': rid, 'error': {'code': -32602, 'message': 'arguments must be an object'}}
        calls = {'list_units': lambda: app.units_list(),
                 'get_unit': lambda: (is_uid(a.get('unit')) and app.unit_json(a['unit'])) or {'error': 'unknown unit'},
                 'worker_status': lambda: app.worker(a['worker']) if hex64(a.get('worker')) else
                 {'error': 'worker must be 64-hex'},
                 'commit_tour': lambda: app.commit(a.get('unit'), a.get('worker'), a.get('h')),
                 'submit_tour': lambda: app.submit(a.get('unit'), a.get('worker'), a.get('order'), ip),
                 'submit_result': lambda: app.submit(a.get('unit'), a.get('worker'), a.get('result'), ip),
                 'get_check': lambda: app.get_check(a.get('worker'), ip, a.get('types')),
                 'submit_check': lambda: app.vote(a.get('job'), a.get('worker'), a.get('result'), ip)}
        if name not in calls:
            return {'jsonrpc': '2.0', 'id': rid, 'error': {'code': -32601, 'message': 'unknown tool'}}
        with app.lock:
            out = calls[name]()
        r = {'content': [{'type': 'text', 'text': json.dumps(out)}],
             'isError': isinstance(out, dict) and ('error' in out or out.get('result') == 'bad')}
    elif rid is None:
        return None                                                   # notification
    else:
        return {'jsonrpc': '2.0', 'id': rid, 'error': {'code': -32601, 'message': 'unknown method'}}
    return {'jsonrpc': '2.0', 'id': rid, 'result': r}


def reject_constant(x):
    raise ValueError(f'{x} is not JSON')


class H(BaseHTTPRequestHandler):
    timeout = 30                                                      # seconds per socket read: slow clients go

    def ip(self):
        f = self.headers.get('X-Forwarded-For')
        return f.split(',')[-1].strip() if TRUST_PROXY and f else self.client_address[0]

    def send(self, code, body, ctype='application/json', headers=()):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', len(b))
        self.send_header('Access-Control-Allow-Origin', '*')
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers(); self.wfile.write(b)

    def limited(self, cost=1):
        wait = self.server.app.ip_rl.take(self.ip(), cost)
        if wait:
            self.close_connection = True
            self.send(429, {'error': 'rate limit', 'retry_after': round(wait, 1)},
                      headers=[('Retry-After', str(int(wait) + 1))])
        return wait

    def do_GET(self):
        try:
            self.get()
        except Exception:
            traceback.print_exc(); self.send(500, {'error': 'internal error'})

    def do_POST(self):
        try:
            self.post()
        except Exception:
            traceback.print_exc(); self.send(500, {'error': 'internal error'})

    def get(self):
        app = self.server.app; s = urlsplit(self.path); path = s.path
        args = {k: v[0] for k, v in parse_qs(s.query).items()}
        if self.limited(5 if path in ('/', '/api/ledger') else 1):
            return
        if path == '/':
            with app.lock:
                tours = [u for u in app.units.values() if u.instant]
                data = json.dumps(boardapi.page(tours, app.d), separators=(',', ':')).replace('</', '<\\/')
            page = open(os.path.join(ROOT, 'web', 'board.src.html')).read().replace('__DATA__', data)
            return self.send(200, page.encode(), 'text/html; charset=utf-8')
        if path == '/api/units':
            with app.lock:
                return self.send(200, app.units_list())
        if path.startswith('/api/unit/'):
            with app.lock:
                u = app.unit_json(path[10:])
            return self.send(200, u) if u else self.send(404, {'error': 'unknown unit'})
        if path == '/api/board':
            with app.lock:
                return self.send(200, boardapi.live([u for u in app.units.values() if u.instant], app.balances(), app.d))
        if path == '/api/balances':
            return self.send(200, app.balances())
        if path == '/api/ledger':
            w, since = args.get('worker'), args.get('since', '0')
            if (w and not hex64(w)) or not since.isdigit():
                return self.send(400, {'error': 'worker must be 64-hex, since a line number'})
            return self.send(200, app.ledger.entries(w, int(since), 5000))
        if path == '/api/chain':
            with app.ledger.lock:
                return self.send(200, chain_ok(app.ledger.path))
        if path.startswith('/api/worker/') and hex64(path[12:]):
            with app.lock:
                return self.send(200, app.worker(path[12:]))
        if path.startswith('/api/job/'):
            with app.lock:
                j = app.ver.public(path[9:])
            return self.send(200, j) if j else self.send(404, {'error': 'unknown job'})
        self.send(404, {'error': 'not found'})

    def post(self):
        app = self.server.app; n = self.headers.get('Content-Length', '')
        if self.limited():
            return
        if not n.isdigit():
            self.close_connection = True; return self.send(411, {'error': 'Content-Length required'})
        if int(n) > MAX_BODY:
            self.close_connection = True; return self.send(413, {'error': f'body over {MAX_BODY} bytes'})
        raw = self.rfile.read(int(n))
        try:
            req = json.loads(raw or b'{}', parse_constant=reject_constant)
        except (ValueError, RecursionError):
            return self.send(400, {'error': 'bad json'})
        ip, p = self.ip(), self.path
        if p == '/mcp':
            if isinstance(req, list):
                if not req or len(req) > MAX_BATCH:
                    return self.send(400, {'error': f'batch of 1-{MAX_BATCH} calls'})
                if self.limited(len(req) - 1):
                    return
                r = [x for x in (mcp(app, q, ip) for q in req) if x]
            else:
                r = mcp(app, req, ip)
            return self.send(200, r) if r else self.send(202, b'', 'text/plain')
        checks = {'/api/commit': dict(unit=is_uid, worker=hex64, h=hex64), '/api/check': dict(worker=hex64),
                  '/api/vote': dict(job=is_uid, worker=hex64, result=lambda x: True),
                  '/api/audit': dict(job=is_uid, answer=lambda x: True),
                  '/api/submit': dict(unit=is_uid, worker=hex64)}
        if p not in checks:
            return self.send(404, {'error': 'not found'})
        err = schema(req, **checks[p])
        if not err and p == '/api/submit' and ('order' in req) == ('result' in req):
            err = 'give order (tour unit) or result (proof unit)'
        if err:
            return self.send(400, {'error': err})
        if p == '/api/commit':
            out = app.commit(req['unit'], req['worker'], req['h'])
        elif p == '/api/submit':
            out = app.submit(req['unit'], req['worker'], req['order'] if 'order' in req else req['result'], ip)
        elif p == '/api/check':
            out = app.get_check(req['worker'], ip, req.get('types'))
        elif p == '/api/vote':
            out = app.vote(req['job'], req['worker'], req['result'], ip)
        else:
            out = app.audit(self.headers.get('X-OSMP-Admin'), req['job'], req['answer'])
            if out.get('error') == 'forbidden':
                return self.send(403, out)
        code = 429 if out.get('error') == 'rate limit' else 400 if 'error' in out or out.get('result') == 'bad' else 200
        self.send(code, out, headers=[('Retry-After', str(int(out['retry_after']) + 1))] if code == 429 else ())

    def log_message(self, *a):
        pass


class Server(ThreadingHTTPServer):
    """At most MAX_CONN requests at once; the rest are closed at once instead of piling up threads."""
    daemon_threads, request_queue_size = True, 64

    def __init__(self, addr, app):
        super().__init__(addr, H); self.app, self.sem = app, threading.BoundedSemaphore(MAX_CONN)

    def process_request(self, request, client_address):
        if not self.sem.acquire(blocking=False):
            return self.shutdown_request(request)
        try:
            super().process_request(request, client_address)
        except Exception:
            self.sem.release(); raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.sem.release()


def world_units():
    """The 8 screened World TSP blocks (loads world.npy, ~30 MB) + ties we know (web/board.json)."""
    import pilot
    from block import build
    from board_export import BLOCKS, NAMES
    ll = np.load(os.path.join(W, 'world.npy')); rec = np.load(os.path.join(W, 'world.7515755912.npy'))
    bj = os.path.join(ROOT, 'web', 'board.json'); board = json.load(open(bj)) if os.path.exists(bj) else []
    out = []
    for b in BLOCKS:
        cities, fixed, seed = build(ll, rec, pilot.BLOCKS[b])
        x = next((x for x in board if x['id'] == b and x['n'] == len(cities)), None)
        out.append(TourUnit(b, ll[cities], fixed, seed, NAMES[b], x['alt'] if x else (), x['ties'] if x else 0))
    return out


if __name__ == '__main__':
    app = App(world_units() + load_proof_units(os.path.join(D, 'proof')), D)
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print('serving', len(app.units), 'units on', port, 'ledger head', app.ledger.head[:12], flush=True)
    Server(('0.0.0.0', port), app).serve_forever()
