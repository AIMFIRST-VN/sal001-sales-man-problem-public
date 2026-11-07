"""Verification layer for results the server cannot re-check cheaply (proof units, see T3). Tours do not
come here: the server re-scores them exactly and they are final at once.

A proof result is held as a job, its coins pending:
  quorum        QUORUM checkers, picked at random by the server (never the submitter, never a worker that
                shares the submitter's or another checker's network), redo the unit without seeing the result;
                once QUORUM of their answers agree, that answer is final. Agreeing workers are paid and gain
                reputation; anyone who disagreed (the submitter included) is paid nothing and slashed.
                MAX_VOTES answers without a quorum -> disputed -> our audit queue decides.
  second check  SECOND_P of decided jobs get one more random checker later; a disagreement -> disputed -> audit.
  audit         AUDIT_P of decided jobs (and every dispute) go to work/osmp/audit.jsonl; the lead runs
                osmp/audit.py, whose verdict is final: coins paid on a wrong answer are clawed back (negative
                ledger entries, the ledger is append-only) and the workers slashed.
Reputation: +1 per agreed result or check (and per paying tour), slash r -> r // 2 - 5 when outvoted; workers
below 0 get no checks.

A unit type plugs in by subclassing ProofUnit and registering in PROOF_TYPES; verify() is the server's hook."""
import hashlib, ipaddress, json, math, os, random, re

QUORUM, MAX_VOTES = 3, 5            # agreeing checkers needed; answers collected before a job is disputed
SECOND_P, AUDIT_P = 0.075, 0.0075   # share of decided jobs that get a random second check / go to our audit
CHECK_COIN = 10                     # per agreeing check
ASSIGN_TTL, ASSIGN_MAX = 3600, 4    # seconds a checker has; open checks per worker
JOB_FILE = re.compile(r'j[0-9]+\.json\Z')


def atomic_json(path, obj):
    """Write-then-rename with fsync: a crash leaves the old or the new file, never half of one."""
    tmp = path + '.new'
    with open(tmp, 'w') as f:
        json.dump(obj, f, separators=(',', ':')); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(os.path.dirname(os.path.abspath(path)), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def net_of(ip):
    """Independence is judged per network (/24 IPv4, /48 IPv6): one person's sybils usually share it."""
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return str(ip)
    if a.version == 6 and a.ipv4_mapped:
        a = a.ipv4_mapped
    return str(ipaddress.ip_network(f'{a}/{24 if a.version == 4 else 48}', strict=False))


def geom(a, b):
    """GEOM metres between (lat, lon) degree pairs: bench/world_windows.geom in plain floats (clients need no numpy)."""
    A, B, d = math.radians(a[0]), math.radians(b[0]), math.radians(a[1]) - math.radians(b[1])
    q1 = math.cos(B) * math.sin(d); q2 = math.cos(A) * math.sin(B) - math.sin(A) * math.cos(B) * math.cos(d)
    q5 = math.sin(A) * math.sin(B) + math.cos(A) * math.cos(B) * math.cos(d)
    return int(6378388.0 * math.atan2(math.sqrt(q1 * q1 + q2 * q2), q5) + 1.0)


def solve_tiny_opt(task):
    """Optimal cyclic tour length of a tiny_opt task (Held-Karp over the directed GEOM matrix, exact integers)."""
    q = list(zip(task['lat'], task['lon'])); n = len(q)
    D = [[geom(a, b) for b in q] for a in q]
    if n < 3:
        return {'opt_m': sum(D[a][b] for a, b in zip(range(n), [*range(1, n), 0]))}
    m = n - 1; best = {(1 << i, i): D[0][i + 1] for i in range(m)}     # (set of cities 1.., last) -> shortest 0..last
    for S in sorted(range(1, 1 << m), key=lambda S: bin(S).count('1'))[m:]:
        for i in range(m):
            if S >> i & 1:
                R = S & ~(1 << i)
                best[S, i] = min(best[R, k] + D[k + 1][i + 1] for k in range(m) if R >> k & 1)
    return {'opt_m': min(best[(1 << m) - 1, i] + D[i + 1][0] for i in range(m))}


SOLVERS = {'tiny_opt': solve_tiny_opt}   # task type -> fn(task) -> result: the checker side of each proof unit type


def slash(r):
    return r // 2 - 5


class ProofUnit:
    """Base of units whose result is costly to check (T3: a Concorde branch-and-bound subproblem). A subclass
    gives task() (JSON the worker gets), check(result) (cheap shape check -> error text or None), canon(result)
    (the part independent workers must agree on, e.g. the optimal value) and audit(result) (the canonical answer
    computed the expensive way, run by the lead). verify() is the hook the server calls on every result. ptype is the
    task's 'type'; the worker side (what a checker runs on task()) goes in SOLVERS[ptype]."""
    kind, instant, quorum, coins, ptype = 'proof', False, QUORUM, 50, None

    def __init__(self, uid, name=None):
        self.id, self.name = uid, name or uid

    def verify(self, result):
        err = self.check(result)
        return (err, None) if err else (None, digest(self.canon(result)))

    def task(self):
        raise NotImplementedError

    def check(self, result):
        raise NotImplementedError

    def canon(self, result):
        return result

    def audit(self, result):
        raise NotImplementedError

    def info(self, ver):
        return {'id': self.id, 'kind': self.kind, 'name': self.name, 'status': ver.status(self.id),
                'coins': self.coins, 'quorum': self.quorum}

    def json(self, ver):
        return {**self.info(ver), 'task': self.task()}

    @classmethod
    def from_spec(cls, s):
        raise NotImplementedError


class TinyOptUnit(ProofUnit):
    """Reference proof unit: the optimal tour length of <= 10 GEOM cities (Held-Karp audit). Result {opt_m}."""
    ptype = 'tiny_opt'

    def __init__(self, uid, q, name=None):
        super().__init__(uid, name); self.q = [list(map(float, p)) for p in q]

    def task(self):
        return {'type': 'tiny_opt', 'lat': [p[0] for p in self.q], 'lon': [p[1] for p in self.q],
                'want': 'optimal cyclic tour length in GEOM metres as {"opt_m": int}'}

    def check(self, r):
        ok = isinstance(r, dict) and set(r) == {'opt_m'} and type(r['opt_m']) is int and 0 <= r['opt_m'] < 2 ** 53
        return None if ok else 'result must be {"opt_m": non-negative int}'

    def canon(self, r):
        return r['opt_m']

    def audit(self, result=None):
        return solve_tiny_opt(self.task())['opt_m']

    @classmethod
    def from_spec(cls, s):
        return cls(s['id'], list(zip(s['lat'], s['lon'])), s.get('name'))


PROOF_TYPES = {'tiny_opt': TinyOptUnit}


def load_proof_units(d):
    """Proof unit specs: <d>/*.json, each {"type": one of PROOF_TYPES, "id": ..., type fields}."""
    if not os.path.isdir(d):
        return []
    return [PROOF_TYPES[s['type']].from_spec(s) for s in (json.load(open(os.path.join(d, f)))
                                                          for f in sorted(os.listdir(d)) if f.endswith('.json'))]


class Verifier:
    """Jobs, check assignments, reputation, audit queue. Callers hold the server lock.
    Storage: one file per job, <d>/jobs/<job>.json (a proof certificate can be MBs: a vote rewrites only its
    job), reputation and the job counter in <d>/verifier.json. An old single <d>/jobs.json is split on start
    and kept as jobs.json.migrated."""
    def __init__(self, d, ledger, units, clock, rng=None):
        self.dir, self.meta, self.queue = (os.path.join(d, x) for x in ('jobs', 'verifier.json', 'audit.jsonl'))
        self.ledger, self.units, self.clock, self.rng = ledger, units, clock, rng or random.Random()
        self.quorum_max, self.second_p, self.audit_p = MAX_VOTES, SECOND_P, AUDIT_P
        os.makedirs(self.dir, exist_ok=True); old = os.path.join(d, 'jobs.json')
        if os.path.exists(old):                                     # migrate: job files, then the meta, then rename
            s = json.load(open(old))
            self.jobs, self.rep, self.seq = s.get('jobs', {}), s.get('rep', {}), s.get('seq', 0)
            self.dirty = set(self.jobs); self.save(); os.replace(old, old + '.migrated')
        else:
            m = json.load(open(self.meta)) if os.path.exists(self.meta) else {}
            self.rep, self.seq, self.dirty = m.get('rep', {}), m.get('seq', 0), set()
            self.jobs = {f[:-5]: json.load(open(os.path.join(self.dir, f)))
                         for f in os.listdir(self.dir) if JOB_FILE.match(f)}
        self.seq = max([self.seq] + [int(k[1:]) for k in self.jobs])  # a crash between job file and meta
        self.done = {j['unit']: k for k, j in self.jobs.items() if 'final' in j}

    def save(self):
        """Write the jobs touched since the last save, then the meta (reputation, counter)."""
        for k in sorted(self.dirty):
            atomic_json(os.path.join(self.dir, k + '.json'), self.jobs[k])
        self.dirty = set(); atomic_json(self.meta, {'rep': self.rep, 'seq': self.seq})

    def bump(self, w, ok):
        self.rep[w] = self.rep.get(w, 0) + 1 if ok else slash(self.rep.get(w, 0))

    def busy(self, uid):
        return any(j['unit'] == uid and j['status'] in ('open', 'disputed') for j in self.jobs.values())

    def status(self, uid):
        return 'done' if uid in self.done else 'busy' if self.busy(uid) else 'open'

    def submit(self, u, worker, result, net):
        err, dg = u.verify(result)
        if err:
            return {'result': 'bad', 'message': err}
        if uid_done := self.done.get(u.id):
            return {'result': 'duplicate', 'coins': 0, 'message': f'unit already decided (job {uid_done})'}
        if self.busy(u.id):
            return {'result': 'busy', 'coins': 0, 'message': 'a result for this unit is being verified'}
        self.seq += 1; jid = f'j{self.seq}'; now = self.clock()
        self.jobs[jid] = {'unit': u.id, 'submitter': worker, 'net': net, 'result': result, 'digest': dg,
                          'coins': u.coins, 'quorum': u.quorum, 't': now, 'status': 'open', 'votes': {},
                          'results': {}, 'nets': {}, 'assigned': {}, 'paid': {}, 'right': {}, 'second': None}
        self.dirty.add(jid)
        e = self.ledger.append({'t': round(now, 3), 'worker': worker, 'unit': u.id, 'job': jid, 'kind': 'pending',
                                'coins': 0, 'pending': u.coins})
        self.save()
        return {'result': 'pending', 'job': jid, 'coins': 0, 'pending': u.coins, 'entry': e['hash'],
                'message': f'held until {u.quorum} independent checkers agree'}

    def slots(self, j):
        if j['status'] == 'open':
            top = max([list(j['votes'].values()).count(d) for d in set(j['votes'].values())] or [0])
            return min(j['quorum'] - top, self.quorum_max - len(j['votes']))
        return 1 if j['second'] == 'want' else 0

    def expire(self, now):
        for k, j in self.jobs.items():
            for w in [w for w, a in j['assigned'].items() if a[0] < now]:
                del j['assigned'][w]; self.dirty.add(k)

    def get_check(self, worker, net, types=None):
        """A random open check for worker; types (task types the client can solve) narrows the choice."""
        now = self.clock(); self.expire(now)
        if self.rep.get(worker, 0) < 0:
            return {'job': None, 'message': 'reputation below 0: no checks (paying tours raise it)'}
        if sum(worker in j['assigned'] for j in self.jobs.values()) >= ASSIGN_MAX:
            return {'job': None, 'message': f'{ASSIGN_MAX} checks already open'}
        free = [k for k, j in sorted(self.jobs.items()) if worker != j['submitter'] and worker not in j['votes']
                and worker not in j['assigned'] and net != j['net'] and net not in j['nets'].values()
                and net not in [a[1] for a in j['assigned'].values()] and self.slots(j) > len(j['assigned'])
                and (types is None or self.units[j['unit']].ptype in types)]
        if not free:
            return {'job': None, 'message': 'no check for you right now'}
        jid = self.rng.choice(free); j = self.jobs[jid]; self.dirty.add(jid)
        j['assigned'][worker] = [now + ASSIGN_TTL, net]
        self.save()
        return {'job': jid, 'unit': j['unit'], 'task': self.units[j['unit']].task(), 'deadline': now + ASSIGN_TTL}

    def vote(self, worker, jid, result, net):
        j = self.jobs.get(jid); self.expire(self.clock())
        if not j or worker not in j['assigned']:
            return {'result': 'bad', 'message': 'no open check of yours for this job (expired or never assigned)'}
        err, dg = self.units[j['unit']].verify(result)
        if err:
            return {'result': 'bad', 'message': err}
        self.dirty.add(jid); del j['assigned'][worker]; j['votes'][worker] = dg; j['results'][worker] = result; j['nets'][worker] = net
        if j['status'] == 'open':
            c = {d: list(j['votes'].values()).count(d) for d in set(j['votes'].values())}
            top = max(c, key=c.get)
            if c[top] >= j['quorum']:
                self.settle(jid, top, 'quorum')
                if self.rng.random() < self.second_p:
                    j['second'] = 'want'
                if self.rng.random() < self.audit_p:
                    self.enqueue(jid, 'sample')
            elif len(j['votes']) >= self.quorum_max:
                j['status'] = 'disputed'; self.enqueue(jid, 'no quorum')
        elif j['status'] != 'disputed':                              # decided: this is the second check
            j['second'] = worker
            if dg == j['final']:
                self.settle(jid, dg, 'second')
            else:
                j['status'] = 'disputed'; self.enqueue(jid, 'second check disagrees')
        self.save()
        return {'result': 'recorded', 'job': jid, 'status': j['status'], 'coins': j['paid'].get(worker),
                'pending': 0 if worker in j['paid'] else CHECK_COIN}

    def settle(self, jid, F, why):
        """Make job jid's final answer digest F: pay / claw back the difference per worker, adjust reputation."""
        j = self.jobs[jid]; j['final'] = F; now = round(self.clock(), 3); self.dirty.add(jid)
        j['status'] = 'accepted' if F == j['digest'] else 'rejected'; self.done[j['unit']] = jid
        parts = [(j['submitter'], j['digest'], j['coins'], 'result')] + [(w, d, CHECK_COIN, 'check')
                                                                         for w, d in j['votes'].items()]
        for w, d, full, role in parts:
            ok = d == F; want, have, before = (full if ok else 0), j['paid'].get(w, 0), j['right'].get(w)
            if before != ok:
                self.bump(w, ok)
            if want != have or before != ok:
                self.ledger.append({'t': now, 'worker': w, 'unit': j['unit'], 'job': jid, 'via': why,
                                    'kind': f'{role}-{"agreed" if ok else "outvoted"}', 'coins': want - have})
            j['paid'][w], j['right'][w] = want, ok

    def enqueue(self, jid, reason):
        """Queue jid for our audit; the result itself stays in its job file (certificates are big)."""
        j = self.jobs[jid]; j['audit'] = 'queued'; self.dirty.add(jid)
        with open(self.queue, 'a') as f:
            f.write(json.dumps({'job': jid, 'unit': j['unit'], 'reason': reason, 't': round(self.clock(), 3)})
                    + '\n'); f.flush(); os.fsync(f.fileno())

    def audit(self, jid, canon_answer):
        """The lead's verdict (canonical answer of the unit) is final."""
        j = self.jobs.get(jid)
        if not j:
            return {'error': 'unknown job'}
        self.settle(jid, digest(canon_answer), 'audit'); j['audit'] = 'done'
        self.save()
        return {'job': jid, 'status': j['status']}

    def pending(self, w):
        return sum((j['coins'] if j['submitter'] == w else CHECK_COIN if w in j['votes'] else 0)
                   for j in self.jobs.values() if w not in j['paid'])

    def public(self, jid):
        j = self.jobs.get(jid)
        if not j:
            return None
        out = {'job': jid, 'unit': j['unit'], 'status': j['status'], 'votes': len(j['votes']),
               'quorum': j['quorum'], 'audit': j.get('audit')}
        if 'final' in j and j['status'] != 'disputed':                # answers stay hidden while checks run
            out.update(final=j['final'], digest=j['digest'], paid=j['paid'])
        return out
