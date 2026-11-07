"""osmp server tests on tiny synthetic units (no world.npy): scoring, fixed pairs, duplicates, ledger chain,
commit-reveal, rate limits, request hardening, MCP, the verification layer (quorum, second checks, audits),
per-job state files, the client's check mode and audit.py end to end over HTTP.

usage: .venv/bin/python -m pytest tests/test_osmp.py -q"""
import hashlib, http.client, json, os, random, subprocess, sys, threading, time
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'osmp'))
import server as S
import verify as V
import audit as A
import client as C
from block import block_len

# 7 cities near the equator; 6 sits on 1 (so 0,1,6,2 and 0,6,1,2 tie); the closing pair (5, 0) is fixed
Q = [(0, 0), (0, 0.1), (0, 0.2), (0.1, 0.2), (0.1, 0.1), (0.1, 0), (0, 0.1)]
FIXED = [(5, 0)]
SEED = [0, 2, 1, 6, 3, 4, 5]
BEST = [0, 1, 6, 2, 3, 4, 5]
TIE = [0, 6, 1, 2, 3, 4, 5]
PQ = [(0, 0), (0.3, 0.1), (0.1, 0.5), (0.4, 0.4), (0.2, 0.2), (0.5, 0.0)]


def L(o):
    return block_len(np.array(Q), FIXED, np.array(o))[0]


def wid(name):
    return hashlib.sha256(name.encode()).hexdigest()


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make(d, clock=None, seed=1):
    units = [S.TourUnit('t', Q, FIXED, SEED, 'tiny'), V.TinyOptUnit('p', PQ)]
    return S.App(units, str(d), clock or Clock(), random.Random(seed))


@pytest.fixture
def app(tmp_path):
    return make(tmp_path)


# ---- scoring -------------------------------------------------------------------------------------------------

def test_score_better_tie_worse(app):
    a = wid('a')
    r = app.submit('t', a, BEST)
    assert r['result'] == 'better' and r['coins'] == (L(SEED) - L(BEST)) * S.GAIN_COIN and r['best_m'] == L(BEST)
    r = app.submit('t', a, TIE)
    assert (r['result'], r['coins']) == ('tie', 2 * S.EDGE_COIN)        # edges (0,6) and (1,2) are new
    r = app.submit('t', a, SEED)                                         # the record's own tour: ours, no coins
    assert (r['result'], r['coins']) == ('duplicate', 0)
    worse = [0, 1, 6, 3, 2, 4, 5]
    assert app.submit('t', a, worse)['result'] == 'worse' and L(worse) > L(BEST)
    assert app.submit('t', a, worse)['result'] == 'worse' and len(app.units['t'].seen) == 3   # seed, best, tie
    assert app.ledger.bal[a] == (L(SEED) - L(BEST)) * S.GAIN_COIN + 2
    assert app.units['t'].runs == 5 and app.ver.rep[a] == 2             # two paying tours


def test_fixed_pairs_and_bad_orders(app):
    a = wid('a')
    r = app.submit('t', a, [0, 1, 6, 2, 3, 5, 4])                        # 5-0 not adjacent
    assert r['result'] == 'bad' and 'fixed' in r['message']
    for bad in ([0, 1, 2], [0, 0, 1, 2, 3, 4, 5], [0, 1, 6, 2, 3, 4, 7], [0, 1, 6, 2, 3, 4, -1],
                [0, 1, 6, 2, 3, 4, 5.0], [True, 1, 6, 2, 3, 4, 5], [0, 1, 6, 2, 3, 4, '5'], None, {}, 'x',
                [0, 1, 6, 2, 3, 4, 2 ** 80]):
        assert app.submit('t', a, bad)['result'] == 'bad', bad
    assert app.ledger.n == 0
    assert app.submit('nope', a, BEST) == {'error': 'unknown unit'}
    assert 'error' in app.submit('t', 'A' * 64, BEST) and 'error' in app.submit('t', 'ab', BEST)


def test_duplicates_rotated_and_reversed(app):
    a, b = wid('a'), wid('b')
    assert app.submit('t', a, BEST)['result'] == 'better'
    for o in (BEST[3:] + BEST[:3], BEST[::-1], (BEST[::-1])[2:] + (BEST[::-1])[:2]):
        assert S.tour_hash(o) == S.tour_hash(BEST)
        r = app.submit('t', b, o)
        assert (r['result'], r['coins']) == ('duplicate', 0)
    assert S.tour_hash(TIE) != S.tour_hash(BEST)
    assert app.ledger.bal.get(b, 0) == 0


# ---- ledger --------------------------------------------------------------------------------------------------

def test_ledger_chain_and_tamper(tmp_path):
    app = make(tmp_path); a = wid('a')
    app.submit('t', a, BEST); app.submit('t', a, TIE); app.submit('t', a, SEED)
    c = S.chain_ok(app.ledger.path)
    assert c == {'ok': True, 'head': app.ledger.head, 'entries': 3}
    lines = open(app.ledger.path).read().splitlines()
    assert [json.loads(x)['prev'] for x in lines][0] == S.ZERO
    assert make(tmp_path).ledger.bal[a] == app.ledger.bal[a]           # restart: balances rebuilt from the chain
    e = json.loads(lines[1]); e['coins'] += 1000                        # tamper: more coins
    open(app.ledger.path, 'w').write('\n'.join([lines[0], json.dumps(e, sort_keys=True), lines[2]]) + '\n')
    assert S.chain_ok(app.ledger.path) == {'ok': False, 'bad_entry': 1}
    with pytest.raises(RuntimeError, match='entry 1'):
        make(tmp_path)
    e['hash'] = S.entry_hash(e)                                         # re-hashed: the next link breaks
    open(app.ledger.path, 'w').write('\n'.join([lines[0], json.dumps(e, sort_keys=True), lines[2]]) + '\n')
    assert S.chain_ok(app.ledger.path) == {'ok': False, 'bad_entry': 2}
    open(app.ledger.path, 'w').write('\n'.join([lines[0], lines[2]]) + '\n')       # a deleted entry
    assert S.chain_ok(app.ledger.path)['ok'] is False


def test_ledger_torn_tail_is_cut(tmp_path):
    app = make(tmp_path); a = wid('a')
    app.submit('t', a, BEST)
    with open(app.ledger.path, 'a') as f:
        f.write('{"coins": 5, "wor')                                    # crash mid-write
    app2 = make(tmp_path)
    assert app2.ledger.n == 1 and os.path.exists(app2.ledger.path + '.torn')
    app2.submit('t', a, TIE)
    assert S.chain_ok(app2.ledger.path)['ok'] and app2.units['t'].best_m == L(BEST)   # unit state persisted too


# ---- commit-reveal -------------------------------------------------------------------------------------------

def test_commit_reveal_earliest_commit_wins(tmp_path):
    clk = Clock(); app = make(tmp_path, clk); a, thief = wid('a'), wid('thief')
    assert app.commit('t', a, S.commit_hash(BEST, a))['result'] == 'committed'
    clk.t += 5
    r = app.submit('t', thief, BEST)                                    # thief saw the tour, reveals first
    gain = (L(SEED) - L(BEST)) * S.GAIN_COIN
    assert (r['result'], r['coins'], r['committed']) == ('better', gain, False)
    clk.t += 5
    r = app.submit('t', a, BEST)                                        # a's commit is earlier: coins move
    assert (r['result'], r['coins'], r['committed']) == ('better', gain, True)
    assert app.ledger.bal[a] == gain and app.ledger.bal[thief] == 0
    assert app.ver.rep[thief] < 0 and app.ver.rep[a] == 1
    kinds = [e['kind'] for e in app.ledger.entries()]
    assert kinds == ['better', 'reassigned', 'better'] and S.chain_ok(app.ledger.path)['ok']
    clk.t += 5
    app.commit('t', thief, S.commit_hash(BEST[::-1], thief)); clk.t += 1
    assert app.submit('t', thief, BEST[::-1])['result'] == 'duplicate'     # a later commit never wins it back


def test_commit_after_reveal_loses(tmp_path):
    clk = Clock(); app = make(tmp_path, clk); a, b = wid('a'), wid('b')
    app.submit('t', a, TIE); clk.t += 1                                 # uncommitted: committed on arrival
    app.commit('t', b, S.commit_hash(TIE, b)); clk.t += 1
    r = app.submit('t', b, TIE)
    assert (r['result'], r['coins'], r['committed']) == ('duplicate', 0, True)
    assert app.ledger.bal[a] == (L(SEED) - L(TIE)) * S.GAIN_COIN and b not in app.ver.rep


def test_commit_rules(tmp_path, monkeypatch):
    clk = Clock(); app = make(tmp_path, clk); a = wid('a'); h = S.commit_hash(BEST, a)
    assert 'error' in app.commit('t', a, 'x' * 64) and 'error' in app.commit('p', a, h)
    assert 'error' in app.commit('zz', a, h)
    app.commit('t', a, h)
    assert app.commit('t', a, h) == {'error': 'already committed'}
    assert make(tmp_path, clk).commits[h]['worker'] == a                # commits survive a restart
    clk.t += S.REVEAL_TTL + 1
    assert app.submit('t', a, BEST)['committed'] is False               # expired: counts as committed on arrival
    monkeypatch.setattr(S, 'MAX_COMMITS', 2)
    app.commit('t', a, '1' * 64); app.commit('t', a, '2' * 64)
    assert 'error' in app.commit('t', a, '3' * 64)
    monkeypatch.setattr(S, 'REQUIRE_COMMIT', True)
    assert app.submit('t', a, TIE)['result'] == 'bad'
    monkeypatch.setattr(S, 'MAX_COMMITS', 64)
    app.commit('t', a, S.commit_hash(TIE, a))
    assert app.submit('t', a, TIE)['result'] == 'tie'


# ---- rate limits ---------------------------------------------------------------------------------------------

def test_worker_rate_limit(tmp_path):
    clk = Clock(); app = make(tmp_path, clk); a, b = wid('a'), wid('b')
    for _ in range(S.W_BURST):
        assert app.submit('t', a, SEED)['result'] == 'duplicate'
    r = app.submit('t', a, SEED)
    assert r['error'] == 'rate limit' and r['retry_after'] > 0
    assert app.submit('t', b, SEED)['result'] == 'duplicate'            # other workers are not affected
    clk.t += 1 / S.W_RATE
    assert app.submit('t', a, SEED)['result'] == 'duplicate'


# ---- HTTP: hardening, IP limits, MCP ------------------------------------------------------------------------

@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setattr(S, 'IP_BURST', 40)
    app = make(tmp_path); srv = S.Server(('127.0.0.1', 0), app)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def req(method, path, body=None, raw=None, headers=None):
        c = http.client.HTTPConnection('127.0.0.1', srv.server_address[1], timeout=10)
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        c.request(method, path, data, headers or {}); r = c.getresponse(); b = r.read(); c.close()
        return r.status, (json.loads(b) if b and r.getheader('Content-Type') == 'application/json' else b), r
    req.app = app
    yield req
    srv.shutdown(); srv.server_close()


def test_http_bad_input_never_crashes(web, monkeypatch):
    a = wid('a')
    assert web('POST', '/api/submit', raw=b'{nope')[0] == 400
    assert web('POST', '/api/submit', raw=b'{"unit": "t", "worker": NaN}')[0] == 400
    assert web('POST', '/api/submit', raw=b'[' * 100000 + b']' * 100000)[0] == 400
    assert web('POST', '/api/submit', [1, 2])[0] == 400
    assert web('POST', '/api/submit', {'unit': 't', 'worker': a})[0] == 400                 # neither order nor result
    assert web('POST', '/api/submit', {'unit': 't', 'worker': a, 'order': 'x'})[0] == 400
    assert web('POST', '/api/submit', {'unit': 5, 'worker': a, 'order': BEST})[0] == 400
    assert web('POST', '/api/commit', {'unit': 't', 'worker': a})[0] == 400
    assert web('POST', '/api/vote', {'job': 'j9', 'worker': a, 'result': {}})[0] == 400
    assert web('POST', '/api/nope', {})[0] == 404 and web('GET', '/nope')[0] == 404
    assert web('GET', '/api/unit/zz')[0] == 404 and web('GET', '/api/job/zz')[0] == 404
    assert web('GET', '/api/ledger?worker=xyz')[0] == 400 and web('GET', '/api/ledger?since=-1')[0] == 400
    assert web('GET', '/api/worker/xyz')[0] == 404
    monkeypatch.setattr(S, 'MAX_BODY', 1000)
    assert web('POST', '/api/submit', raw=b' ' * 1001)[0] == 413
    s, b, _ = web('POST', '/api/submit', {'unit': 't', 'worker': a, 'order': BEST})
    assert s == 200 and b['result'] == 'better'
    s, b, _ = web('GET', '/api/units')
    assert s == 200 and {u['id']: u['kind'] for u in b} == {'t': 'tour', 'p': 'proof'}
    assert web('GET', f'/api/worker/{a}')[1]['coins'] == (L(SEED) - L(BEST)) * S.GAIN_COIN
    assert web('GET', '/api/chain')[1]['ok'] and len(web('GET', f'/api/ledger?worker={a}')[1]) == 1
    assert web('GET', '/api/balances')[1] == [[a, (L(SEED) - L(BEST)) * S.GAIN_COIN]]
    assert web('GET', '/')[0] == 200


def test_http_ip_limit(web):
    n429 = 0; last = None
    for _ in range(60):
        s, b, r = web('GET', '/api/units')
        if s == 429:
            n429 += 1; last = r
    assert n429 > 0 and int(last.getheader('Retry-After')) >= 1


def test_http_length_required(web):
    s, b, _ = web('POST', '/api/submit', raw=b'', headers={'Transfer-Encoding': 'chunked'})
    assert s == 411 and web('GET', '/api/units')[0] == 200


def test_mcp(web):
    a = wid('bot')
    rpc = lambda m, p=None, i=1: web('POST', '/mcp', {'jsonrpc': '2.0', 'id': i, 'method': m, 'params': p or {}})[1]
    assert rpc('initialize')['result']['serverInfo']['name'] == 'openSalesManProblem'
    names = {t['name'] for t in rpc('tools/list')['result']['tools']}
    assert {'list_units', 'get_unit', 'commit_tour', 'submit_tour', 'get_check', 'submit_check'} <= names
    call = lambda n, **k: json.loads(rpc('tools/call', {'name': n, 'arguments': k})['result']['content'][0]['text'])
    assert {u['id'] for u in call('list_units')} == {'t', 'p'}
    u = call('get_unit', unit='t')
    assert u['n'] == len(Q) and u['fixed'] == [[5, 0]] and u['best_order'] == SEED
    assert call('get_unit', unit='p')['task']['type'] == 'tiny_opt'
    assert call('commit_tour', unit='t', worker=a, h=S.commit_hash(BEST, a))['result'] == 'committed'
    r = call('submit_tour', unit='t', worker=a, order=BEST)
    assert r['result'] == 'better' and r['committed'] is True
    assert call('worker_status', worker=a)['coins'] == r['coins']
    bad = rpc('tools/call', {'name': 'submit_tour', 'arguments': {'unit': 't', 'worker': a, 'order': [1]}})
    assert bad['result']['isError'] is True
    assert rpc('tools/call', {'name': 'rm_rf'})['error']['code'] == -32601
    assert rpc('nope')['error']['code'] == -32601
    assert rpc('tools/call', {'name': 'get_unit', 'arguments': [1]})['error']['code'] == -32602
    s, b, _ = web('POST', '/mcp', {'jsonrpc': '2.0', 'method': 'notifications/initialized'})
    assert s == 202
    s, b, _ = web('POST', '/mcp', [{'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'}, 7,
                                   {'jsonrpc': '2.0', 'method': 'notifications/initialized'}])
    assert s == 200 and len(b) == 2 and b[1]['error']['code'] == -32600
    assert web('POST', '/mcp', [])[0] == 400 and web('POST', '/mcp', [{}] * (S.MAX_BATCH + 1))[0] == 400


# ---- verification layer --------------------------------------------------------------------------------------

def opt():
    return V.TinyOptUnit('p', PQ).audit()


def run_checks(app, answers, ips=None):
    """Hand the open check to fresh workers c0, c1, ... (each on its own /24) and vote the given answers."""
    out = []
    for i, ans in enumerate(answers):
        w, ip = wid(f'c{len(app.ver.rep)}-{i}'), (ips or {}).get(i, f'10.{i}.{len(out)}.1')
        g = app.get_check(w, ip)
        assert g['job'], g
        assert 'result' not in json.dumps(g['task'])                    # the checker never sees the answer
        out.append((w, app.vote(g['job'], w, {'opt_m': ans}, ip)))
    return out


def test_quorum_accepts_and_pays_after(tmp_path):
    app = make(tmp_path); app.ver.second_p = app.ver.audit_p = 0; s = wid('sub'); o = opt()
    r = app.submit('p', s, {'opt_m': o}, '192.0.2.7')
    assert (r['result'], r['pending'], r['coins']) == ('pending', 50, 0)
    assert app.worker(s)['pending'] == 50 and app.worker(s)['coins'] == 0
    assert app.get_check(s, '198.51.100.1')['job'] is None             # never the submitter
    assert app.get_check(wid('sib'), '192.0.2.99')['job'] is None       # never the submitter's network
    assert app.submit('p', wid('x'), {'opt_m': o})['result'] == 'busy'
    assert app.ver.public('j1').get('final') is None                    # nothing leaks while open
    votes = run_checks(app, [o, o, o])
    assert [v['status'] for _, v in votes] == ['open', 'open', 'accepted']
    assert app.worker(s) == {'worker': s, 'coins': 50, 'pending': 0, 'reputation': 1}
    for w, _ in votes:
        assert app.worker(w)['coins'] == V.CHECK_COIN and app.ver.rep[w] == 1
    assert app.submit('p', wid('late'), {'opt_m': o})['result'] == 'duplicate'
    assert S.chain_ok(app.ledger.path)['ok'] and app.ver.public('j1')['status'] == 'accepted'
    app2 = make(tmp_path)                                              # jobs and reputation persist
    assert app2.ver.status('p') == 'done' and app2.worker(s)['reputation'] == 1


def test_outvoted_submitter_and_dissenter_slashed(tmp_path):
    app = make(tmp_path); app.ver.second_p = app.ver.audit_p = 0; s = wid('liar'); o = opt()
    app.submit('p', s, {'opt_m': o - 1})
    votes = run_checks(app, [o, o - 1, o, o])
    assert votes[-1][1]['status'] == 'rejected'
    assert app.worker(s)['coins'] == 0 and app.worker(s)['pending'] == 0 and app.ver.rep[s] < 0
    assert app.worker(votes[1][0])['coins'] == 0 and app.ver.rep[votes[1][0]] < 0
    assert all(app.worker(w)['coins'] == V.CHECK_COIN for w, _ in (votes[0], votes[2], votes[3]))
    assert app.get_check(s, '203.0.113.5')['job'] is None              # below 0: no checks


def test_assignment_rules(tmp_path):
    clk = Clock(); app = make(tmp_path, clk); s, c = wid('sub'), wid('c'); o = opt()
    app.submit('p', s, {'opt_m': o}, '192.0.2.1')
    assert app.vote('j1', c, {'opt_m': o}, '10.0.0.1')['result'] == 'bad'         # not assigned
    g = app.get_check(c, '10.0.0.1')
    assert app.get_check(wid('c-sibling'), '10.0.0.2')['job'] is None              # same /24 as a checker
    assert app.vote('j1', c, {'opt_m': 'x'}, '10.0.0.1')['result'] == 'bad'       # bad shape, still assigned
    clk.t += V.ASSIGN_TTL + 1
    assert app.vote('j1', c, {'opt_m': o}, '10.0.0.1')['result'] == 'bad'         # expired
    assert app.get_check(wid('d'), '10.1.0.1')['job'] == g['job']                  # slot freed again


def test_no_quorum_goes_to_audit(tmp_path):
    app = make(tmp_path); app.ver.second_p = app.ver.audit_p = 0; s = wid('sub'); o = opt()
    open(os.path.join(str(tmp_path), 'admin.sha256'), 'w').write(hashlib.sha256(b'tok').hexdigest())
    app = make(tmp_path); app.ver.second_p = app.ver.audit_p = 0
    app.submit('p', s, {'opt_m': o})
    votes = run_checks(app, [o, o + 1, o + 2, o + 1, o])
    assert votes[-1][1]['status'] == 'disputed' and app.worker(s)['pending'] == 50
    q = [json.loads(x) for x in open(app.ver.queue)]
    assert [(x['job'], x['reason']) for x in q] == [('j1', 'no quorum')]
    assert app.audit('wrong', 'j1', o) == {'error': 'forbidden'}
    items = A.queued(app.ver.queue, app.ver.public)
    assert [x['job'] for x in items] == ['j1'] and A.answer(app.units, items[0], app.d) == o
    assert app.audit('tok', 'j1', A.answer(app.units, items[0], app.d))['status'] == 'accepted'
    assert app.worker(s)['coins'] == 50 and A.queued(app.ver.queue, app.ver.public) == []
    paid = [app.worker(w)['coins'] for w, _ in votes]
    assert paid == [V.CHECK_COIN, 0, 0, 0, V.CHECK_COIN]


def test_second_check_and_audit_clawback(tmp_path):
    app = make(tmp_path); s = wid('sub'); o = opt(); app.admin = hashlib.sha256(b'tok').hexdigest()
    app.ver.second_p, app.ver.audit_p = 1, 0
    app.submit('p', s, {'opt_m': o + 7})                                # wrong, and three colluders agree
    votes = run_checks(app, [o + 7, o + 7, o + 7])
    assert votes[-1][1]['status'] == 'accepted' and app.worker(s)['coins'] == 50
    sec = run_checks(app, [o], ips={0: '172.16.5.1'})                   # the random second check disagrees
    assert sec[0][1]['status'] == 'disputed' and app.worker(sec[0][0])['pending'] == V.CHECK_COIN
    assert app.get_check(wid('more'), '172.20.0.1')['job'] is None      # no checks on a disputed job
    it = A.queued(app.ver.queue, app.ver.public)[0]
    assert it['reason'] == 'second check disagrees'
    r = app.audit('tok', 'j1', A.answer(app.units, it, app.d))
    assert r['status'] == 'rejected'
    assert app.worker(s)['coins'] == 0 and app.ver.rep[s] < 0           # clawed back, slashed
    assert all(app.worker(w)['coins'] == 0 and app.ver.rep[w] < 0 for w, _ in votes)
    assert app.worker(sec[0][0])['coins'] == V.CHECK_COIN
    k = [(e['kind'], e['coins']) for e in app.ledger.entries() if e['worker'] == s]
    assert k == [('pending', 0), ('result-agreed', 50), ('result-outvoted', -50)]
    assert S.chain_ok(app.ledger.path)['ok']


def test_second_check_agrees_and_audit_sample(tmp_path):
    app = make(tmp_path); s = wid('sub'); o = opt(); app.ver.second_p = app.ver.audit_p = 1
    app.submit('p', s, {'opt_m': o})
    run_checks(app, [o, o, o])
    assert [json.loads(x)['reason'] for x in open(app.ver.queue)] == ['sample']
    w, v = run_checks(app, [o], ips={0: '172.16.9.1'})[0]
    assert v['status'] == 'accepted' and app.worker(w)['coins'] == V.CHECK_COIN and app.ver.rep[w] == 1


def test_sampling_rates(tmp_path):
    """Second checks and audit samples hit about the configured share of decided jobs."""
    rng = random.Random(7)
    n = 20000
    sec = sum(rng.random() < V.SECOND_P for _ in range(n)) / n
    aud = sum(rng.random() < V.AUDIT_P for _ in range(n)) / n
    assert 0.05 <= sec <= 0.10 and 0.005 <= aud <= 0.01


def test_proof_units_load_from_specs(tmp_path):
    d = tmp_path / 'proof'; d.mkdir()
    (d / 'a.json').write_text(json.dumps({'type': 'tiny_opt', 'id': 'x1', 'lat': [0, 1, 0], 'lon': [0, 0, 1]}))
    (u,) = V.load_proof_units(str(d))
    assert u.id == 'x1' and u.verify({'opt_m': 3})[0] is None and u.verify({'opt_m': -1})[0]
    assert u.audit() > 0 and V.net_of('10.1.2.3') == V.net_of('10.1.2.200') != V.net_of('10.1.3.3')


# ---- per-job state files -------------------------------------------------------------------------------------

def test_job_files_and_migration(tmp_path, monkeypatch):
    app = make(tmp_path); app.ver.second_p = app.ver.audit_p = 0; o = opt(); d = str(tmp_path)
    app.submit('p', wid('sub'), {'opt_m': o}, '192.0.2.1')
    wrote = []; real = V.atomic_json
    monkeypatch.setattr(V, 'atomic_json', lambda p, x: (wrote.append(os.path.basename(p)), real(p, x)))
    run_checks(app, [o, o, o])
    assert set(wrote) == {'j1.json', 'verifier.json'}                   # a vote rewrites its job only
    assert os.listdir(os.path.join(d, 'jobs')) == ['j1.json'] and not os.path.exists(os.path.join(d, 'jobs.json'))
    jobs, rep = json.loads(json.dumps(app.ver.jobs)), dict(app.ver.rep)
    os.remove(os.path.join(d, 'verifier.json'))                         # crash before the meta: counter from files
    app2 = make(tmp_path); assert app2.ver.seq == 1 and app2.ver.status('p') == 'done'
    for f in os.listdir(os.path.join(d, 'jobs')):                       # the old single-file layout
        os.remove(os.path.join(d, 'jobs', f))
    json.dump({'jobs': jobs, 'rep': rep, 'seq': 1}, open(os.path.join(d, 'jobs.json'), 'w'))
    app3 = make(tmp_path)
    assert app3.ver.jobs == jobs and app3.ver.rep == rep and app3.ver.seq == 1 and app3.ver.status('p') == 'done'
    assert os.path.exists(os.path.join(d, 'jobs.json.migrated')) and not os.path.exists(os.path.join(d, 'jobs.json'))
    assert json.load(open(os.path.join(d, 'jobs', 'j1.json'))) == jobs['j1']
    assert make(tmp_path).ver.jobs == jobs                              # and it stays migrated
    open(os.path.join(d, 'jobs', 'notes.txt'), 'w').write('x')         # stray files are ignored
    assert list(make(tmp_path).ver.jobs) == ['j1']


def test_audit_queue_has_no_result(tmp_path):
    app = make(tmp_path); app.ver.second_p, app.ver.audit_p = 0, 1; o = opt()
    app.submit('p', wid('sub'), {'opt_m': o}); run_checks(app, [o, o, o])
    (it,) = A.queued(app.ver.queue, app.ver.public)
    assert 'result' not in it and A.answer(app.units, it, app.d) == o
    assert A.answer(app.units, {**it, 'result': {'opt_m': o}}) == o       # queue lines of the old format


# ---- client check mode ---------------------------------------------------------------------------------------

def serve(app):
    srv = S.Server(('127.0.0.1', 0), app); threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f'http://127.0.0.1:{srv.server_address[1]}'


def quiet(*a, **k):
    pass


def test_check_types(tmp_path):
    app = make(tmp_path); app.submit('p', wid('sub'), {'opt_m': opt()}, '192.0.2.1')
    assert app.get_check(wid('a'), '10.0.0.1', ['bb_node'])['job'] is None          # a type the client lacks
    assert app.get_check(wid('a'), '10.0.0.1', ['bb_node', 'tiny_opt'])['job'] == 'j1'
    assert 'error' in app.get_check(wid('b'), '10.1.0.1', 'tiny_opt')
    assert 'error' in app.get_check(wid('b'), '10.1.0.1', ['x'] * 17)
    srv, url = serve(app)
    try:
        assert C.call(url, '/api/check', {'worker': wid('b'), 'types': [5]})['error']
    finally:
        srv.shutdown(); srv.server_close()


def test_client_check_loop(tmp_path):
    app = make(tmp_path, time.time); app.ver.second_p = app.ver.audit_p = 0; o = opt(); me = wid('volunteer')
    app.submit('p', wid('sub'), {'opt_m': o}, '192.0.2.1')
    run_checks(app, [o, o - 3])                                         # two checkers, no quorum yet
    srv, url = serve(app)
    try:
        bad = C.check_loop(url, me, 0.005, 0.05, solvers={'tiny_opt': lambda t: 1 / 0}, log=quiet)
        assert bad == [] and me in app.ver.jobs['j1']['assigned']       # a broken solver: no vote, loop goes on
        app.ver.jobs['j1']['assigned'].pop(me)
        assert C.check_loop(url, me, 0.005, 0.05, solvers={'other': C.SOLVERS['tiny_opt']}, log=quiet) == []
        votes = C.check_loop(url, me, 1, 0.05, max_checks=1, log=quiet)
        assert [(v['result'], v['status'], v['coins']) for v in votes] == [('recorded', 'open', None)]
        w = wid('third'); g = app.get_check(w, '172.16.1.1')              # the third agreeing answer decides
        assert app.vote(g['job'], w, {'opt_m': o}, '172.16.1.1')['status'] == 'accepted'
        assert app.worker(me)['coins'] == V.CHECK_COIN and app.ver.rep[me] == 1
        assert C.check_loop(url, me, 0.005, 0.05, log=quiet) == []    # nothing left: idles until time is up
    finally:
        srv.shutdown(); srv.server_close()


def test_client_check_cli(tmp_path):
    """client.py --check as a volunteer runs it: secret under $HOME/.osmp, one check, coins on the worker id."""
    app = make(tmp_path / 'state'); app.ver.second_p = app.ver.audit_p = 0; o = opt()
    app.submit('p', wid('sub'), {'opt_m': o}, '192.0.2.1'); run_checks(app, [o, o])
    srv, url = serve(app); home = tmp_path / 'home'; home.mkdir()
    try:
        r = subprocess.run([sys.executable, os.path.join(ROOT, 'osmp', 'client.py'), '--check', '--server', url,
                            '--max', '1', '--minutes', '1', '--idle', '0.1'], capture_output=True, text=True,
                           timeout=60, env={**os.environ, 'HOME': str(home)})
        assert r.returncode == 0, r.stderr
        me = hashlib.sha256((home / '.osmp' / 'secret').read_bytes().strip()).hexdigest()
        assert '\nj1 p ' in r.stdout and 'accepted' in r.stdout and app.worker(me)['coins'] == V.CHECK_COIN
        assert oct((home / '.osmp' / 'secret').stat().st_mode & 0o777) == '0o600'
    finally:
        srv.shutdown(); srv.server_close()


# ---- audit.py end to end over HTTP ---------------------------------------------------------------------------

def test_audit_cli_end_to_end(tmp_path):
    d, home = tmp_path / 'state', tmp_path / 'home'; home.mkdir(); env = {**os.environ, 'HOME': str(home)}
    env.pop('OSMP_ADMIN_TOKEN', None)
    audit = lambda *a: subprocess.run([sys.executable, os.path.join(ROOT, 'osmp', 'audit.py'), '--state', str(d), *a],
                                      capture_output=True, text=True, timeout=60, env=env)
    r = audit('--init')
    assert r.returncode == 0 and 'restart the server' in r.stdout
    tok = (home / '.osmp' / 'admin-token').read_text()
    assert tok not in r.stdout + r.stderr and oct((home / '.osmp' / 'admin-token').stat().st_mode & 0o777) == '0o600'
    assert (d / 'admin.sha256').read_text() == hashlib.sha256(tok.encode()).hexdigest()
    (d / 'proof').mkdir(); json.dump({'type': 'tiny_opt', 'id': 'p', 'lat': [p[0] for p in PQ],
                                      'lon': [p[1] for p in PQ]}, open(d / 'proof' / 'p.json', 'w'))
    app = S.App([S.TourUnit('t', Q, FIXED, SEED, 'tiny')] + V.load_proof_units(str(d / 'proof')), str(d), Clock(),
                random.Random(1))                                    # a fresh start loads the admin hash
    app.ver.second_p = app.ver.audit_p = 0; s = wid('sub'); o = opt()
    app.submit('p', s, {'opt_m': o}, '192.0.2.1')
    votes = run_checks(app, [o, o + 1, o + 2, o + 1, o])               # no quorum: disputed, queued
    srv, url = serve(app)
    try:
        r = audit('--server', url)
        assert r.returncode == 0, r.stderr
        assert "j1 p no quorum -> {'job': 'j1', 'status': 'accepted'}" in r.stdout
        assert C.call(url, '/api/job/j1')['status'] == 'accepted' and C.call(url, f'/api/worker/{s}')['coins'] == 50
        assert [app.worker(w)['coins'] for w, _ in votes] == [V.CHECK_COIN, 0, 0, 0, V.CHECK_COIN]
        assert audit('--server', url).stdout == ''                     # the queue is done
        app.ver.jobs['j1']['audit'] = 'queued'                          # a wrong token is refused (403)
        (home / '.osmp' / 'admin-token').write_text('0' * 64)
        assert "'http': 403" in audit('--server', url).stdout and app.worker(s)['coins'] == 50
    finally:
        srv.shutdown(); srv.server_close()
    assert S.chain_ok(str(d / 'ledger.jsonl'))['ok']
