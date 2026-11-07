"""Our own audit of proof results: runs every queued job of work/osmp/audit.jsonl (random sample + disputes)
the expensive way (unit.audit) and posts the canonical answer; the server settles the job by it (pays or claws
back). The token proves the lead: its sha256 sits in <state>/admin.sha256 (--init writes both; the token goes
to ~/.osmp/admin-token, mode 600, never printed).

usage: audit.py [--server URL] [--state DIR] [--init]"""
import argparse, hashlib, json, os, secrets, sys, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from verify import load_proof_units

TOKEN = os.path.join(os.path.expanduser('~'), '.osmp', 'admin-token')


def queued(path, status):
    """Queue items whose job is still waiting for an audit (status(job) -> the server's public job view)."""
    seen, out = set(), []
    for line in open(path) if os.path.exists(path) else []:
        it = json.loads(line)
        if it['job'] not in seen and (status(it['job']) or {}).get('audit') == 'queued':
            seen.add(it['job']); out.append(it)
    return out


def answer(units, it, d=None):
    """The canonical answer of a queued job; its result comes from <d>/jobs/<job>.json (older queues carry it)."""
    r = it['result'] if 'result' in it else json.load(open(os.path.join(d, 'jobs', it['job'] + '.json')))['result']
    return units[it['unit']].audit(r)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--server', default='http://127.0.0.1:8765')
    ap.add_argument('--state', default=os.environ.get('OSMP_STATE', os.path.join(os.path.dirname(HERE), 'work', 'osmp')))
    ap.add_argument('--init', action='store_true')
    a = ap.parse_args()
    if a.init:
        os.makedirs(os.path.dirname(TOKEN), exist_ok=True); os.makedirs(a.state, exist_ok=True)
        t = secrets.token_hex(32)
        fd = os.open(TOKEN, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600); os.write(fd, t.encode()); os.close(fd)
        open(os.path.join(a.state, 'admin.sha256'), 'w').write(hashlib.sha256(t.encode()).hexdigest())
        sys.exit(print('token in', TOKEN, '- restart the server to load it'))
    token = os.environ.get('OSMP_ADMIN_TOKEN') or open(TOKEN).read().strip()

    def get(jid):
        try:
            return json.load(urllib.request.urlopen(f'{a.server}/api/job/{jid}', timeout=60))
        except Exception:
            return None
    units = {u.id: u for u in load_proof_units(os.path.join(a.state, 'proof'))}
    for it in queued(os.path.join(a.state, 'audit.jsonl'), get):
        ans = answer(units, it, a.state)
        req = urllib.request.Request(f'{a.server}/api/audit', json.dumps({'job': it['job'], 'answer': ans}).encode(),
                                     {'Content-Type': 'application/json', 'X-OSMP-Admin': token})
        try:
            r = json.load(urllib.request.urlopen(req, timeout=60))
        except urllib.error.HTTPError as e:
            r = {'http': e.code, **json.load(e)}
        print(it['job'], it['unit'], it['reason'], '->', r, flush=True)
