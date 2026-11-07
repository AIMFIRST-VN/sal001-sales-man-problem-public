"""openSalesManProblem volunteer client: fetch a block, run LKH on it for a while, submit the tour.
No sign-up: the first run creates ~/.osmp/secret; the worker id is its sha256 (keep the secret: it is
how you claim coins later). Each round alternates a fresh LKH start (new seeds find other equal-length
tours: edge coins) with a restart from the best tour (looks for a shorter one: gain coins). Tours go
commit-then-reveal: only the earliest commit of a tour is paid, so a copy of your tour cannot take your coins.

Setup (once): downloads the official LKH-3 source, checks its pinned sha256, builds it with make and
writes ~/.osmp/config.json. Every step is resumable: run it again after a Ctrl-C or a network error.
LKH runs stock, with a plain .par file. A tour that could not be submitted waits in ~/.osmp/pending and
goes out on the next start. Ctrl-C stops LKH and exits cleanly.

usage: client.py --setup [--server URL] [--cores N] [--minutes M]     (install LKH, write config)
       client.py [--server URL] [--unit ID] [--cores N] [--minutes M] [--chunk SECONDS] [--lkh PATH]
       client.py --check [--server URL] [--minutes M] [--idle SECONDS] [--max N] [--plugin MODULE]
       (minutes 0 = until Ctrl-C; flags override ~/.osmp/config.json for this run, --setup saves them)

--check: instead of tours, redo proof units others solved (the server assigns them at random; 10 coins per
answer that agrees with the quorum). The client says which task types it can solve (verify.SOLVERS); a new
unit type plugs in with --plugin MODULE, a module that adds SOLVERS[type] = fn(task) -> result on import."""
import argparse, hashlib, importlib, json, os, random, secrets, shutil, signal, subprocess, sys, tarfile, threading, time
import urllib.error, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify import SOLVERS

HOME = os.path.join(os.path.expanduser('~'), '.osmp'); CONFIG = os.path.join(HOME, 'config.json')
LKH_VERSION, LKH_SHA256 = '3.0.10', 'c7432409e359f4b712983be8670b351b20875de1be93d7b1a074c45e1744f910'
LKH_URLS = ['http://webhotel4.ruc.dk/~keld/research/LKH-3/LKH-{v}.tgz',            # official site
            'http://akira.ruc.dk/~keld/research/LKH-3/LKH-{v}.tgz',                # its older host name
            'https://web.archive.org/web/2025id_/http://akira.ruc.dk/~keld/research/LKH-3/LKH-{v}.tgz']
DEFAULTS = {'server': 'http://127.0.0.1:8765', 'cores': 1, 'minutes': 0, 'chunk': 60, 'unit': None,
            'lkh': os.path.join(HOME, 'lkh', f'LKH-{LKH_VERSION}', 'LKH')}
STOP = threading.Event()


def worker_id():
    os.makedirs(HOME, exist_ok=True); p = os.path.join(HOME, 'secret')
    if not os.path.exists(p):
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600); os.write(fd, secrets.token_hex(32).encode()); os.close(fd)
    return hashlib.sha256(open(p, 'rb').read().strip()).hexdigest()


def write_atomic(path, text):
    with open(path + '.new', 'w') as f:
        f.write(text)
    os.replace(path + '.new', path)


def config(a):
    c = dict(DEFAULTS)
    if os.path.exists(CONFIG):
        c.update(json.load(open(CONFIG)))
    c.update({k: v for k, v in vars(a).items() if k in DEFAULTS and v is not None})
    return c


# ---- setup: download (resumable), verify, extract (safe), build ----

def download(url, dst):
    """Resume dst + '.part' with a Range request; -> True when the whole file is there."""
    part = dst + '.part'; have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(url, headers={'Range': f'bytes={have}-'} if have else {})
    try:
        r = urllib.request.urlopen(req, timeout=20)
    except urllib.error.HTTPError as e:
        if e.code == 416 and have:                                   # already complete
            os.replace(part, dst); return True
        print(' ', url, '->', e, flush=True); return False
    except OSError as e:
        print(' ', url, '->', e, flush=True); return False
    with r, open(part, 'ab' if r.status == 206 else 'wb') as f:
        try:
            while chunk := r.read(1 << 16):
                f.write(chunk)
        except OSError as e:
            print(' ', url, 'interrupted:', e, '(run again to resume)', flush=True); return False
    os.replace(part, dst); return True


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def extract(tgz, into):
    """Untrusted archive: refuse absolute paths, '..', links and devices (tarfile's 'data' filter if present)."""
    with tarfile.open(tgz) as t:
        if hasattr(tarfile, 'data_filter'):
            return t.extractall(into, filter='data')
        for m in t.getmembers():
            if m.name.startswith('/') or '..' in m.name.split('/') or not (m.isfile() or m.isdir()):
                sys.exit(f'refusing archive member {m.name}')
        t.extractall(into)


def setup(c, version=LKH_VERSION, digest=LKH_SHA256):
    root = os.path.join(HOME, 'lkh'); src = os.path.join(root, f'LKH-{version}'); binary = os.path.join(src, 'LKH')
    os.makedirs(root, exist_ok=True)
    if not (os.path.isfile(binary) and os.access(binary, os.X_OK)):
        for tool in ('make', os.environ.get('CC', 'cc')):
            if not shutil.which(tool):
                sys.exit(f'{tool} not found: install a C compiler and make (Debian/Ubuntu: sudo apt install build-essential; '
                         'macOS: xcode-select --install)')
        if not os.path.isdir(src):
            tgz = os.path.join(root, f'LKH-{version}.tgz')
            if not os.path.exists(tgz):
                for u in LKH_URLS:
                    print('download', u.format(v=version), flush=True)
                    if download(u.format(v=version), tgz):
                        break
                else:
                    sys.exit('download failed on every mirror; run --setup again later')
            if sha256(tgz) != digest:
                os.remove(tgz); sys.exit(f'sha256 mismatch for {tgz} (deleted); expected {digest}')
            print('sha256 ok', digest[:16], flush=True)
            tmp = os.path.join(root, 'extract.tmp'); shutil.rmtree(tmp, ignore_errors=True); extract(tgz, tmp)
            os.replace(os.path.join(tmp, f'LKH-{version}'), src); shutil.rmtree(tmp); os.remove(tgz)
        print('build', src, flush=True)
        log = os.path.join(root, 'build.log')
        with open(log, 'w') as f:
            if subprocess.run(['make', '-j2'], cwd=src, stdout=f, stderr=subprocess.STDOUT).returncode or not os.path.isfile(binary):
                sys.exit(f'build failed, see {log}')
    c['lkh'] = binary; os.makedirs(HOME, exist_ok=True); write_atomic(CONFIG, json.dumps(c, indent=1) + '\n')
    print('ready:', binary, '\nconfig:', CONFIG, json.dumps({k: c[k] for k in ('server', 'cores', 'minutes')}), flush=True)


# ---- work loop ----

def call(server, path, body=None):
    """JSON in, JSON out; waits out a 429 (rate limit), returns the server's error body on other 4xx. Network
    errors and 5xx raise (OSError): the caller keeps its tour for later."""
    for _ in range(5):
        req = urllib.request.Request(server + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={'Content-Type': 'application/json'})
        try:
            return json.load(urllib.request.urlopen(req, timeout=120))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                STOP.wait(int(e.headers.get('Retry-After', 5))); continue
            if e.code >= 500:
                raise
            return json.load(e)
    raise OSError('rate limited')


def commit_hash(order, worker):
    return hashlib.sha256((','.join(map(str, order)) + worker).encode()).hexdigest()


def lkh(u, seed, secs, init, lkh_bin, wd):
    """Stock LKH: TSPLIB problem with FIXED_EDGES_SECTION, plain .par file, TSPLIB tour out. The penalties of the
    ascent are kept in a PI_FILE per block, so only the first round on a block pays for the ascent."""
    key = hashlib.sha256(json.dumps([u['lat'], u['lon'], u['fixed']]).encode()).hexdigest()[:12]
    tag = f'{u["id"]}.{os.getpid()}.{threading.get_ident()}'
    tsp, par, out, ini = (os.path.join(wd, f'{tag}.{x}') for x in ('tsp', 'par', 'tour', 'init'))
    log = os.path.join(wd, f'lkh-{threading.current_thread().name}.log')         # last run per core, for bug reports
    pi = os.path.join(wd, f'{u["id"]}-{key}.pi')
    with open(tsp, 'w') as f:
        f.write(f'NAME : {u["id"]}\nTYPE : TSP\nDIMENSION : {u["n"]}\nEDGE_WEIGHT_TYPE : GEOM\nNODE_COORD_SECTION\n')
        f.write(''.join(f'{i + 1} {a!r} {b!r}\n' for i, (a, b) in enumerate(zip(u['lat'], u['lon']))))
        f.write('FIXED_EDGES_SECTION\n' + ''.join(f'{a + 1} {b + 1}\n' for a, b in u['fixed']) + '-1\nEOF\n')
    if init:
        with open(ini, 'w') as f:
            f.write(f'TYPE : TOUR\nDIMENSION : {u["n"]}\nTOUR_SECTION\n' + '\n'.join(str(x + 1) for x in u['best_order']) + '\n-1\nEOF\n')
    with open(par, 'w') as f:
        f.write(f'PROBLEM_FILE = {tsp}\nOUTPUT_TOUR_FILE = {out}\nPI_FILE = {pi}\nRUNS = 1\nSEED = {seed}\n'
                f'TIME_LIMIT = {secs}\nMAX_TRIALS = 100000000\nTRACE_LEVEL = 1\n' + (f'INITIAL_TOUR_FILE = {ini}\n' if init else ''))
    try:
        with open(log, 'w') as f:
            p = subprocess.Popen([lkh_bin, par], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                 start_new_session=True)                 # Ctrl-C reaches us, we stop LKH
            while p.poll() is None:
                if STOP.wait(0.5):
                    p.terminate(); p.wait(); return None
        if p.returncode or not os.path.exists(out):
            if os.path.exists(pi):
                os.remove(pi)                                            # a killed ascent may leave it half-written
            raise RuntimeError(f'LKH exit {p.returncode}, see {log}')
        tour = open(out).read().split('TOUR_SECTION')[1].split()
        return [int(x) - 1 for x in tour[:tour.index('-1')]]
    finally:
        for x in (tsp, par, out, ini):
            if os.path.exists(x):
                os.remove(x)


def submit(c, me, uid, order):
    """Park the tour in pending/ first: if the server is unreachable it goes out on the next start."""
    pend = os.path.join(HOME, 'pending'); os.makedirs(pend, exist_ok=True)
    p = os.path.join(pend, f'{uid}-{time.time_ns()}.json'); write_atomic(p, json.dumps({'unit': uid, 'order': order}))
    return flush_one(c, me, p)


def flush_one(c, me, p):
    s = json.load(open(p))
    try:
        k = call(c['server'], '/api/commit', {'unit': s['unit'], 'worker': me, 'h': commit_hash(s['order'], me)})
        r = call(c['server'], '/api/submit', {'unit': s['unit'], 'worker': me, 'order': s['order']})
        r.setdefault('message', r.get('error') or k.get('error'))     # a server without commit-reveal says 'not found'
    except (OSError, ValueError) as e:
        print(s['unit'], 'submit failed, kept in', p, ':', e, flush=True); return None
    os.remove(p); print(s['unit'], r.get('result'), r.get('coins', 0), 'coins:', r.get('message'), flush=True)
    return r


def worker(c, me, wd, end, k):
    while not STOP.is_set() and (not end or time.time() < end):
        try:
            units = [x for x in call(c['server'], '/api/units') if x.get('kind', 'tour') == 'tour']
            uid = c['unit'] or min(random.sample(units, min(2, len(units))), key=lambda x: x['n'])['id']  # lean small
            u = call(c['server'], f'/api/unit/{uid}')
        except (OSError, ValueError) as e:
            print('server unreachable:', e, '- retry in 30 s', flush=True); STOP.wait(30); continue
        k += 1; secs = c['chunk'] if not end else max(5, min(c['chunk'], int(end - time.time())))
        try:
            o = lkh(u, random.randrange(1, 2 ** 31), secs, k % 2 == 0, c['lkh'], wd)
        except RuntimeError as e:
            print(uid, e, '- retry in 30 s', flush=True); STOP.wait(30); continue
        if o is not None:
            submit(c, me, uid, o)


def check_loop(server, me, minutes, idle=30, max_checks=None, solvers=SOLVERS, log=print):
    """Ask for a check, solve its task, vote; again until minutes pass or max_checks answers. Returns the votes."""
    end, out = time.time() + 60 * minutes, []
    while time.time() < end and (max_checks is None or len(out) < max_checks):
        g = call(server, '/api/check', {'worker': me, 'types': sorted(solvers)})
        f = solvers.get((g.get('task') or {}).get('type')) if g.get('job') else None
        if f is None:                                                # nothing for us (or a type we cannot solve)
            log('no check:', g.get('message') or g.get('error') or f'cannot solve {g["task"].get("type")}', flush=True)
            time.sleep(max(0, min(idle, end - time.time()))); continue
        t = time.time()
        try:
            r = f(g['task'])
        except Exception as e:                                       # a broken solver must not stop the loop
            log('solver failed on', g['job'], repr(e), flush=True); time.sleep(max(0, min(idle, end - time.time())))
            continue
        v = call(server, '/api/vote', {'job': g['job'], 'worker': me, 'result': r}); out.append(v)
        log(g['job'], g['unit'], f'{time.time() - t:.1f}s', v.get('result'), v.get('status'),
            'coins', v.get('coins'), 'pending', v.get('pending'), v.get('message') or v.get('error') or '', flush=True)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--setup', action='store_true'); ap.add_argument('--server'); ap.add_argument('--unit')
    ap.add_argument('--cores', type=int); ap.add_argument('--minutes', type=float); ap.add_argument('--chunk', type=int)
    ap.add_argument('--lkh'); ap.add_argument('--check', action='store_true'); ap.add_argument('--idle', type=float, default=30)
    ap.add_argument('--max', type=int); ap.add_argument('--plugin', action='append', default=[])
    a = ap.parse_args(); c = config(a)
    for m in a.plugin:
        importlib.import_module(m)
    if a.check:
        me = worker_id(); print('worker', me[:12], 'checks on', c['server'], flush=True)
        check_loop(c['server'], me, c['minutes'] or 1e9, a.idle, a.max); sys.exit()
    if a.setup:
        try:
            setup(c)
        except KeyboardInterrupt:
            sys.exit('\nsetup interrupted: run --setup again, it resumes where it stopped')
        sys.exit()
    if not os.path.isfile(c['lkh']):
        sys.exit(f'LKH not found at {c["lkh"]}: run  python3 {sys.argv[0]} --setup')
    me = worker_id(); wd = os.path.join(HOME, 'work'); os.makedirs(wd, exist_ok=True)
    print('worker', me[:12], 'server', c['server'], 'cores', c['cores'], flush=True)
    pend = os.path.join(HOME, 'pending')
    for p in sorted(os.listdir(pend)) if os.path.isdir(pend) else []:
        flush_one(c, me, os.path.join(pend, p))
    end = time.time() + 60 * c['minutes'] if c['minutes'] else 0
    ts = [threading.Thread(target=worker, args=(c, me, wd, end, i), daemon=True) for i in range(max(1, c['cores']))]
    for t in ts:
        t.start()
    try:
        while any(t.is_alive() for t in ts):
            time.sleep(0.5)
    except KeyboardInterrupt:
        print('\nstopping (Ctrl-C): LKH stopped, nothing lost; run again to continue', flush=True); STOP.set()
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        for t in ts:
            t.join()
    try:
        s = call(c['server'], f'/api/worker/{me}')
        if 'coins' in s:
            print('balance', s['coins'], 'coins,', s.get('pending', 0), 'pending, reputation', s.get('reputation', 0), flush=True)
        else:
            print('balance', dict(call(c['server'], '/api/balances')).get(me, 0), 'coins', flush=True)
    except (OSError, ValueError):
        pass
