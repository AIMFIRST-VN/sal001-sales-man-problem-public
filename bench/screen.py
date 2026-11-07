"""Screen hotspot blocks: is the record already optimal inside the block (fixed boundary)?
Per block: fresh runs (pilot.py: NLKH LKH + NNOISE noise, CHUNKS x 600 s), then GA-EAX twice
(NO_RECORD pop 300 = Nagata's recipe without the record; with the record pop 200). Verdict line to
bench/screen.jsonl: record length, best fresh (m vs record), fresh ties, EAX results (m vs record) and
how many edges the record-free EAX tour differs in. Any negative number = an improvement (verify!).

usage: screen.py WORKERS NLKH NNOISE CHUNKS BLOCK [BLOCK ...]"""
import json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
PY = sys.executable


def run(args, env, log):
    with open(os.path.join(ROOT, log), 'w') as f:
        subprocess.run([PY] + args, env=env, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)


def edges(o):
    return {frozenset((int(a), int(b))) for a, b in zip(o, np.roll(o, -1))}


if __name__ == '__main__':
    workers, nlkh, nnoise, chunks = (int(x) for x in sys.argv[1:5])
    for b in sys.argv[5:]:
        env = dict(os.environ, BLOCK=b, LKH_MAXMATRIX='0')
        run(['bench/pilot.py', str(workers), str(nlkh), str(nnoise), str(chunks), '600'], env, f'pilot-{b}.out')
        R = [json.loads(l) for l in open(os.path.join(HERE, f'pilot-{b}.jsonl'))]
        last = {}
        for r in R:
            last[r['job']] = r
        run(['bench/eax_block.py', f'{b}_norec300', '300', '30', str(nlkh + nnoise)], dict(env, NO_RECORD='1'), f'eax-{b}-norec.out')
        run(['bench/eax_block.py', f'{b}_p200', '200', '30', str(nlkh + nnoise)], env, f'eax-{b}-p200.out')
        sys.path.insert(0, HERE); os.environ['BLOCK'] = b
        import importlib, pilot, eax_block
        importlib.reload(pilot); importlib.reload(eax_block)
        q, fixed, seed = eax_block.load()
        rn, on = eax_block.score(f'{b}_norec300'); rr, _ = eax_block.score(f'{b}_p200')
        rec = rn['record']
        v = {'block': b, 'cities': len(q), 'passes': len(fixed), 'record': rec,
             'fresh_best_m': min(r['len'] for r in last.values()) - rec,
             'fresh_ties': sum(r['len'] == rec for r in last.values()),
             'fresh_better': sum(r['len'] < rec for r in last.values()),
             'eax_norec_m': rn['len'] - rec, 'eax_norec_edges_diff': len(edges(on) - edges(seed)),
             'eax_rec_m': rr['len'] - rec}
        v['verdict'] = ('IMPROVED' if min(v['fresh_best_m'], v['eax_norec_m'], v['eax_rec_m']) < 0 else
                        'solved?' if v['eax_norec_m'] == 0 or v['fresh_ties'] > 0 else 'open')
        print(json.dumps(v), flush=True)
        open(os.path.join(HERE, 'screen.jsonl'), 'a').write(json.dumps(v) + '\n')
