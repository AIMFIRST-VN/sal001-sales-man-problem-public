"""Board data for GET / and GET /api/board: per-block live numbers, proof status and the coin leaderboard.

Proof status comes from work/osmp/proofs.json, written by whoever checks a block proof (bbcheck on a Concorde
certificate), one entry per block:
  {"jv": {"status": "proven", "opt_m": 1234567, "cert_sha256": "...", "checker": "bbcheck", "t": "2026-10-31"},
   "vn": {"status": "running", "lower_m": 1230000}}
status: proven | running | pending (missing = pending). opt_m is the proven optimum of the block in GEOM metres
(fixed edges excluded, as block_len counts). A block shows "proven optimal" only when opt_m equals its best tour.

usage: server.py serves it; boardapi.live(units, balances, d) -> JSON dict"""
import json, os, time

LEADERS = 20


def proofs(d):
    p = os.path.join(d, 'proofs.json')
    try:
        return json.load(open(p)) if os.path.exists(p) else {}
    except ValueError:
        return {}                                                     # half-written: next refresh gets it


def proof_of(b, pr):
    """-> {'status', ...} for one board dict; proven needs the optimum to be the length we hold."""
    p = dict(pr.get(b['id']) or {'status': 'pending'})
    if p.get('status') == 'proven' and p.get('opt_m') != b['record_m']:
        p['status'] = 'mismatch'                                      # proof is for another tour length: check it
    return p


def page(units, d):
    """Full board dicts (coordinates included) with proof status, for the page served at GET /."""
    pr = proofs(d); out = []
    for u in units:
        b = u.board(); b['proof'] = proof_of(b, pr)
        if u.better:
            b['order'] = u.best.tolist()                              # the record tour is no longer 0..n-1
        out.append(b)
    return out


def live(units, balances, d):
    """The changing part only (no coordinates): refreshed by the page every 30 s."""
    us = []
    for b in page(units, d):
        for k in ('lat', 'lon', 'fixed'):
            b.pop(k)
        us.append(b)
    top = [{'id': w[:8], 'worker': w, 'coins': int(c)} for w, c in balances if c > 0][:LEADERS]
    return {'t': round(time.time()), 'units': us, 'leaders': top, 'workers': len(balances)}
