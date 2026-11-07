# openSalesManProblem server (osmp)

No sign-up. A worker id is the sha256 of a secret the client keeps (`~/.osmp/secret`, mode 600): keep the
secret, it is how you claim your coins later. Coins live in an append-only, hash-chained ledger
(`work/osmp/ledger.jsonl`); its head hash can be anchored anywhere and the balances minted later.

```
python osmp/server.py [PORT]                  # default 8765; state dir $OSMP_STATE or work/osmp
python osmp/client.py --server URL [--unit jv] [--minutes 10] [--chunk 60] [--lkh PATH]
python osmp/client.py --check --server URL [--minutes 10] [--idle 30] [--max N] [--plugin MODULE]
python osmp/audit.py --init                   # once: lead's audit token (~/.osmp/admin-token), restart server
python osmp/audit.py [--server URL]           # run the audit queue
python -m pytest tests/test_osmp.py -q        # 27 tests, tiny synthetic units, no world.npy needed
```

The server is plain stdlib (`ThreadingHTTPServer`) plus numpy. Units are injected: `App(units, state_dir,
clock, rng)`, `world_units()` loads the 8 World TSP blocks, tests build tiny ones.

## Units

| kind | what | verified by | coins |
| --- | --- | --- | --- |
| `tour` | a fixed-boundary World TSP block: cities, fixed outside pairs, best order | exact re-score on the server (GEOM metres, every fixed pair adjacent), final at once | 100 per metre shorter than the best; 1 per new edge of an equal-length tour; 0 otherwise |
| `proof` | a result the server cannot re-check cheaply (T3: Concorde subproblems) | quorum of independent checkers, second checks, our audits | the unit's `coins` (50 for the reference unit), pending until verified; 10 per agreeing check |

A tour is the same tour from any start city in either direction: a rotated or reversed copy is a
`duplicate` (0 coins). Tours we found ourselves (the record, our ties from `web/board.json`) earn nobody coins.

## API (JSON)

| method | path | body / query | answer |
| --- | --- | --- | --- |
| GET | `/api/units` | | `[{id, kind, n, best_m, ...}]` (tours), `[{id, kind, status, coins, quorum}]` (proofs) |
| GET | `/api/unit/<id>` | | tour: `{lat, lon, fixed, best_m, best_order}`; proof: `{task}` |
| POST | `/api/commit` | `{unit, worker, h}` | `{result: committed, t, reveal_by}` |
| POST | `/api/submit` | `{unit, worker, order}` (tour) or `{unit, worker, result}` (proof) | `{result, coins, len_m, best_m, message, committed, entry}`; proof: `{result: pending, job, pending}` |
| POST | `/api/check` | `{worker, types?}` | a randomly assigned check `{job, unit, task, deadline}` or `{job: null}`; `types`: task types the client can solve |
| POST | `/api/vote` | `{job, worker, result}` | `{result: recorded, status, coins, pending}` |
| GET | `/api/worker/<id>` | | `{coins, pending, reputation}` |
| GET | `/api/job/<id>` | | status, votes; the answers only once decided |
| GET | `/api/balances` | | `[[worker, coins], ...]` |
| GET | `/api/ledger` | `?worker=&since=` | entries (5000 per page) |
| GET | `/api/chain` | | `{ok, head, entries}` or `{ok: false, bad_entry}` |
| POST | `/api/audit` | `{job, answer}`, header `X-OSMP-Admin` | lead only (403 otherwise) |
| POST | `/mcp` | JSON-RPC 2.0 (single or batch of up to 32) | MCP tools for bots |
| GET | `/` | | live board |

MCP tools: `list_units`, `get_unit`, `commit_tour`, `submit_tour`, `submit_result`, `get_check`,
`submit_check`, `worker_status`. Tool errors come back as `isError: true` with the JSON message.

Errors: 400 bad input (schema checked), 403, 404, 411 no Content-Length, 413 body over `MAX_BODY` (4 MiB; the
largest block order, bd with 16486 cities, is ~105 kB), 429 rate limit with `Retry-After`, 500 never kills
the server.

## Commit-reveal (tours)

1. Find a tour. `h = sha256(order_bytes + worker)`, `order_bytes` = the order as comma-separated decimals
   in ASCII (`"0,5,3,..."`), `worker` = the 64-hex id; send `POST /api/commit {unit, worker, h}`.
2. Reveal: `POST /api/submit {unit, worker, order}`. The server recomputes `h` and finds the commit.

A tour pays the **earliest commit** only. If someone else revealed the same tour first (any rotation or
direction) but committed later, the coins move to the earlier commit: a `reassigned` entry with negative
coins for the later one, the original kind and coins for the earlier one, and the later worker's reputation is
slashed. A reveal without a live commit counts as committed when it arrives. Commits live `REVEAL_TTL`
(1 h); at most 64 live commits per worker. So a tour copied from somewhere (a log, a chat, a relay) after its
finder committed can never take the finder's coins. `REQUIRE_COMMIT = True` refuses uncommitted tours.

## Verification of proof units

- **Quorum.** A proof result becomes a job; its coins are *pending*. The server hands the job to `QUORUM` (3)
  checkers it picks at random among workers asking for a check: never the submitter, never a worker from the
  submitter's network or another checker's (/24 IPv4, /48 IPv6; kept as salted hashes), never a worker with
  reputation below 0. Checkers get the task only, not the answer. When 3 answers agree, that answer is final:
  the submitter is paid if it matches, the agreeing checkers get 10 coins each, anyone who disagreed gets 0
  and is slashed. If the submitter is outvoted the unit is still done (the checkers' answer stands).
  5 answers without 3 agreeing -> `disputed` -> audit queue.
- **Second checks.** 7.5 % (`SECOND_P`, within 5-10 %) of decided jobs get one more random checker later. A
  match pays it; a mismatch makes the job `disputed` and queues it for audit.
- **Our audits.** 0.75 % (`AUDIT_P`, within 0.5-1 %) of decided jobs, plus every dispute, go to
  `work/osmp/audit.jsonl`. `audit.py` runs `unit.audit(result)` (the expensive way) and posts the canonical
  answer; the verdict is final. Coins already paid on a wrong answer are clawed back with negative ledger
  entries (the ledger is append-only), the workers slashed, the right ones paid.
- **Reputation.** +1 per agreed result, agreed check or paying tour; outvoted: `r -> r // 2 - 5`. Below 0: no
  checks until paying tours bring it back.
- **Ledger entries.** `pending` at submission; `result-agreed` / `result-outvoted` / `check-agreed` /
  `check-outvoted` per worker when a job is decided (`via`: quorum, second, audit), with the coin difference.
- **Tours** never enter this path: the exact re-score is the verification.

### Check mode of the client

`client.py --check` loops: `POST /api/check {worker, types}` (types = `sorted(verify.SOLVERS)`, so the server
only hands out tasks this client can solve), runs `SOLVERS[task['type']](task)`, `POST /api/vote`, prints the
outcome; with no check it waits `--idle` seconds. A solver that raises is logged and skipped (the assignment
expires after `ASSIGN_TTL`). `--max N` stops after N answers.

### Plugging in a proof unit type (T3)

Subclass `verify.ProofUnit` and register it in `PROOF_TYPES`:

```python
class BBNodeUnit(ProofUnit):
    def task(self): ...            # JSON a worker gets (LP, branching, bounds)
    def check(self, result): ...   # cheap shape check -> error text or None
    def canon(self, result): ...   # the part independent workers must agree on (e.g. the node's bound)
    def audit(self, result): ...   # the canonical answer the expensive way (bbcheck), for the lead
    @classmethod
    def from_spec(cls, s): ...
PROOF_TYPES['bb_node'] = BBNodeUnit
SOLVERS['bb_node'] = solve_bb_node   # the checker side: fn(task) -> result, run by client.py --check
```

Set `ptype = 'bb_node'` on the class (the `type` its `task()` carries): `/api/check` filters on it. The solver
can live in its own module and be loaded with `client.py --check --plugin osmp.bbnode` (or any importable name)
until it is registered in `verify.py` itself.

`verify()` (the server's hook) = `check()` + `sha256(canon)`. Specs `<state>/proof/*.json`
(`{"type": "bb_node", "id": ..., ...}`) load at start. `TinyOptUnit` (optimal length of <= 10 cities,
Held-Karp audit and solver, plain Python) is the worked example and is what the tests use.

## Limits and safety

- Per IP: 5 requests/s, bucket 60 (`/` and `/api/ledger` cost 5). Per worker: 0.5 writes/s (commit, submit,
  check, vote), bucket 30. 429 + `Retry-After`; the client waits it out.
- At most 64 connections at once (`MAX_CONN`), 30 s socket timeout, MCP batches of up to 32.
- Behind a proxy set `OSMP_TRUST_PROXY=1` (client IP from the last `X-Forwarded-For` hop).
- State files (`<unit>.json`, `jobs/<job>.json`, `verifier.json`, `commits.json`) are written to a temp file,
  fsynced and renamed. One file per job (a certificate can be MBs; a vote rewrites only its job); reputation
  and the job counter live in `verifier.json`, and the counter is re-derived from the job files on start. An old
  single `jobs.json` is split on the first start and kept as `jobs.json.migrated`. Audit queue lines carry no
  result: `audit.py` reads it from the job file.
  Ledger lines are fsynced; a torn last line from a crash is cut (kept in `ledger.jsonl.torn`); any other break
  in the chain stops the server from starting (`/api/chain` shows where).
