# openSalesManProblem

Volunteers hunting a shorter tour for the **World TSP**: 1,904,711 places on Earth, best known tour
7,515,755,912 m (Yuichi Nagata, October 2025), lower bound 7,512,218,268 m
([Waterloo World TSP page](https://www.math.uwaterloo.ca/tsp/world/)). The gap is 0.047 %: somewhere there is
up to 3,537 km to win, or a proof that there is not.

We cut the record tour into blocks (a country or a dense region), keep everything outside a block fixed, and
let volunteers' computers search inside it. A shorter block tour is a shorter world tour. Equally long tours
map where the record could still change; a Concorde proof settles a block for good.
The live board shows every block: green cities are settled, orange ones are disputed, proven blocks are solid green.

## Join in 3 commands

Linux or macOS, with `python3` (3.8+), a C compiler and `make`
(Ubuntu/Debian: `sudo apt install build-essential python3`; macOS: `xcode-select --install`).

```sh
git clone <this repository> osmp && cd osmp
sh osmp/install.sh --server <server URL> --cores 2     # builds LKH-3 from its author's site, writes ~/.osmp/config.json
python3 osmp/client.py                                 # works until Ctrl-C; run again to continue
```

No account, no e-mail. The first run creates `~/.osmp/secret`; your worker id is its sha256. **Keep the
secret**: it is the only way to claim your coins. The installer downloads the official LKH-3 source
(sha256-pinned) and builds it in `~/.osmp/lkh`; LKH's licence allows academic and non-commercial use only
(see [docs/LICENSES.md](docs/LICENSES.md)). Every step resumes after Ctrl-C or a network error; a tour that
could not be sent waits in `~/.osmp/pending` and goes out on the next start.

Options: `--cores N` (parallel LKH runs), `--minutes M` (0 = until Ctrl-C), `--unit ID` (one block),
`--chunk S` (seconds per LKH run). `--setup` saves them to `~/.osmp/config.json`; without it they apply to one run.

## Coins

The server re-scores every tour itself (exact GEOM metres, all fixed outside paths present) and pays into an
append-only, hash-chained ledger:

| Your tour | Coins |
| --- | --- |
| shorter than the block's best | 100 per metre saved; it becomes the new best |
| same length, edges no tour had before | 1 per new edge (maps the plateau: orange on the board) |
| longer, duplicate, invalid | 0 |

Coins are **points on a test ledger, not money**: nothing is sold, listed or exchangeable today. A token with
value is planned (a preview on Solana, which may be replaced 1:1); whether and how it can ever be sold depends on
the licences of the solvers we use (LKH-3 and Concorde are academic and non-commercial, see
[docs/LICENSES.md](docs/LICENSES.md)) and on legal advice. We will say so here before anything changes. The
ledger's head hash can be published, so anyone can check that no entry was changed.

## Verification

- Tours: checked exactly by the server on arrival (permutation, fixed paths, length). Nothing is taken on trust.
- Ledger: `GET /api/chain` recomputes the hash chain; `GET /api/ledger?worker=<id>` lists your entries.
- Proof units (coming): results the server cannot re-check cheaply go to a quorum of independent workers plus
  random second checks and our own audits; their coins stay pending until verified.
- Proofs: a block counts as proven only when an independent checker accepts its Concorde certificate.

API (JSON, also an MCP endpoint for bots at `POST /mcp`): see the docstring of
[osmp/server.py](osmp/server.py) and [osmp/README.md](osmp/README.md).

## Running a server

`python3 osmp/server.py [PORT]` needs numpy and the World TSP files in `instances/world/`: `world.tsp.gz` from
the Waterloo page (converted to `world.npy` on first load by `bench/world.py`) and the record tour as
`world.7515755912.npy`. We do not redistribute the instance or the record tours. Proof status for the board
comes from `work/osmp/proofs.json` ([osmp/boardapi.py](osmp/boardapi.py)).

## Roadmap

[ROADMAP.md](ROADMAP.md). Research notes and benchmarks live in `bench/` and `gpu/`.

## Licence

Our code: MIT ([LICENSE](LICENSE)). Third-party solvers and data keep their own terms; they are downloaded,
never shipped: [docs/LICENSES.md](docs/LICENSES.md). Contributing: [CONTRIBUTING.md](CONTRIBUTING.md).

Credits: LKH-3 by Keld Helsgaun, Concorde by Applegate, Bixby, Chvátal and Cook, GA-EAX by Yuichi Nagata,
the World TSP by William Cook and colleagues at the University of Waterloo.
