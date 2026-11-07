# Checkable block proofs

A Concorde run that ends with "Optimal Solution" is only a log line. Here we turn the run into a certificate
in the pla85900 format (`.allproof`) and check it with an independent program: `bbcheck` from
proof071001, by Applegate, Bixby, Chvátal, Cook, Espinoza, Goycoolea and Helsgaun, "Certification of an
optimal TSP tour through 85,900 cities", ORL 37 (2009).

bbcheck needs neither Concorde nor an LP solver. From the certificate it:
- recomputes every LP bound with exact 32.32 fixed-point duals;
- replays the branch tree;
- re-proves each cut's validity, either by template (subtour, comb, star, bipartition) or by a Held-Karp
  search on the cut's shrunk graph.

## Build

```
tools/proof/build.sh DL        # DL: co031219.tgz, proof071001.tgz, qsopt.PIC.a, qsopt.h
```

Sources:
- Concorde 03.12.19 and QSopt (Linux PIC lib): https://www.math.uwaterloo.ca/tsp/concorde/
- proof071001.tgz: https://www.math.uwaterloo.ca/tsp/pla85900/ (use curl with a browser User-Agent).

The build was tested on a laptop and on a Linux server; both start from the committed patches.

| Built | Patch | What changes |
|---|---|---|
| `tools/concorde/TSP/concorde` | `concorde-saveproof.patch` | (1) Flag `-Y` turns on stock Concorde's hidden `save_proof`: it keeps `PROB.000` and every pruned leaf file with its exact dual. (2) A start node that prunes at once also writes its leaf file. (3) No edge elimination at a work unit's start node (more below). |
| `tools/bbcheck/bbcheck` | `bbcheck-dual-sign.patch` | Rejects a cut dual of the wrong sign. |
| `tools/bbcheck/bbcheck` | `bbcheck-modes.patch` | `-p` partial: a leaf with no dual is OPEN, exit 2. `-s` strict: fail unless every cut is verified. `-c lo:hi`: Held-Karp check only for cuts lo..hi-1. A root that is the only leaf must prune. |
| `tools/proof/mkproof` | (our own code) | Converter from a Concorde run to an `.allproof`, about 650 lines of C. It links Concorde's problem-file reader and bbcheck's cut classifier. |

## Produce and check

```
cd work/concorde-jv                      # BLOCK=jv bench/concorde_block.py write
bench/concorde_resume.sh .               # concorde -s 1 -Y -u $(cat ub.txt) -t block.cyc -o block.opt block.tsp
tools/proof/mkproof -q block             # block.mas + block.res + block.000 + leaf files -> block.allproof
tools/bbcheck/bbcheck block.tsp block.allproof                  # tree + bounds; Held-Karp cuts NOT checked
tools/proof/mkproof -q -v -o block.allproof block | grep '^hk cut' > hklist.txt   # the Held-Karp cuts
TMO=1800 tools/proof/hkcheck.sh block.tsp block.allproof hklist.txt hk 20   # one bbcheck -c g:g+1 per cut
```

Only these two outcomes together make a proof:
- a clean `bbcheck`: "Verified optimal value: N";
- a clean `hkcheck.sh`: "N Held-Karp cuts: N verified, 0 timed out, 0 failed". Per-cut logs: `hk/hk.<g>.log`.

Alternatively, `bbcheck -s -h` checks everything in one process.

**Plain bbcheck is not enough on its own.** Stock bbcheck without `-h` prints "Verified optimal value" even
when Held-Karp cuts were never checked; it only adds a "Need to verify N cuts" line. It does the same for
cuts that have no class and no proof. Our patch makes this a WARNING line, and `-s` makes it an error. This
matters in practice: the mkproof bug described below produced invalid cuts, and plain bbcheck still
answered "Verified".

**The tour.** Use `-t block.cyc`. The certificate's tour is Concorde's node order (`PROB.mas`), and bbcheck
proves that this tour is optimal: it re-indexes the instance by that tour, so every cut and dual lives in
the tour's index space. **If Concorde finds a better tour**, the leaves are pruned against the new value
and bbcheck fails them against the old one ("Cannot verify pruned node"; seen on rw1621). Then rerun from
the new tour (`cp PROB.sol PROB.cyc`, `ub.txt` = its length; `PROB.sol` is in original node indices).
Swapping the tour inside mkproof would mean re-indexing every clique, skeleton, branch and dual: not done.

What mkproof does with the duals and cuts:
- **Mods.** It folds the cut "mods" (node multipliers) into the node duals.
- **Duplicate cuts.** It removes cuts that repeat across leaves.
- **Classes.** It classifies each cut with bbcheck's own templates. Every other cut gets the Held-Karp flag.
- **Edge branches.** Concorde makes these LP column bounds; mkproof turns them into the rows bbcheck uses
  (x(δ{u,v}) ≤ 2 or ≥ 4). The exact reduced cost of the branched edge becomes that row's dual, so each leaf
  bound stays exactly the same.
- **Unflagged branch rows.** Concorde's leaf files can carry a clique-branch row x(δ(C)) ≤ 2 (with node
  mods) **without its branch flag**: 226 such rows in jv, 34–54 per uy734 run. mkproof matches a row with a
  clique branch in the node's own history and treats it as that branch. Before this fix, these rows went in
  as global "Held-Karp" cuts, which are invalid, and plain bbcheck accepted them. bbcheck -h caught the bug:
  "Constraint is not a >=".
- **LP noise.** A wrong-sign cut dual from LP noise (−2^-32 on a ≥ row) is set to 0. Concorde's own exact
  pricing accepts such a dual as it is. There were 10 in jv and 1 in uy734.
- **Unused cuts.** A cut whose dual is 0 in every node is dropped (`-K` keeps all). Fewer cuts means fewer
  Held-Karp checks: jv goes from 8372 cuts / 531 Held-Karp to 6932 / 456 (5.77 → 4.91 MB).
- **Single-node trees.** A run that prunes at the root has no `.res`; with `PROB.opt` and an exact dual in
  `PROB.000`, mkproof writes a one-node tree.

mkproof aborts on:
- infeasible-LP leaves (Farkas certificates; met inside cut sub-proofs, see below);
- domino cuts (compiled out of Concorde);
- tentative nodes in `.res`.

Other flags:
- `-O k`: write node k open (debug). Without `-q`, mkproof prints the bound of each leaf file.
- `-v`: list the Held-Karp cuts ("hk cut g: G rhs, n cliques, m skeleton atoms"); `-v -v` adds their cliques.
- `-r`: root-only certificate (negative control, below).
- `-T DIR` / `-S DIR` / `-b`: stored cut proofs (below).

**Negative controls.**
- `mkproof -r` writes the root alone as a leaf. Stock bbcheck verifies it ("Verified optimal value: 27686"
  for att532, though the root bound is 27677.66): it never checks a root that is the only leaf. Ours
  answers "root is a leaf but its bound does not prune" (`bbcheck-modes.patch`).
- `mkproof -x` puts a −2^-32 dual on a ≥ row. Stock bbcheck answers "Verified optimal value: 27686". Ours
  answers "dual of row 63 (sense G) has the wrong sign".
- Without the unit-elimination patch, every unit leaf of uy734 came out about 100 below its file bound, and
  bbcheck failed it ("Cannot verify pruned node").

## Measured

Concorde runs: laptop, one core, `nice`. Certificate checks: a separate server.

| | att532 | uy734 (plain / units / resumed) | jv block |
|---|---|---|---|
| nodes | 532 | 734 | 3121 cities + 18 dummies = 3139 |
| Concorde -Y from the record tour | 14.3 s, 3 bbnodes | 191 s, 23 bbnodes / see T3 / 33 bbnodes | 4986 s CPU (101 min wall, shared core), 93 bbnodes, 47 leaves |
| result | 27686 | 79114 | **7203082 = record**: the record is optimal for this block |
| certificate (all cuts) | 56 KB, 392 cuts | 509 / 503 / 579 KB | 5.77 MB, 8372 cuts (787 subtour, 3069 comb, 3922 star, 63 bipartition, 531 Held-Karp) |
| certificate (unused cuts dropped) | 50 KB, 336 cuts, 21 Held-Karp | – / 418 KB, 109 Held-Karp / – | 4.91 MB, 6932 cuts (710 subtour, 2587 comb, 3119 star, 60 bipartition, 456 Held-Karp) |
| mkproof | < 0.1 s | < 0.1 s | 1.3 s, 50 MB |
| bbcheck (tree + bounds) | 0.03 s | 0.09 s | 1.5 s on the VM (9.1 s on the laptop), 52 MB |
| Held-Karp check (`hkcheck.sh`, TMO 1800 s, VM) | 21/21 verified, < 1 s | units: 84 verified in seconds; 25 29-tooth cuts unverified (6 tried, all timed out) | 446/456 verified (all within seconds), 10 29-tooth cuts timed out; 1936 s wall, 16 jobs |

Concorde input files for jv: `block.tsp` is 31.5 MB (EXPLICIT UPPER_ROW). Its sha256 `bb1ec0c5…` is the
same as the lead's file. `block.mas` is 19.7 MB; the root LP file is 312 KB; a node file is about 140 KB.

Cross-checks:
- The published `att532.allproof` (623 cuts, 19 bbnodes) verifies with our bbcheck.
- A fresh build in a second directory reproduces the certificates byte for byte.

## Restart (bench/concorde_resume.sh)

`bench/concorde_resume.sh DIR` picks the furthest checkpoint and appends to `DIR/concorde.log`. Its PID goes
to `DIR/concorde.pid`, so the run can be killed by PID. The script always passes the same `-s`, `-u`, `-Y`,
`-o PROB.opt` and the cut pool `-P PROB.pul`. Set `CONCORDE=` to choose the binary.

| Files present | Mode | Concorde arguments |
|---|---|---|
| `PROB.opt` | finished | none |
| `PROB.res` + `PROB.mas` | tree | `-M PROB.mas -R PROB.res` |
| `PROB.sav` + `PROB.mas` | root | `-M PROB.mas -S PROB.sav` |
| `unit.id` | work unit | `-M PROB.mas -S PROB.<id>` |
| otherwise | fresh | `-t PROB.cyc PROB.tsp` |

What a kill loses:
- **Tree phase.** Only the node task that is running. `PROB.res` is rewritten atomically after every task,
  and every active node's LP (cuts and warm start) is in its own `PROB.<id>`. So all branching progress
  survives: finished subtrees, pruned leaves, and the cuts of every open node. The interrupted node is cut
  again from its last saved LP. Example: rw1621 node 36, after 28 min of cutting, restarted from scratch.
- **Root phase.** The rounds since the last `PROB.sav` (written each round) and the pool additions since
  the last `PROB.pul`. There is no `.res` before the first branch. A resumed root continues cutting, so its
  bound can differ from an uninterrupted run (uy734: 79062.55 against 79045.72).
- **Other details.**
  - `-M` is required.
  - Pass `-Y` again on every restart, or leaves are deleted.
  - `O*` files (Concorde's previous versions) do no harm.
  - `PROB.sol` is only the best tour so far; the finish marker is `PROB.opt`.
  - Node files are portable: rw1621 was stopped on the laptop and resumed on the VM.

Tests:
- **uy734**, uninterrupted run 79114, 23 bbnodes:
  1. Fresh start, killed by PID in root round 4.
  2. Resumed in root mode.
  3. Killed after 3 splits.
  4. Resumed in tree mode: 79114, 33 bbnodes.
  5. Its certificate verifies.
- **rw1621**, record tour 26056; the optimum is 26051:
  1. Killed in root round 6, then resumed.
  2. Killed in tree task 1, then resumed.
  3. Stopped at task 37 (lead's request), then resumed on the VM.
  4. Finished on the VM: **Optimal Solution 26051** (the known optimum; Concorde found the 26051 tour
     during the tree), 321 bbnodes, 4749 s total branching time across the five sessions.
  5. Its certificate fails bbcheck as it should: it carries the 26056 `.mas` tour (see "The tour").
  6. Confirmation run from the 26051 tour (`work/rw1621-opt`): killed by an outside SIGTERM at task 189,
     resumed in tree mode with the same script (RW_CONFIRM).

## Work units (T3): volunteers prove subtrees

A block proof is a binary B&B tree. An open leaf is a self-contained subproblem: its node file holds the LP
with all cuts and the branch history from the root. Concorde can start from it (`-M PROB.mas -S PROB.<id>`).
It then cuts and branches, and writes leaves whose history is the full path. So a unit's leaves fit under
the server's tree.

```
# server: run the top of the tree for a while, then stop it (kill by PID)
tools/proof/units.sh list DIR                # open leaves without a unit
tools/proof/units.sh make DIR ID             # DIR/units/ID: PROB.mas PROB.pul PROB.<ID> ub.txt unit.id
# volunteer
bench/concorde_resume.sh DIR/units/ID        # resumable; returns PROB.res + leaf files + PROB.opt
# server
tools/proof/mkproof PROB                     # grafts units/<id>/PROB.res; open leaves -> partial
tools/bbcheck/bbcheck -p PROB.tsp PROB.allproof   # exit 2 "PARTIAL: k open leaves", exit 0 when complete
```

How mkproof grafts:
- An open leaf X of the top `.res` is replaced by the tree in `units/X/PROB.res`, whose root must be X.
- A finished unit that pruned at its start node has no `.res`. mkproof then takes X's leaf file from
  `units/X/`, provided `PROB.opt` exists and the file holds an exact dual.
- Leaves that are still open are written without a dual.

**Edge elimination.** A unit must not eliminate edges at its start node. Concorde's elimination there is
valid only inside the subtree, and bbcheck only replays the root's elimination. Our patch turns it off for
`-Y` runs whose start node is not the root.

Shown on two instances:
- **att532:** the top run was stopped after the root split (2 open leaves). Two units ran (3 s and 19 s,
  both pruned at the start node). After the merge, "Verified optimal value: 27686".
- **uy734:** the top run was stopped after the root split (gap 68). Unit 1 branched, was killed after 3
  splits and resumed in tree mode (19 bbnodes). Unit 2 took 7 bbnodes. The partial merge (unit 2 running,
  unit 1 killed) reported 5 OPEN leaves with exit 2. The final merge has 27 tree nodes and 14 leaves, and
  verifies "optimal value 79114". Held-Karp check: 84 of 109 cuts verified; the 25 29-tooth cuts are not
  (see the open problem below).

### Design for the volunteer service (not built)

- **Unit file.** `PROB.mas` + node file + `ub.txt`, plus `PROB.pul` (optional, only for speed). For jv
  this is about 21 MB raw, dominated by the explicit matrix inside `PROB.mas`. Volunteers already holding
  the block data could rebuild `.mas` locally; then the unit is about 150 KB.
- **Return.** `PROB.res` + leaf files. A leaf file is about 40–60 KB for uy734 and about 140 KB for jv.
- **Server work per return.** One `mkproof` + `bbcheck -p` over the whole tree (jv: 1.3 s + 1.5 s). Accept
  the unit if all its leaves verify; otherwise reject it and reissue it.
- **New Held-Karp cuts.** Check every new Held-Karp cut a unit brings with `bbcheck -c` (embarrassingly
  parallel; it can itself be a volunteer task, re-checked by a second volunteer). Cap the cost: drop the
  unit if a cut exceeds the Held-Karp search limit.
- **Splitting further.** A slow unit can be split again with `units.sh` inside its directory. Nested
  `units/` are not grafted yet.
- **Cheating.** bbcheck recomputes every bound and re-proves every cut, so wrong duals and fake cuts fail.
  This holds only if the dual-sign patch is in and `-s` (or `hkcheck.sh`) is used. Stock bbcheck accepts a
  wrong-sign dual and unchecked Held-Karp cuts. We have not built an exploit that proves a false optimum.
- **Final proof.** When no leaf is open: full `bbcheck` + `hkcheck.sh` on the merged certificate.

## Open problem: the 29-tooth cuts

Every Held-Karp cut in our certificates verifies quickly except one family: "G 88, 30 cliques, 59 skeleton
atoms", i.e. a handle plus 29 teeth, some sharing an outside node, one with 3 nodes. These are not template
combs. jv has 10 of them (after dropping unused cuts), uy734-units 25, att532 none. bbcheck's Held-Karp search
on one ran for more than 40 min without finishing; `hkcheck.sh` caps each cut with `TMO`.

Tried instead: a **stored cut proof**. bbcheck accepts, per cut, a full B&B certificate on the cut's atom
TSP whose tour value equals the rhs, with template cuts only. `mkproof -T DIR` writes each Held-Karp cut's
atom TSP (`DIR/c<g>/c.tsp`, `c.rhs`), `tools/proof/cutproofs.sh DIR` solves each with Concorde -Y and turns it
into a body (`mkproof -b`), and `mkproof -S DIR` embeds the bodies. On att532's small cuts this worked for
3 of 26. The others failed:
- infeasible leaves (Farkas), which mkproof does not convert;
- atom TSPs of ≤ 9 nodes, which Concorde solves without writing `.mas`;
- non-template cuts inside the sub-run (a stored proof may not use Held-Karp cuts).

The 59-atom TSP of a 29-tooth cut did not finish in 300 s of Concorde (`-V` and `-w` give "Optimal 0.00"
without branching). So these cuts remain unverified (see Measured). Ways forward: Farkas-leaf support plus
a template-only Concorde run on the atom TSP; a faster Held-Karp; or simply more CPU per cut. Until then a
certificate holding such a cut is **conditional** on that cut's validity.

## Caveat: what a block certificate proves

bbcheck proves "the tour in the certificate is optimal for `block.tsp`". Two trust points sit outside the
certificate:
- Rebuild `block.tsp` from the world data: `concorde_block.py write` is deterministic, so compare sha256.
- The dummy-node reduction must be exact: 0 to the ends of each fixed pair, BIG = 10^7 elsewhere. This
  holds while BIG exceeds the record block length; jv's block length is 7.2·10^6.
