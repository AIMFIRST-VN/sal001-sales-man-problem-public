# Licence audit: what we may ship and what the installer must download

Read on 2026-10-30. This is an engineering audit, not legal advice. Every quote below was read from the
URL next to it on that date. Before a token with real value goes live, a lawyer should read this, and the
authors named here should be asked in writing (see "Consequences for a token reward").

## Summary

| Component | Licence (as read) | In the public repo? | How users get it |
| --- | --- | --- | --- |
| LKH-3 (Helsgaun) | academic and non-commercial use, all rights reserved | **No**: no source, no binary, no patch that carries its code | `osmp/install.sh` downloads the author's tarball, checks a pinned sha256, builds locally |
| Concorde (Applegate, Bixby, Chvátal, Cook) | academic research use; other uses need a licence from W. Cook | **No** | proof workers download it from Waterloo themselves (future T3 installer) |
| QSopt 1.0 (LP solver used by Concorde) | no licence text on the download pages; binary-only distribution | **No** | download from Waterloo, same terms as Concorde until told otherwise |
| QSopt_ex 2.5.10 / 2.6 (exact LP) | GPL (page says "Version 2.1 or later") **or** research-only, user's choice; jonls fork: GPL-3.0-or-later | Could ship under GPL, but **don't** link it into a Concorde binary we distribute | build from source at install |
| GA-EAX (Nagata) | MIT, Copyright (c) 2021 Yuichi Nagata | **Yes**, with its MIT notice; our patches too | ship or download, both fine |
| World TSP data (Waterloo) | no licence stated; built from NIMA/NGA GNS and USGS GNIS (US government data) | **No** (world.tsp.gz, .npy arrays, record tours) | server operators download world.tsp.gz from Waterloo; volunteers only receive block coordinates from our server |
| Our code | none yet: proposal **MIT** (see below) | Yes | - |

## Sources and quotes

**LKH-3**, http://webhotel4.ruc.dk/~keld/research/LKH-3/ . The site did not answer from our network on
2026-10-30 (connect timeouts, also for http://akira.ruc.dk); the text was read from the Internet Archive copy
https://web.archive.org/web/20251115084805/http://webhotel4.ruc.dk/~keld/research/LKH-3/ (page says
"Version 3.0.13 (November 2024)"):

> The code is distributed for academic and non-commercial use. The author reserves all rights to the code.

There is no permission to redistribute. So the repo carries no LKH source, no binary, and no patch file that
contains LKH lines. `tools/patches/lkh-3.0.8-elkai-cli.diff` contains LKH source lines (diff context and
changed lines of LKHmain.c from the elkai copy): **remove it from the public tree** (the client no longer
needs it, it runs stock LKH). The installer pins LKH-3.0.10 (sha256
`c7432409e359f4b712983be8670b351b20875de1be93d7b1a074c45e1744f910`), because that is the newest official
tarball whose bytes we could fetch and hash (via the archive copy of the author's site,
https://web.archive.org/web/20251223012825/http://akira.ruc.dk/~keld/research/LKH-3/LKH-3.0.10.tgz). Move the pin
to 3.0.13 once the site answers. The archive is only a fallback mirror; the hash check makes any mirror safe.

**Concorde**, https://www.math.uwaterloo.ca/tsp/concorde/downloads/downloads.htm :

> The full source code to the Concorde network optimization package, as well as executables for various
> platforms, and a Windows graphical user interface to Concorde's traveling salesman solver are available for
> academic research use; for other uses, contact William Cook for licensing options.

The same wording is on https://www.math.uwaterloo.ca/tsp/concorde.html . No redistribution grant, so no
Concorde source, binaries or patches (for example a `concorde-saveproof.patch`) in the public repo. A proof
worker installs Concorde from Waterloo on their own machine.

**QSopt**, https://www.math.uwaterloo.ca/~bico/qsopt/ and
https://www.math.uwaterloo.ca/~bico/qsopt/downloads/downloads.htm : these pages offer binaries and libraries
but state **no licence** (we searched them for "licen", "academic", "commercial"). Treat QSopt like Concorde
(academic research use; ask W. Cook) and never redistribute it.

**QSopt_ex**, https://www.math.uwaterloo.ca/~bico/qsopt/ex/ :

> This code may be used under the terms of the GNU General Public License (Version 2.1 or later) as published
> by the Free Software Foundation. Alternatively, use is granted for research purposes only. It is your choice
> of which of these two licenses you are operating under.

("GPL Version 2.1" does not exist; it probably means GPL 2 or later, or LGPL 2.1. Ask before relying on it.)
The maintained fork https://github.com/jonls/qsopt-ex (README, and GitHub reports GPL-3.0) says it was
"released by Daniel Espinoza et al. version 2.5.10 under the GPL 3 (or later)". Consequence: a binary that
links GPL QSopt_ex with academic-only Concorde cannot be distributed by us (the GPL forbids adding the
academic restriction). Building it on the volunteer's own machine is private use and fine.

**GA-EAX**, https://github.com/nagata-yuichi/GA-EAX , LICENSE file
https://raw.githubusercontent.com/nagata-yuichi/GA-EAX/main/LICENSE : "MIT License, Copyright (c) 2021 Yuichi
Nagata". We may ship it and our patches (`tools/patches/ga-eax-*`) in any project, commercial included, as long
as the copyright and permission notice travel with the copies.

**World TSP**, https://www.math.uwaterloo.ca/tsp/world/ : "we put together data from the National Imagery and
Mapping Agency database of geographic feature names and data from the Geographic Names Information System
(GNIS), to create a 1,904,711-city instance". The page links world.tsp.gz and the record tours but states no
licence or terms; contact: bico@uwaterloo.ca ("We will be most happy to report any improved tour or improved
lower bound that you may find."). The underlying GNS/GNIS data are US government works. Ours to do: don't
re-host the full instance or the record tours; credit the page and the record holders (Nagata 2025, Helsgaun
2021, Clarist); ask bico@uwaterloo.ca whether serving block coordinates to volunteers is fine (we expect yes).
Tracked files derived from it: `instances/world50k.tsp` (a 50,000-city window, rescaled) and
`bench/world_hotspots.json` (1-degree cell statistics, no coordinates of single cities): keep the json, drop or
ask about world50k. `instances/xmc10150.tsp` is from the Bonn VLSI collection on the Waterloo VLSI page
(https://www.math.uwaterloo.ca/tsp/vlsi/ , contributed by Andre Rohe); we did not find a licence for it either:
drop it from the public tree or ask.

## Consequences for a token reward

The licences of LKH-3, Concorde and QSopt allow academic / non-commercial (Concorde: "academic research") use
only. A coin that is only a score, never sold or exchanged, keeps the project close to a research contest.
**A token that can be traded or redeemed for money changes that**: we would be paying people for running
software whose licence excludes commercial use, and the project itself becomes a commercial operation built on
it. The licences restrict use of the code, not ownership of the tours, but a reward economy built around
running LKH/Concorde is exactly what "non-commercial" is meant to exclude. Options, best first:

1. Before launch, ask Keld Helsgaun (LKH) and William Cook (Concorde, QSopt) in writing for permission to use
   their code in a volunteer project with a reward token. Both have a history of supporting record attempts.
2. Until permission is granted, launch coins as non-transferable points (no sale, no exchange, no cash value),
   stated in the README.
3. Make the default worker engine one we may use commercially: GA-EAX (MIT) for tour units, our own code for
   the rest, and LKH only as an opt-in for volunteers who run it under their own academic licence.
4. Proof units (T3) depend on Concorde + QSopt: they need option 1 before any paid launch.

## Our code: licence proposal

Recommendation: **MIT** for everything we wrote (client, server, bench scripts, board, docs), file `LICENSE`
(copyright "the openSalesManProblem contributors"). Why:

- It is the licence of the one third-party solver we may ship (GA-EAX), so the repo stays one simple licence.
- Volunteers and other record hunters can reuse the client, the scoring code and the block tools anywhere,
  including in research codes under other licences; nothing to sign.
- The project's trust comes from open verification (server re-scores every tour, hash-chained ledger), not
  from forcing forks to publish; a copyleft licence would not add security.

Alternatives considered: Apache-2.0 (adds a patent grant and a NOTICE file; worth it only if contributors from
companies ask for it); AGPL-3.0 for `osmp/server.py` (would force public forks of the server to publish their
changes; it also scares off contributors and bots that embed the MCP client, and it does not stop a fork from
running a different ledger). Contributions: inbound = outbound (contributors license their changes under
MIT), stated in CONTRIBUTING.md; no CLA.
