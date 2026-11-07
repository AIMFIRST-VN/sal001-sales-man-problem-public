# Contributing

Thanks for helping. Small pull requests with one idea each are easiest to review.

## Code

- Python 3.8+ for `osmp/client.py` (standard library only: it must run on a fresh machine). The server may use
  numpy; nothing else without a good reason. No frameworks.
- Keep the style of the file you touch: compact code, a short module docstring with a `usage:` line, comments
  only where the reason is not obvious.
- Run the tests before you send a change: `python3 -m pytest tests/`. A change to scoring, the ledger or the
  API needs a test.
- Benchmarks (`bench/`) write one JSON line per run; say in the commit message what you measured and on what.

## Third-party code and data

Read [docs/LICENSES.md](docs/LICENSES.md) first. Never commit LKH, Concorde or QSopt sources, binaries or patches
that contain their code, the World TSP instance, or record tours: installers download them. MIT-licensed code
(such as GA-EAX) may be added with its licence notice.

## Security and the ledger

Report a way to get coins without doing the work (or to take someone else's) privately to the maintainers
before opening an issue. Never post your `~/.osmp/secret`.

## Licence

By contributing you agree that your contribution is licensed under the MIT licence of this repository
([LICENSE](LICENSE)). No CLA.
