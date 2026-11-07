#!/bin/sh
# openSalesManProblem client install: builds the official LKH-3 (pinned sha256) under ~/.osmp and writes
# ~/.osmp/config.json. Needs python3 (3.8+), a C compiler and make. Safe to re-run: it resumes.
# usage: sh osmp/install.sh [--server URL] [--cores N] [--minutes M]
set -e
here=$(cd "$(dirname "$0")" && pwd)
command -v python3 >/dev/null || { echo "python3 not found (Debian/Ubuntu: sudo apt install python3; macOS: xcode-select --install)"; exit 1; }
python3 -c 'import sys; sys.exit(sys.version_info < (3, 8))' || { echo "python3 >= 3.8 needed"; exit 1; }
python3 "$here/client.py" --setup "$@"
echo "start working:  python3 $here/client.py      (Ctrl-C stops, run again to continue)"
