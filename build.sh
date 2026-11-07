#!/bin/sh
# Inline the engine and experiment results into the published page.
cd "$(dirname "$0")" && python3 - <<'PY'
s = open('src/page.html').read()
s = s.replace('/*ENGINE*/', open('src/engine.js').read()).replace('/*RESULTS*/', open('src/results.json').read())
open('gravity-salesman.html', 'w').write(s)
PY
