#!/bin/sh
# Start or resume a Concorde block proof in DIR (bench/concorde_block.py layout: PROB.tsp, ub.txt, PROB.cyc).
# Picks the furthest checkpoint Concorde left behind and appends to DIR/concorde.log:
#   PROB.opt            -> finished (the optimal tour; PROB.sol is only the best tour so far)
#   PROB.res            -> branching phase: -M PROB.mas -R PROB.res (tree + node files PROB.<id>)
#   PROB.sav + PROB.mas -> root phase: -M PROB.mas -S PROB.sav (root LP as of its last cutting round)
#   unit.id             -> work unit (tools/proof/units.sh): -M PROB.mas -S PROB.<id> (the open node's file)
#   otherwise           -> fresh: -t PROB.cyc (record tour = node order, needed by tools/proof/mkproof)
# Always -Y (keep leaf files for the certificate), the same -u (ub.txt) and PROB.pul cut pool if present.
# What a kill loses is in docs/proofs.md (the node being processed; in the root phase, the current round).
#
# usage: bench/concorde_resume.sh DIR        env: PROB=block CPU=<core for taskset> NICE=10 SEED=1 CONCORDE=...
#        nohup bench/concorde_resume.sh work/concorde-jv >/dev/null 2>&1 &     (pid in DIR/concorde.pid)
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CONCORDE=${CONCORDE:-$ROOT/tools/concorde/TSP/concorde}
cd "$1"; N=${PROB:-block}
if [ -f "$N.opt" ]; then echo "$1: finished ($N.opt)"; exit 0; fi
UB=""; [ -f ub.txt ] && UB="-u $(cat ub.txt)"
POOL=""; [ -s "$N.pul" ] && POOL="-P $N.pul"
if [ -f "$N.res" ] && [ -f "$N.mas" ]; then
  MODE=tree; ARGS="-M $N.mas -R $N.res $POOL"
elif [ -f "$N.sav" ] && [ -f "$N.mas" ]; then
  MODE=root; ARGS="-M $N.mas -S $N.sav $POOL"
elif [ -f unit.id ]; then
  MODE=unit; ARGS="-M $N.mas -S $N.$(printf %03d "$(cat unit.id)") $POOL"
else
  MODE=fresh; ARGS=""; [ -f "$N.cyc" ] && ARGS="-t $N.cyc"; ARGS="$ARGS $N.tsp"
fi
PIN=""; [ -n "$CPU" ] && PIN="taskset -c $CPU"
echo "== $(date '+%F %T') $MODE: concorde -s ${SEED:-1} -Y $UB -o $N.opt $ARGS" >> concorde.log
echo $$ > concorde.pid
exec $PIN nice -n "${NICE:-10}" "$CONCORDE" -s "${SEED:-1}" -Y $UB -o "$N.opt" $ARGS >> concorde.log 2>&1
