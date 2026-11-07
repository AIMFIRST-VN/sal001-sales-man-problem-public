#!/bin/sh
# Held-Karp check of the unclassified cuts of a certificate, one bbcheck -c g:g+1 per cut, JOBS in parallel
# (TMO=seconds caps each cut). The cut list comes from mkproof -v ("hk cut g: ..."). Logs: OUT/hk.<g>.log.
# usage: [TMO=3600] tools/proof/hkcheck.sh TSP PROOF HKLIST OUT [JOBS=20]
B=$(cd "$(dirname "$0")/../bbcheck" && pwd)/bbcheck
TSP=$1; PF=$2; L=$3; OUT=$4; J=${5:-20}; mkdir -p "$OUT"; : > "$OUT/rc.txt"; s=$(date +%s)
awk '/^hk cut/ {sub(":", "", $3); print $3}' "$L" | xargs -P "$J" -I{} sh -c \
  "nice -n 19 timeout ${TMO:-0} '$B' -c {}:\$(({} + 1)) '$TSP' '$PF' > '$OUT/hk.{}.log' 2>&1; echo \"{} \$?\" >> '$OUT/rc.txt'"
n=$(grep -c '^hk cut' "$L"); ok=$(awk '$2 == 0' "$OUT/rc.txt" | wc -l)
to=$(awk '$2 == 124' "$OUT/rc.txt" | wc -l); bad=$(awk '$2 != 0 && $2 != 124' "$OUT/rc.txt" | wc -l)
echo "$PF: $n Held-Karp cuts: $ok verified, $to timed out (${TMO:-no} s), $bad failed; $(( $(date +%s) - s )) s wall, $J jobs"
