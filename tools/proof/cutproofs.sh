#!/bin/sh
# Stored proofs for Held-Karp cuts: each DIR/c<g>/c.tsp (from mkproof -T DIR) is solved by Concorde -Y and turned
# into a body-only certificate c.body (mkproof -b), which mkproof -S DIR embeds. A cut whose optimum is not its rhs,
# or whose run needs non-template cuts, keeps its Held-Karp check (see DIR/c<g>/why).
# usage: tools/proof/cutproofs.sh DIR [JOBS=20]
T=$(cd "$(dirname "$0")/.." && pwd); J=${2:-20}
ls -d "$1"/c*/ | xargs -P "$J" -I{} sh -c "cd {} && rm -f c.body why &&
  nice -n 19 '$T/concorde/TSP/concorde' -s 1 -Y -o c.opt c.tsp > concorde.log 2>&1 &&
  opt=\$(awk '/Optimal Solution:/ {printf \"%d\", \$3}' concorde.log) &&
  if [ \"\$opt\" != \"\$(cat c.rhs)\" ]; then echo \"optimum \$opt, rhs \$(cat c.rhs)\" > why;
  elif ! nice -n 19 '$T/proof/mkproof' -q -b -o c.body c > mkproof.log 2>&1; then rm -f c.body; tail -1 mkproof.log > why; fi"
echo "$1: $(ls "$1"/c*/c.body 2>/dev/null | wc -l) sub-proofs, $(ls "$1"/c*/why 2>/dev/null | wc -l) not provable this way"
