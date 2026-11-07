#!/bin/sh
# Proof work units: cut a stopped Concorde -Y run into its open B&B leaves, one directory each.
#   list DIR      ids of the open leaves of DIR/PROB.res (no children, not done) without a unit dir yet
#   make DIR ID   DIR/units/ID: PROB.mas, PROB.pul, the node file PROB.<ID>, ub.txt (= the .res upper bound), unit.id
# A unit is run (and resumed after a kill) with bench/concorde_resume.sh DIR/units/ID; tools/proof/mkproof
# then grafts every finished unit under its leaf (open ones make a partial certificate: bbcheck -p).
# usage: PROB=block tools/proof/units.sh list|make DIR [ID]
set -e
N=${PROB:-block}; cd "$2"
case "$1" in
list) awk 'NR == 1 {next} $3 == -1 && $4 == -1 && $1 != 5 {print $2}' "$N.res" |
      while read -r i; do [ -d "units/$i" ] || echo "$i"; done ;;
make) F=$N.$(printf %03d "$3"); [ -f "$F" ] || { echo "no node file $F" >&2; exit 1; }
      mkdir "units/$3" 2>/dev/null || mkdir -p "units/$3"
      cp "$N.mas" "$F" "units/$3/"; [ -s "$N.pul" ] && cp "$N.pul" "units/$3/"
      awk 'NR == 1 {printf "%.0f\n", $3}' "$N.res" > "units/$3/ub.txt"; echo "$3" > "units/$3/unit.id"
      echo "units/$3: $F, ub $(cat "units/$3/ub.txt")" ;;
*) sed -n '2,8p' "$0"; exit 1 ;;
esac
