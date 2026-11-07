#!/bin/sh
# Build Concorde (+ save-proof patch), bbcheck (+ dual-sign patch, -p partial and -s strict modes) and mkproof. Sources: docs/proofs.md.
# usage: tools/proof/build.sh DL     (DL holds co031219.tgz, proof071001.tgz, qsopt.PIC.a, qsopt.h)
set -e
DL=$(cd "$1" && pwd); T=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$T/qsopt" && cp "$DL/qsopt.PIC.a" "$T/qsopt/qsopt.a" && cp "$DL/qsopt.h" "$T/qsopt/"
if [ ! -x "$T/concorde/TSP/concorde" ]; then
  (cd "$T" && tar xzf "$DL/co031219.tgz" && cd concorde && patch -p0 < ../patches/concorde-saveproof.patch &&
   CFLAGS="-O3 -fPIC -fcommon -w" ./configure --host=x86_64-pc-linux-gnu --with-qsopt="$T/qsopt" > configure.log &&
   make > make.log 2>&1)
fi
if [ ! -x "$T/bbcheck/bbcheck" ]; then
  (cd "$T" && mkdir -p bbcheck && tar xzf "$DL/proof071001.tgz" -C bbcheck --strip-components=2 && cd bbcheck &&
   patch -p0 < ../patches/bbcheck-dual-sign.patch && patch -p0 < ../patches/bbcheck-modes.patch &&
   sed -i 's/^extern int gethostname (char \*, int);//' bbproof.h &&
   make bbcheck LIBFLAGS="-lm -lpthread" CFLAGS="-O3 -g -w -fcommon -D_REENTRANT")
fi
B="$T/bbcheck"; C="$T/concorde"
gcc -O2 -w -fcommon -I"$C/INCLUDE" -I"$B" -o "$T/proof/mkproof" "$T/proof/mkproof.c" "$B/bbcuts.o" "$B/bbutil.o" \
  "$B/bbsafe.o" "$B/bbbigguy.o" "$B/bbheld.o" "$B/bbio.o" "$B/bbprice.o" "$C/concorde.a" "$T/qsopt/qsopt.a" -lm -lpthread
echo "built: $C/TSP/concorde $B/bbcheck $T/proof/mkproof"
