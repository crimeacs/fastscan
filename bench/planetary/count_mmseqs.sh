#!/bin/sh
# count_mmseqs.sh OUT ARGS... : runs MMseqs2 and writes cycles and instructions of each child program to OUT.
# MMseqs2 starts its steps by the name it was called with, so it is called by the name of a wrapper.
set -e
real=$(command -v mmseqs); COUNTS=$1; shift; export COUNTS; : > "$COUNTS"
wrap=$(mktemp -d)/mmseqs
printf '#!/bin/sh\nexec /usr/bin/time -l -a -o "$COUNTS" %s "$@"\n' "$real" > "$wrap"; chmod +x "$wrap"
bash -c 'name=$1; real=$2; shift 2; exec -a "$name" "$real" "$@"' _ "$wrap" "$real" "$@"
awk '/instructions/{i+=$1}/cycles/{c+=$1}END{printf "gcyc=%.1f ginstr=%.0f\n",c/1e9,i/1e9}' "$COUNTS"
