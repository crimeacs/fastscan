#!/bin/bash
# bench.sh N TOOL RUN : one tool on the first N proteins; prints cycles, instructions, peak memory, then recall
set -e
D=~/.cache/fastscan-planetary/scaling; S=~/.cache/fastscan-planetary/target-pk/release/scale; H=$(cd "$(dirname "$0")/.." && pwd)
n=$1; t=$2; W=$D/$t.$n.$3; mkdir -p "$W"; L=$D/$t.$n.$3.log
[ -f $D/$n.fa ] || { head -n $((2*n)) $D/all.fa > $D/$n.fa.$$ && mv $D/$n.fa.$$ $D/$n.fa; }
case $t in
fs) /usr/bin/time -l -o $W/time $S cluster $D $n 0.40 ${LIMIT:-1000000000} > $L 2>&1; f=$D/fs.$n.tsv;;
pk) /usr/bin/time -l -o $W/time $S packed $D $n > $L 2>&1; f=$D/pk.$n.tsv;;
bd) /usr/bin/time -l -o $W/time $S banded $D $n > $L 2>&1; f=$D/bd.$n.tsv;;
mm1|mm2) mmseqs createdb $D/$n.fa $W/db -v 1 > /dev/null
  "$H/count_mmseqs.sh" $W/time linclust $W/db $W/clu $W/tmp --linclust-version ${t#mm} --min-seq-id 0.9 -c 0.8 --cov-mode 0 --threads 8 --split-memory-limit 10G -v 2 > $L 2>&1
  mmseqs createtsv $W/db $W/db $W/clu $W/out.tsv -v 1 > /dev/null; f=$W/out.tsv;;
dm) diamond makedb --in $D/$n.fa -d $W/db --quiet
  /usr/bin/time -l -o $W/time diamond linclust -d $W/db -o $W/out.tsv --approx-id 90 --member-cover 80 --threads 8 -M 10G --quiet > $L 2>&1; f=$W/out.tsv;;
esac
awk -v t="$t $n run $3" '/instructions/{i+=$1}/cycles/{c+=$1}/peak memory/{if($1>m)m=$1}/real/{s+=$1}END{printf "%s: gcyc=%.1f ginstr=%.0f peak_gb=%.1f secs=%.0f\n",t,c/1e9,i/1e9,m/1e9,s}' $W/time
case $t in fs|pk|bd) cat $L;; esac
$S score $D $n $f
find "$W" -mindepth 1 ! -name time ! -name out.tsv -delete
