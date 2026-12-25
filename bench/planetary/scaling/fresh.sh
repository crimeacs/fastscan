#!/bin/bash
# FRESH.md: every tool once on the fresh sample, one after another
F=~/.cache/fastscan-planetary/fresh; S=~/.cache/fastscan-planetary/target-pk/release/scale; H=$(cd "$(dirname "$0")/.." && pwd)
n=$(($(stat -f %z $F/all.end) / 8)); cd $F
sum() { awk -v t="$1" '/instructions/{i+=$1}/cycles/{c+=$1}/peak memory/{if($1>m)m=$1}/real/{s+=$1}END{printf "%s: gcyc=%.1f ginstr=%.0f peak_gb=%.1f secs=%.0f\n",t,c/1e9,i/1e9,m/1e9,s}' "$2"; }
echo "n=$n start $(date +%T)"
for in in all real; do /usr/bin/time -l -o fs.$in.time ./fastscan proteins $in.fa fs.$in.tsv -j 8; sum "fastscan $in.fa" fs.$in.time; done
$S truth $F $n 1000 $n; $S score $F $n fs.all.tsv; date +%T
mkdir -p db; /usr/bin/time -l -o makedb.time diamond makedb --in all.fa -d db/dm --quiet; sum "makedb (apart)" makedb.time
mkdir -p dmtmp; /usr/bin/time -l -o dm.time diamond linclust -d db/dm -o dm.tsv --approx-id 90 --member-cover 80 --threads 8 -M 10G --tmpdir dmtmp --quiet > dm.log 2>&1
sum DIAMOND dm.time; $S score $F $n dm.tsv; date +%T
/usr/bin/time -l -o createdb.time mmseqs createdb all.fa db/mm -v 1 > /dev/null; sum "createdb (apart)" createdb.time
for v in 1 2; do
  "$H/count_mmseqs.sh" mm$v.time linclust db/mm db/clu$v mmtmp$v --linclust-version $v --min-seq-id 0.9 -c 0.8 --cov-mode 0 --threads 8 --split-memory-limit 10G -v 2 > mm$v.log 2>&1
  mmseqs createtsv db/mm db/mm db/clu$v mm$v.tsv -v 1 > /dev/null; sum "Linclust $v" mm$v.time; $S score $F $n mm$v.tsv; date +%T
done
echo finished
