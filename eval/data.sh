#!/bin/bash
# data.sh : builds the evaluation data in ~/.cache/fastscan from public files. It downloads 54 MB of
# waveforms from Stanford's FAST repository, makes the fingerprints, and compares all pairs
# exactly. Takes about ten minutes. The truth files can be made on any system; the reference at the end and the
# score of the judge need macOS on Apple silicon, because they count cycles. Elsewhere, run `judge` itself for the
# recall: target/release/examples/judge ~/.cache/fastscan CDY 1
set -euo pipefail
home=$(cd "$(dirname "$0")/.." && pwd); data=$HOME/.cache/fastscan; commit=f4d5e39
mkdir -p "$data/sac"; cd "$data"
(cd "$home" && CARGO_TARGET_DIR="$data/target" cargo build --release)
(cd "$home/bench" && CARGO_TARGET_DIR="$data/target" cargo build --release --example bench)
cp target/release/fastscan target/release/examples/bench sac/
# station.channel, lowest and highest frequency, file
while read -r name low high file; do
  [ -s "sac/$name" ] || curl -sfL "https://raw.githubusercontent.com/stanford-futuredata/FAST/$commit/data/waveforms${name%.*}/Deci5.Pick.19991015130000.CI.$name.sac$file" -o "sac/$name"
  sac/fastscan fingerprint "sac/$name" "$name.fp" 20 "$low" "$high" 6 0.2 32 5 200 32 8 --even
done <<'LIST'
CDY.EHZ 0 10
CPM.EHZ 1 10 .hp1
GTM.EHZ 1 6 .bp1to6
RMM.EHZ 0 10
RMR.EHZ 1 6 .bp1to6
TPC.EHZ 1 5 .bp1to5
HEC.BHE 2 10 .hp2
HEC.BHN 2 10 .hp2
HEC.BHZ 2 10 .hp2
LIST
cp CDY.EHZ.fp CDY.fp
cat HEC.BH{E,N,Z}.fp > hec3.fp
cat {TPC,GTM,RMR}.EHZ.fp > quiet3.fp
cat {CDY,CPM,GTM,RMM,RMR,TPC}.EHZ.fp hec3.fp > all9.fp
for set in CDY TPC.EHZ GTM.EHZ quiet3 hec3 all9; do sac/bench truth $set.fp 115 8 $set; done
# The join as it was first published here, to compare with on the same machine.
old=$(mktemp -d "$data/old.XXXXXX"); trap 'rm -rf "$old"' EXIT
(cd "$home" && git archive e7cd589 src Cargo.toml) | tar -x -C "$old"; cp -R "$home/eval" "$old/"
(cd "$old/eval" && CARGO_TARGET_DIR="$data/target" cargo build --release --example judge); cp target/release/examples/judge reference
