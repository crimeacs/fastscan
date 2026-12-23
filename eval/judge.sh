#!/bin/bash
# judge.sh CANDIDATE_REPO [ROUNDS] : builds the candidate with the trusted harness and prints its score,
# billions of CPU cycles over all threads for 673,148 fingerprints. Lower is better. Cycles repeat
# within a few percent on a busy machine, where time varies by 15%. One evaluation runs at a time.
# Run data.sh once first.
set -euo pipefail
home=$(cd "$(dirname "$0")/.." && pwd); data=$HOME/.cache/fastscan; cand=$(cd "$1" && pwd); rounds=${2:-2}
work=$(mktemp -d "$data/eval.XXXXXX"); trap 'rm -rf "$work"' EXIT
mkdir "$work/crate"; cp -R "$cand/src" "$cand/Cargo.toml" "$work/crate/"; cp -R "$home/eval" "$work/crate/eval"
if grep -q '^\[.*dependencies' "$work/crate/Cargo.toml"; then echo "REJECTED: no dependencies allowed" >&2; exit 1; fi
if [ -e "$work/crate/build.rs" ] || grep -rnE 'std::(fs|process|env|net)|include_bytes|include_str|libc|\.cache' "$work/crate/src/join.rs" "$work/crate/src/search.rs" "$work/crate/src/par.rs" >&2; then echo "REJECTED: join must not touch files, processes or the environment" >&2; exit 1; fi
exec 9>"$data/lock"
/usr/bin/perl -e 'use Fcntl ":flock"; open(my $f, ">&=", 9); flock($f, LOCK_EX) or die'
if ! (cd "$work/crate/eval" && CARGO_TARGET_DIR="$data/target" cargo build --release --example judge 2>"$work/log"); then grep -E -A6 '^error' "$work/log" | head -40 >&2; echo "REJECTED: build failed" >&2; exit 1; fi
cp "$data/target/release/examples/judge" "$work/judge"
for set in CDY TPC.EHZ GTM.EHZ quiet3 hec3; do line=$("$work/judge" "$data" $set 1); echo "$set (ms, Gcyc, recall, isolated): $line"; done
low() { echo "$1 $2" | awk '{print ($1<$2)?$1:$2}'; }
ms=99999999; gcyc=99999999; refms=99999999; refgcyc=99999999
for r in $(seq "$rounds"); do
  line=$("$data/reference" "$data" all9 1); read -r m c _ <<< "$line"; refms=$(low "$m" "$refms"); refgcyc=$(low "$c" "$refgcyc")
  line=$("$work/judge" "$data" all9 1); read -r m c recall lone <<< "$line"; ms=$(low "$m" "$ms"); gcyc=$(low "$c" "$gcyc")
done
echo "all9: $ms ms, $gcyc Gcyc, recall $recall, isolated $lone (reference: $refms ms, $refgcyc Gcyc)"
# Fewer cycles only help if all threads still work: time must improve about as much as cycles.
if awk "BEGIN{exit !($ms/$refms > 1.25*$gcyc/$refgcyc)}"; then echo "REJECTED: time did not follow cycles (idle threads?), or the machine is too busy; run again" >&2; exit 1; fi
echo "SCORE: $gcyc"
