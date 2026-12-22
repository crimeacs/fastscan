#!/bin/bash
# judge.sh CANDIDATE_REPO [ROUNDS] : builds the candidate with the trusted harness and prints its score,
# the time for 673,148 fingerprints in ms. Lower is better. Background load is divided out by
# alternating with a fixed reference build. One evaluation runs at a time.
set -euo pipefail
home=$(cd "$(dirname "$0")/.." && pwd); data=$HOME/.cache/fastscan; cand=$(cd "$1" && pwd); rounds=${2:-4}
work=$(mktemp -d "$data/eval.XXXXXX"); trap 'rm -rf "$work"' EXIT
mkdir "$work/crate"; cp -R "$cand/src" "$cand/Cargo.toml" "$work/crate/"; cp -R "$home/eval" "$work/crate/eval"
if grep -q '^\[.*dependencies' "$work/crate/Cargo.toml"; then echo "REJECTED: no dependencies allowed" >&2; exit 1; fi
if [ -e "$work/crate/build.rs" ] || grep -rnE 'std::(fs|process|env|net)|include_bytes|include_str|libc|\.cache' "$work/crate/src/join.rs" "$work/crate/src/search.rs" "$work/crate/src/par.rs" >&2; then echo "REJECTED: join must not touch files, processes or the environment" >&2; exit 1; fi
exec 9>"$data/lock"
/usr/bin/perl -e 'use Fcntl ":flock"; open(my $f, ">&=", 9); flock($f, LOCK_EX) or die'
if ! (cd "$work/crate/eval" && CARGO_TARGET_DIR="$data/target" cargo build --release 2>"$work/log"); then grep -E -A6 '^error' "$work/log" | head -40 >&2; echo "REJECTED: build failed" >&2; exit 1; fi
cp "$data/target/release/judge" "$work/judge"
for set in CDY TPC.EHZ hec3; do echo "$set: $("$work/judge" "$data" $set 1)"; done
best=99999999; ref=99999999; cyc=0; recall=0
for r in $(seq "$rounds"); do
  read -r m _ _ <<< "$("$data/reference" "$data" all9 1)"; ref=$(echo "$m $ref" | awk '{print ($1<$2)?$1:$2}')
  out=$("$work/judge" "$data" all9 1); read -r m c recall <<< "$out"; best=$(echo "$m $best" | awk '{print ($1<$2)?$1:$2}'); cyc=$c
done
base=$(cat "$data/reference.ms")
echo "all9: best $best ms, $cyc Gcyc, recall $recall; reference now $ref ms, quiet $base ms"
echo "SCORE: $(echo "$best $ref $base" | awk '{printf "%.1f", $1/$2*$3}')"
