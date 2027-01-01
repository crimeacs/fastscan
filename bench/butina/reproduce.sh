#!/bin/sh
# From the repository root in an environment with the local Python wheel installed.
set -eu
b=bench/butina
out=target/butina
mkdir -p "$out"
python3 bench/exact80/download.py
sh bench/exact80/build.sh
tmp=$(mktemp -d "$out/pairs.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
target/exact80/released target/exact80/chembl.rows "$tmp/reference.bin"
target/exact80/audit target/exact80/chembl.rows "$tmp/reference.bin" 91735423
python3 "$b/subsets.py"
python3 "$b/verify.py" "$tmp/reference.bin"
python3 "$b/measure.py" > "$out/full.csv"
python3 "$b/summary.py" "$out/full.csv"
