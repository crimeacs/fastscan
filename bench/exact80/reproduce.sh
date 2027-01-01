#!/bin/sh
# Run from the repo root. The downloaded corpus and all build products stay in target/.
set -eu
export LC_ALL=C
b=bench/exact80
bin=target/exact80
rows=$bin/chembl.rows
out=$bin/results
mkdir -p "$out"
python3 "$b/download.py"
{
  git rev-parse HEAD
  git status --short --untracked-files=no
  rustc -Vv
  python3 --version
  uname -sm
  if [ "$(uname)" = Darwin ]; then
    sysctl machdep.cpu.brand_string hw.memsize
  else
    lscpu
    grep MemTotal /proc/meminfo
  fi
  echo "Rust flags: see bench/exact80/build.sh and Cargo.toml [profile.release]"
  echo "RUSTFLAGS=${RUSTFLAGS:-}"
  echo "input and output SHA-256 checked by compare.py"
} > "$out/host.txt"
sh "$b/build.sh" compare
pairs=$(mktemp -d "$bin/audit.XXXXXX")
trap 'rm -rf "$pairs"' EXIT
"$bin/released" "$rows" "$pairs/output.bin"
python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$pairs/output.bin" >"$out/output.sha256"
grep -qx 607c4d6f23e3a0f0688eba4b34809d96f3fdcdc838eb0c9492f0eb63a93bff37 "$out/output.sha256"
"$bin/audit" "$rows" "$pairs/output.bin" 809271 > "$out/audit.txt"
python3 "$b/compare.py" "$rows" > "$out/full.csv"
python3 "$b/compare.py" "$rows" --serial > "$out/serial.csv"
