#!/bin/sh
# Run from the repository root. Keep the benchmark out of the shipped CLI.
set -eu
b=bench/exact80
out=target/exact80
mkdir -p "$out"
CARGO_TARGET_DIR=target cargo build --release --locked --lib
build() {
    rustc --edition 2024 -C target-cpu=native -C opt-level=3 -C lto -C codegen-units=1 \
        -C panic=abort --extern fastscan=target/release/libfastscan.rlib "$@"
}
build "$b/released.rs" -o "$out/released"
build "$b/main.rs" -o "$out/ordered"
build "$b/audit.rs" -o "$out/audit"
if [ "${1:-}" = compare ]; then
    patch -s -o "$out/baseline.rs" "$b/main.rs" < "$b/baseline.patch"
    build "$out/baseline.rs" -o "$out/baseline"
    PART_FACTOR=125 build --cfg partition --cfg force_index -A unused "$out/baseline.rs" -o "$out/partition"
    build --cfg serial "$b/released.rs" -o "$out/released1"
    build --cfg serial "$b/main.rs" -o "$out/ordered1"
    build --cfg serial "$out/baseline.rs" -o "$out/baseline1"
fi
