#!/bin/sh
set -eu
out=target/exact80
CARGO_TARGET_DIR="$out" CARGO_PROFILE_RELEASE_PANIC=unwind cargo build --release --locked --lib
rustc --edition 2024 --test --cfg force_index -C opt-level=3 -C lto \
    --extern fastscan="$out/release/libfastscan.rlib" bench/exact80/main.rs -o "$out/tests"
"$out/tests"
