# Contributing to Fastscan

Start with the [three-record example](README.md#try-it). The default build needs Rust 1.88 or newer.
The command-line entry point is [src/main.rs](src/main.rs). The [library overview](src/lib.rs)
links to the search routines. The [exact experiment](bench/exact80/) builds separately.

## Report a problem

[Open an issue](https://github.com/crimeacs/fastscan/issues/new) with the command, expected result,
actual result, operating system, CPU and `fastscan --version`. For source builds include
`git rev-parse HEAD` and enabled features. A release and a development build can share a version number.

For a missed match, include the smallest synthetic input you can, the threshold, and which two records
you expected to match. Say how you computed similarity. A fingerprint score and a word comparison can differ.
Remove private paths, recordings and identifying data before posting.

## Test a change

Run from the repository root. The first command checks both thresholds in the README.

```sh
cargo test --locked --test cli readme_quickstart
cargo test --release --locked
cargo test --locked --features music --test music
cargo clippy --locked --all-targets --features music -- -D warnings
```

For changes to the exact join, run `sh bench/exact80/test.sh` and follow its
[reproduction guide](bench/exact80/README.md). For other benchmarks see
[the dataset and evaluation notes](docs/benchmarks.md).

## Send a pull request

Keep the patch focused. Explain the user-visible change and include a failing example or regression test.
Document new options in the command help and README, and put compatibility changes in the
[unreleased changelog](CHANGELOG.md#unreleased).

For performance work, compare the same input and thread budget on both revisions. Report recall or
compare complete pair IDs for exact methods. Include the CPU, compiler flags, peak memory, repeated
timings and, where available, cycles and instructions. Specify whether file I/O, index construction
and result materialization are included. Report slowdowns alongside improvements.
