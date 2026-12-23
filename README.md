# fastscan

[![CI](https://github.com/crimeacs/fastscan/actions/workflows/test.yml/badge.svg)](https://github.com/crimeacs/fastscan/actions/workflows/test.yml)
[![Crates.io](https://img.shields.io/crates/v/fastscan-cli.svg)](https://crates.io/crates/fastscan-cli)
[![PyPI](https://img.shields.io/pypi/v/fastscan.svg)](https://pypi.org/project/fastscan/)
[![npm](https://img.shields.io/npm/v/fastscan-clones.svg)](https://www.npmjs.com/package/fastscan-clones)

**Finds everything that occurs twice.** Give it a codebase, a dataset, a list of molecules or a day of ground
motion, and it finds all similar pairs in seconds, without a query, a template or a model.

Most searches need to know what to look for. When you can compare everything with everything, you can find what
nobody was looking for.

## What it has found

**Papers with the wrong abstract.** Among 3.66 million PubMed records, 6.7 trillion pairs, 38 pairs of different
papers have the same abstract, because one of them carries the text of the other. A
[review of gestational diabetes](https://pubmed.ncbi.nlm.nih.gov/38736131/) has an abstract about a skin disease,
and is indexed under it. [A paper on Australian beetles](https://pubmed.ncbi.nlm.nih.gov/38220691/) describes a
praying mantis. All 38 were still so when checked against PubMed on 23 December 2026.
([List](https://gist.github.com/crimeacs/cda14cafc2425663812c3562b72f89d2))

**Bugs in code that was fixed only once.** Where a block has a near-copy, a difference between the two is often a
fix that one of them never got. Reading such differences led to eight pull requests, which their maintainers have
yet to decide on: [Redis](https://github.com/redis/redis/pull/16578),
[Valkey](https://github.com/valkey-io/valkey/pull/6148), [LLVM](https://github.com/llvm/llvm-project/pull/255678),
[OpenSSL](https://github.com/openssl/openssl/pull/34665), [Vim](https://github.com/vim/vim/pull/22389),
[tmux](https://github.com/tmux/tmux/pull/6058), [gunicorn](https://github.com/benoitc/gunicorn/pull/3863) and
[nng](https://github.com/nanomsg/nng/pull/2461).

**Earthquakes that repeat.** In 21 hours of ground motion from one station near the 1999 Hector Mine earthquake,
2.8 billion pairs of moments, it finds the repeating ones in 0.03 seconds. [Try it](#recordings-and-molecules).

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/crimeacs/fastscan/main/install.sh | sh   # macOS and Linux
cargo install --locked fastscan-cli                                                   # any system with Rust
pip install fastscan                                                                  # Python 3.9 or later
npx fastscan-clones ./src                                                             # Node, repeated code only
```

One program without dependencies. It uses NEON on ARM and AVX2 on x86.

## Repeated code

```sh
fastscan clones .
```

```
   82%    12 lines  src/clones.rs:63-78  <->  src/fingerprint.rs:8-19
   74%    11 lines  src/alike.rs:265-275  <->  src/alike.rs:435-445
```

Finds blocks that are equal, that have other names, and that had lines added or changed, in 28 file types. It
leaves out what `.gitignore` says, installed packages, and files that say that they are generated.

```sh
fastscan clones src --threshold 5                         # exit with 1 if over 5% of the lines are repeated
fastscan clones packages/checkout --against packages/core # is this already in the shared code?
fastscan clones . --only src/parser.rs                    # only what concerns one file
fastscan clones . --reporters json,sarif --output reports
fastscan jscpd ./src --min-lines 10                       # takes the options of jscpd
```

How many copies it finds, measured by planting 900 functions of Python's standard library in other files:

| The copy has | 50 to 99 tokens | 100 tokens or more |
|---|---:|---:|
| no changes | 96% | 100% |
| other names | 93% | 97% |
| other names and two new lines | 65% | 90% |

Blocks below 50 tokens or 8 lines are not reported, unless you lower `--min-tokens` and `--min-lines`. Repeat the measurement with
`python3 eval/clones.py target/release/fastscan`.

**GitHub Actions**, with the results in code scanning:

```yaml
- uses: crimeacs/fastscan@v0.3.0
  id: fastscan
  with:
    path: ./src
    threshold: "5"
- uses: github/codeql-action/upload-sarif@v3
  if: always()
  with:
    sarif_file: ${{ steps.fastscan.outputs.sarif-file }}
```

**Coding agents** like to write again what exists already. `fastscan hook` checks each edit, and tells the agent
where the code exists. For Claude Code, add
[these settings](integrations/ai-agents/claude-code-settings.json); there is also a
[rule for Cursor](integrations/ai-agents/cursor-no-clones.mdc) and a [skill](integrations/ai-agents/SKILL.md).

**pre-commit**: use this repository with the hook `fastscan-clones`.

## Near-duplicates in datasets

```sh
# Keep the first of each group of similar records:
fastscan dedup train.jsonl clean.jsonl --column text --threshold 0.8

# Remove test questions that are also in the training data:
fastscan dedup eval.jsonl clean-eval.jsonl --against train.jsonl --column prompt --against-column text
```

Takes JSON Lines, or plain text with one text per line. The similarity is the share of common groups of three words,
so it finds copies and small edits, and not the same meaning in other words. It compares the texts of every pair
before it removes anything. Records that it cannot read are kept as they are, and counted.

```python
import fastscan

kept, pairs = fastscan.dedup_texts(texts, threshold=0.8)
clean, leaks = fastscan.cross_dedup_texts(test_texts, train_texts, threshold=0.8)
```

There are also classes with the main methods of [SemHash and datasketch](python/README.md).

## Recordings and molecules

Find what repeats in the ground motion near the Hector Mine earthquake:

```sh
curl -LO https://raw.githubusercontent.com/stanford-futuredata/FAST/master/data/waveformsCDY/Deci5.Pick.19991015130000.CI.CDY.EHZ.sac
fastscan fingerprint Deci5.Pick.19991015130000.CI.CDY.EHZ.sac cdy.fp 20 0 10 6 0.2 32 5 200 32 8
fastscan pairs cdy.fp cdy-pairs 115 5
```

`pairs` is for fingerprints in time order, and writes the format of [FAST](https://github.com/stanford-futuredata/FAST).
For fingerprints in any order, such as those of molecules in a [chemfp FPS file](https://chemfp.com/fps_format/), use
`alike`, with the Tanimoto similarity from which pairs count:

```sh
fastscan alike chembl.fps pairs.tsv 0.8
```

## From Rust

```rust
use fastscan::{alike, encode};

let rows: Vec<u8> = texts.iter().flat_map(|text| encode::oph_text(text, 3)).collect();
for (i, j, _) in alike::alike(&rows, encode::oph_bit_threshold(0.8), 8) {
    println!("{} resembles {}", texts[i as usize], texts[j as usize]);
}
```

`alike::cross` compares two sets, `alike::Index` takes rows one at a time, and `join::join` is for rows in time
order. `encode` makes rows from text, sets, vectors and other fingerprints.

## How fast

With 8 threads on an Apple M5 Max, for the whole run from file to result, while the computer had other work too:

| Task | Size | Pairs | Time |
|---|---:|---:|---:|
| Repeated code in SciPy | 0.56 million lines | | 0.7–1.0 s |
| Repeated code in a Python environment with PyTorch | 5.3 million lines | | 10–15 s |
| Near-duplicate records, all checked | 1 million records, 731 MB | 500 billion | 1.5–2.3 s |
| Similar molecules in ChEMBL 37 | 2.9 million | 4.2 trillion | 9 s |
| Repeating moments in a recording | 75 thousand | 2.8 billion | 0.04 s |

[Benchmarks](docs/benchmarks.md) has recall and the comparisons with other methods.

## How it works

1. **Every item becomes 2,048 bits.** Similar items share many of the bits that are set.
2. **Likely pairs meet in tables.** A lane is a short random list of bits, and a row's rank in it is the place of its
   first set bit. A table puts rows with equal ranks in five lanes together, and takes only rows whose ranks are
   small, since these agree by chance much less often than similar rows do.
3. **A summary rejects most of the rest.** Folding a row to 512 bits never adds differences, so if two summaries
   differ too much, so do the rows.
4. **All 2,048 bits decide.** No pair is reported by estimate alone. For code and text, the tokens and words of both
   are then compared as well.

So a reported pair is always right by the measure used, and a small part of the pairs is missed.

## When to use something else

- **To look up single items** in a fixed collection, an index such as FPSim2 or USearch is better, or `alike::Index`
  for small collections.
- **To find texts with the same meaning** in other words, use embeddings.
- **To find a known signal** in a recording, matched filtering is more sensitive.
- **If nearly everything is similar** to everything else, the result itself is too large. Raise the threshold.

## Development

```sh
cargo test --release
python3 eval/clones.py target/release/fastscan   # recall for code
eval/data.sh && eval/judge.sh .                   # recall and speed for recordings; downloads 54 MB
```

[Changes](CHANGELOG.md)

## Credits

The fingerprints of recordings follow FAST: Yoon et al., [*Science Advances* 2015](https://doi.org/10.1126/sciadv.1501057),
and Rong et al., [*PVLDB* 2018](https://arxiv.org/abs/1803.09835). Apache License 2.0, see [LICENSE](LICENSE) and
[NOTICE](NOTICE).
