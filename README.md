<h1 align="center">
  <img src="docs/assets/banner.png" width="100%" alt="fastscan: finds everything that occurs twice. Below, the fingerprints of two recordings from Mars, with the 169 of 200 bits that they share in blue.">
</h1>

<p align="center">
  <a href="https://github.com/crimeacs/fastscan/actions/workflows/test.yml"><img src="https://github.com/crimeacs/fastscan/actions/workflows/test.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="https://crates.io/crates/fastscan-cli"><img src="https://img.shields.io/crates/v/fastscan-cli.svg" alt="crates.io"></a>
  <a href="https://pypi.org/project/fastscan/"><img src="https://img.shields.io/pypi/v/fastscan.svg" alt="PyPI"></a>
  <a href="https://www.npmjs.com/package/fastscan-clones"><img src="https://img.shields.io/npm/v/fastscan-clones.svg" alt="npm"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache 2.0"></a>
</p>

<p align="center">
  <a href="#try-it">Try it</a> ·
  <a href="#install">Install</a> ·
  <a href="#repeated-code">Code</a> ·
  <a href="#near-duplicates-in-datasets">Datasets</a> ·
  <a href="#recordings-and-molecules">Recordings and molecules</a> ·
  <a href="#local-music-recognition">Music</a> ·
  <a href="#from-rust">Rust</a> ·
  <a href="#how-fast">Speed</a> ·
  <a href="#exact-fingerprint-join">Exact join</a> ·
  <a href="#how-it-works">Watch the search</a>
</p>

**Find near duplicates across a whole collection.** Fastscan finds pairs of similar code blocks, records,
molecules or moments in a recording. Give it the collection once. You do not need a query, a trained model or a GPU.

**Using RDKit?** [Audit your training and test sets](examples/split-audit/README.md)
for close molecular neighbors. On OGB Lipophilicity, **51 of 420** test molecules had a training
neighbor at Tanimoto ≥ 0.8, even with the published scaffold split. RDKit confirmed all 94 pairs.
[Run in Colab](https://colab.research.google.com/github/crimeacs/fastscan/blob/main/examples/split-audit/audit.ipynb)
or [check your own CSVs locally](examples/split-audit/README.md#audit-your-own-csvs-locally).

- **[Exact search](#exact-fingerprint-join)** returns every pair of 2,048-bit fingerprints at
  Jaccard (binary Tanimoto) ≥ 0.8. Available in Rust, Python and the CLI since 0.8.0.
- **[Approximate search](#how-it-works)** supports other thresholds and fingerprint widths.
  Candidate selection can miss pairs. See [measured recall](docs/benchmarks.md).

## Try it

| I want to… | Start here |
|---|---|
| Audit molecular splits | [Run the notebook](examples/split-audit/audit.ipynb) or [get a CSV of neighbors](examples/split-audit/README.md) |
| Find similar code in my project | `npx fastscan-clones ./src` · [CI and SARIF](#repeated-code) |
| Check for training data in an evaluation set | [Compare JSONL files](#near-duplicates-in-datasets) |
| Cluster fingerprints without a distance matrix | [Exact Butina in Python](#exact-butina-clustering) |
| Find every matching pair of fingerprints at 0.8 | [Python, Rust and CLI](#exact-fingerprint-join) |

### Small text example

From a checkout with [Rust 1.88+](https://rustup.rs/), run this on the [three sample records](examples/records.jsonl).
It writes the kept records to your terminal and leaves the input alone.

```sh
cargo run --release --locked -- dedup examples/records.jsonl --output - --threshold 0.8
```

**You should see IDs 1 and 3.** Record 2 adds one word to record 1. They share 13 of 14 distinct
three-word groups, so their similarity is 13/14 ≈ 0.93. Try changing the threshold to `0.95` to keep all three.

## Install

For the **[v0.8.0 release](https://github.com/crimeacs/fastscan/releases/tag/v0.8.0)** on macOS or Linux,
use the installer below. It checks the binary checksum and falls back to Cargo if the binary is unavailable.

```sh
curl -fsSL https://raw.githubusercontent.com/crimeacs/fastscan/v0.8.0/install.sh | FASTSCAN_VERSION=v0.8.0 sh
export PATH="$HOME/.local/bin:$PATH"
fastscan --version
fastscan clones ./src
```

On Windows or any platform with Rust, use `cargo install --locked fastscan-cli --version 0.8.0`.
To repeat the demo with an installed CLI, replace `cargo run --release --locked --` with `fastscan`.

| What you need | How to get it |
|---|---|
| Latest source | Run `cargo install --locked --path .` in this checkout |
| [Offline music recognition](docs/music.md) | Included in GitHub binaries, or run `cargo install --locked fastscan-cli --features music` |
| [Python](python/README.md) | `python -m pip install fastscan` |
| Code clones with Node | `npx fastscan-clones ./src` |
| [Exact Jaccard 0.8](#exact-fingerprint-join) | Built into the CLI and Rust library. For Python use `python -m pip install "fastscan[exact]"` or `"fastscan[rdkit]"` |

The default Rust build has no external dependencies. Package registries can lag behind GitHub.
Check [what changed since the release](CHANGELOG.md#unreleased) before relying on a new option.

## What it has found

**Papers with the wrong abstract.** Among all 29.03 million abstracted PubMed records, 421.4 trillion possible pairs
searched in 274 seconds out of core, 507 papers carry the abstract of another paper, and 268 of them also carry
MeSH headings taken from it. A [review of gestational diabetes](https://pubmed.ncbi.nlm.nih.gov/38736131/) has an
abstract about a skin disease, and is indexed under it. Of eight checked again on 23 December 2026, all eight were
still so. Two *American Journal of Managed Care* records
([40560638](https://pubmed.ncbi.nlm.nih.gov/40560638/) and [38912952](https://pubmed.ncbi.nlm.nih.gov/38912952/))
had their abstracts corrected within half an hour of a report to the journal, though their MeSH headings still come
from the other paper. `fastscan pmdm-lint` finds such carry-overs in JATS and PubMed XML before they are deposited.
([Census of all 507](https://gist.github.com/crimeacs/fd9e28beb54977e0046efac8b2983398))

**Proteins with no name.** Comparing 533.9 thousand named reviewed Swiss-Prot proteins with 153.65 million
unreviewed TrEMBL records, 76.3 trillion possible pairs, found 44,292 proteins called "uncharacterized" that match a named
one, 5,272 of them in every amino acid, and 377 records whose closest match is in another kingdom of life, which is
what contamination of a sequenced genome looks like.
([Atlas](https://gist.github.com/crimeacs/706272c41349c4d47a924a2320685335))

**Bugs in code that was fixed only once.** Where a block has a near-copy, a difference between the two is often a
fix that one of them never got. Reading such differences led to eight pull requests. The fix for
[tmux](https://github.com/tmux/tmux/pull/6058) was accepted. The other seven are still open:
[Redis](https://github.com/redis/redis/pull/16578), [Valkey](https://github.com/valkey-io/valkey/pull/6148),
[LLVM](https://github.com/llvm/llvm-project/pull/255678), [OpenSSL](https://github.com/openssl/openssl/pull/34665),
[Vim](https://github.com/vim/vim/pull/22389), [gunicorn](https://github.com/benoitc/gunicorn/pull/3863) and
[nng](https://github.com/nanomsg/nng/pull/2461).

**Earthquakes that repeat.** In 21 hours of ground motion from one station near the 1999 Hector Mine earthquake,
2.8 billion possible pairs of moments, it finds the repeating ones in 0.03 seconds. [Try it](#recordings-and-molecules).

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
- uses: crimeacs/fastscan@v0.8.0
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

# Lint JATS or PubMed XML bundles for carried-over abstracts before PMDM deposit:
fastscan pmdm-lint issue_bundle.xml --format json
```

Takes JSON Lines, or plain text with one text per line. Use `--output -` to preview the result.
Omit the output entirely for a summary.

The default score is Jaccard similarity over groups of three consecutive words. This detects copies
and small edits. A paraphrase can express the same idea with few shared words.

**New in 0.7.0.** By default, each removed record must match a record that stays.
If A matches B and B matches C but A and C differ too much, Fastscan keeps A and C.
Use `--chain` for the v0.6.0 behavior. Records it cannot read are kept and counted.

A file can be larger than memory: from a gigabyte on it is read where it lies, and 256 bytes per record are kept. From
a million records on, `dedup` searches for groups instead of pairs, so that ten thousand copies of one page do not cost
fifty million comparisons. `--groups FILE` lists each removed record with the record that stays in its place.

```sh
# Web pages as FineWeb counts them: groups of five words, 0.75, all numbers as one word.
fastscan dedup pages.jsonl clean.jsonl --ngram 5 --threshold 0.75 --numbers-alike
```

On 1.27 million pages of Common Crawl this found 99.7% of the pages that have a copy, and 0.3% of the pages it grouped
had none, where MinHash with 14 bands of 8, as used for FineWeb, grouped 31% without one
([numbers](docs/benchmarks.md#web-pages)).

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

Fingerprints start at uneven gaps, 5 frames on average here, so that two copies of a signal line up whatever the time
between them. `cdy.fp.starts` has the start of each one, in seconds. Add `--even` for exactly every 5 frames.

`pairs` is for fingerprints in time order, and writes the format of [FAST](https://github.com/stanford-futuredata/FAST).
For fingerprints in any order, such as those of molecules in a [chemfp FPS file](https://chemfp.com/fps_format/), use
`alike`, with the Tanimoto similarity from which pairs count:

```sh
fastscan alike chembl.fps pairs.tsv 0.8
```

For more than a few million rows, `vast` takes much less work. It reads a file of rows of 256 bytes, and writes the
numbers of the rows, from 0:

```sh
fastscan vast rows.fp pairs.tsv 0.8
```

It needs up to 190 bytes of temporary space per row at a similarity of 0.8, next to the result unless told otherwise.

## Local music recognition

Identify a few seconds of a recording from your own folder. Fastscan shows the track, artist and
where the clip starts. The browser can listen through the microphone or search an audio file.
Audio and fingerprints stay on your computer.

GitHub binaries include this command. For a local build from source, enable the `music` feature.

```sh
cargo build --release --locked --features music
target/release/fastscan music add ~/Music
target/release/fastscan music what clip.wav
target/release/fastscan music serve
```

Open [localhost:4747](http://localhost:4747) and tap the record. [Formats, catalogue management and limits](docs/music.md).

<p align="center"><img src="docs/assets/music.png" width="640" alt="Fastscan Music with a record-shaped microphone button, file picker and optional sample clip"></p>

## Proteins

```sh
fastscan proteins proteins.fasta clusters.tsv --representatives representatives.fasta
```

Puts proteins that are at least 90% identical in clusters. Each line of `clusters.tsv` has a representative and a
member. Identity counts changed letters over the whole length of both proteins, so a fragment is not a member of the
cluster of its whole protein, as it can be in other programs. `--identity` takes 0.9 to 1.

On 16 million proteins of TrEMBL it took 5.7 times fewer cycles than DIAMOND and 19 times fewer than the default of
MMseqs2, and found as many true pairs as the latter ([numbers](docs/benchmarks.md#sixteen-million-proteins)).

Know its limits before you use it ([measured](docs/benchmarks.md#limits-of-the-protein-search)):

- It misses some pairs just above 90% identity: about 1 in 10 of the real pairs from 90 to 95%, and up to half of short
  proteins with changes at random places at exactly 90%. From 93% on, it finds nearly all.
- Large families of near copies are slow: 10,000 variants of one protein took 99 s, and twice as many take four times as
  long. It stops at a billion similar pairs, or about 45,000 such variants.
- It was measured with up to 16 million proteins, and its work grows almost with their square. For hundreds of millions,
  use MMseqs2 or DIAMOND.
- Two members of a cluster can be less than 90% identical to each other; only the representative is sure to be.

## From Rust

The package is named `fastscan-cli`. Its library is imported as `fastscan`.
From your Rust project, run `cargo add fastscan-cli@0.8.0`.

```rust
use fastscan::{alike, encode};

let texts = [
    "The field team packed two spare batteries and a waterproof recorder for the morning survey.",
    "The field team packed two spare batteries and a waterproof recorder for the morning survey today.",
];
let rows: Vec<u8> = texts.iter().flat_map(|text| encode::oph_text(text, 3)).collect();
for (i, j, _) in alike::alike(&rows, encode::oph_bit_threshold(0.8), 8) {
    println!("{} resembles {}", texts[i as usize], texts[j as usize]);
}
```

`alike::alike_early` stops once it has found about 99.9% of the pairs by its own estimate, which can take less than half
of the work. On the command line this is `fastscan alike --early-stop`. `alike::alike_into` and `alike::cross_into` stream matches without allocating a result vector, `alike::alike_file`
scans multi-million-row sketch files out-of-core via tiled `mmap` (`u64` row indices, bounded RAM), `alike::Index`
takes rows one at a time, `vast::vast_file` is for up to billions of rows, and `join::join` is for rows in time order. `encode` makes rows from text, sets, vectors
and other fingerprints.

## How fast

With 8 threads on an Apple M5 Max, for the whole run from file to result, while the computer had other work too:

| Task | Size | Possible pairs | Compared | Checked in full | Time |
|---|---:|---:|---:|---:|---:|
| Repeated code in SciPy | 0.56 million lines | not counted | not counted | not counted | 0.7–1.0 s |
| Repeated code in a Python environment with PyTorch | 5.3 million lines | not counted | not counted | not counted | 10–15 s |
| Near-duplicate records | 1 million records, 731 MB | 500 billion | not counted | not counted | 1.5–2.3 s |
| All abstracted papers in PubMed (out-of-core) | 29.0 million | 421.4 trillion | 87.2 billion | 59,607 | 274 s |
| Similar molecules in ChEMBL 37 | 2.9 million | 4.2 trillion | 21.7 billion | 5.0 million | 9 s |
| Repeating moments in a recording | 75 thousand | 2.8 billion | 13.1 million | 1.1 million | 0.04 s |

The times are from 23 December 2026, and the counts, which do not depend on the computer, from the same searches a day
later. `alike`, `vast`, `pairs` and `dedup` print them. On a busier day the molecules took 21 to 41 s, so
[Benchmarks](docs/benchmarks.md) has cycles with their spread, recall, the comparisons with other methods, and
[which part of all pairs is compared](docs/benchmarks.md#which-part-of-all-pairs-is-compared) as a collection grows.

## Exact fingerprint join

Find every matching pair in a collection of **2,048-bit binary fingerprints**. The threshold
is fixed at **Jaccard ≥ 0.8**, including ties. Results are sorted by original zero-based
row number. Each pair appears once, smaller index first. Empty rows never match.
Identical nonempty rows with different indices do match.

### From the command line

```sh
fastscan exact examples/tie.fps matches.tsv --threads 6
```

[This three-row file](examples/tie.fps) has five set bits in A, none in the middle row and
four in B. The output is one tab-separated line, `0    2    A    B`. Each FPS record needs
512 hexadecimal digits, a tab and a nonempty UTF-8 ID. The four output fields are
the two row indices and their two IDs. Use a fresh output path. There is no header.

### From Python with RDKit

```sh
python -m pip install "fastscan[rdkit]"
```

```python
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
import fastscan

generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
molecules = [Chem.MolFromSmiles(s) for s in ["CCO", "CCN", "OCC"]]
fps = [generator.GetFingerprint(mol) for mol in molecules]
pairs = fastscan.exact_pairs(fps, threads=6)
print(pairs.tolist())  # [[0, 2]]
```

Already have fingerprints? Install `fastscan[exact]` and pass packed bytes or a NumPy
`uint8` matrix of shape `(N, 256)`. The result is a read-only `uint32` array of shape
`(matches, 2)`.

### Exact Butina clustering

From a source checkout, run `python -m pip install "./python[rdkit]"` in the repository root.
The 0.8.0 PyPI wheel predates this function. Using the fingerprints above, run

```python
clusters = fastscan.exact_butina(fps, threads=6)
print(clusters)  # ((2, 0), (1,))
```

Each tuple starts with the center, followed by the original row IDs of its unassigned
neighbors. This matches RDKit Butina with distance 0.2 and `reordering=False`.
Equal degrees favor the higher row ID. Empty rows form singletons.
The same inputs as `exact_pairs` work here. Memory scales with rows and matching
pairs, so dense neighborhoods can still be expensive.
The older `butina_cluster` supports other cutoffs and uses approximate search.

[Full ChEMBL 37 benchmark and RDKit checks](bench/butina/README.md)

### Rust API

```rust
let mut data = [0u8; 3 * 256];
data[0] = 31;
data[512] = 15;
assert_eq!(fastscan::exact::pairs(&data, 6).unwrap(), [(0, 2)]);
```

**Limits.** The guarantee applies to the supplied fingerprints. Different molecules can share a
fingerprint. All three APIs materialize the result in memory. At most 8,388,607 rows are supported.
Very dense or repetitive inputs can require quadratic work or memory. Start with a sample.
For another threshold use `alike` or `tanimoto_matrix` if missed matches are acceptable.

### Why it works

Fastscan sorts rows by the number of set bits. For each larger row, it chooses inexpensive,
disjoint windows of set bits. A matching row cannot break all those windows. The index locates
surviving windows, and an integer test on the original fingerprints decides each pair.

![Exact join animation. A has ten set bits. B lacks two, so at least one of three disjoint keys survives. A scans earlier rows of size eight or more. Eight shared bits out of ten qualify.](docs/assets/exact-join.svg)

[View the 25-second loop at full size](docs/assets/exact-join.svg) · [Read the proof](bench/exact80/README.md#why-it-is-exact)

The 0.8.0 engine rolls each window forward one token at a time, reuses each worker's scratch space
and searches one representative for verified duplicates within a group. It restores all original
pairs after verification. The [reproducible ChEMBL 37 benchmark](bench/exact80/README.md)
checks **4,499,495 pairs from 2,897,819 fingerprints** against a pinned result.
On an M5 Max with six threads the in-memory median was **1.585 seconds**, including
indexing and sorted results. Compared with the previous ordered-list experiment in
the same session, 0.8.0 used 23.4% fewer cycles and 26.0% fewer instructions.

```sh
sh bench/exact80/reproduce.sh
```

## How it works

Watch `alike` search a large collection. The blue slot in each lane is the first hit. Two rows can have
different fingerprints and still land in the same bucket.

![Animation of the released search. Five first hits give A and B the same ranks. A short summary screens the pair before the full comparison. Some matching pairs can be missed.](docs/assets/rank-search.svg)

[View the 20-second loop at full size](docs/assets/rank-search.svg) · [Compare with the exact join](#exact-fingerprint-join)

1. **Every item becomes 2,048 bits.** Similar items share many of the bits that are set.
2. **Likely pairs meet in tables.** A lane is a short random list of bits, and a row's rank in it is the place of its
   first set bit. A table puts rows with equal ranks in five lanes together, and takes only rows whose ranks are
   small, since these agree by chance much less often than similar rows do.
3. **A summary rejects most of the rest.** Folding a row to 512 bits never adds differences, so if two summaries
   differ too much, so do the rows.
4. **All 2,048 bits decide.** No pair is reported by estimate alone. For code and text, the tokens and words of both
   are then compared as well.

So a reported pair is always right by the measure used, and a small part of the pairs is missed. How small is measured,
not proven. Most of these ideas are older than fastscan: [what is new here, and what is not](docs/prior-art.md).

## When to use something else

- **To look up single items** in a fixed collection, an index such as FPSim2 or USearch is better, or `alike::Index`
  for small collections.
- **To find texts with the same meaning** in other words, use embeddings.
- **To find a known signal** in a recording, matched filtering is more sensitive.
- **For a billion molecules**, nothing here is shown to work. The work and the result both grow too fast.
- **If nearly everything is similar** to everything else, the result itself is too large. Raise the threshold.
- **To divide a recording into its parts**, such as speakers, sleep stages or kinds of sound, use a tool made for that kind.
  fastscan has no command for it, and scripts around its fingerprints were level with or ahead of the leading tool in 6 of 13
  kinds ([measured](docs/benchmarks.md#sorting-a-recording-into-its-parts)).
- **For pairs that share little**, at a similarity of about 0.1, compare all pairs exactly: `alike` missed a quarter to a
  half of them ([measured](docs/benchmarks.md#loose-similarity)).

## Development

```sh
cargo test --release
python3 eval/clones.py target/release/fastscan   # recall for code
eval/data.sh && eval/judge.sh .                   # recall and speed for recordings; downloads 54 MB
```

[Share how you used Fastscan](https://github.com/crimeacs/fastscan/issues/new?template=field-report.yml) · [Contributing and reporting problems](CONTRIBUTING.md) · [Changes](CHANGELOG.md)

## Credits

The summaries are those of Baldi, Hirschberg and Nasr, [*J. Chem. Inf. Model.*
2008](https://ics.uci.edu/~dhirschb/pubs/ci800076s.pdf), who fold a fingerprint by exclusive or to reject pairs early.
The fingerprints of recordings follow FAST: Yoon et al., [*Science Advances* 2015](https://doi.org/10.1126/sciadv.1501057),
and Rong et al., [*PVLDB* 2018](https://arxiv.org/abs/1803.09835). Apache License 2.0, see [LICENSE](LICENSE) and
[NOTICE](NOTICE).
