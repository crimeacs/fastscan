# Exact sparse Butina on ChEMBL 37

From 2,897,819 packed 2,048-bit fingerprints, Fastscan found 4,499,495 pairs at
binary Tanimoto ≥ 0.8 and returned **1,788,417 clusters** in RDKit order.

## Reproduce

From the repository root on macOS or Linux with Rust 1.88+ and a fresh Python 3.12 environment, run

```sh
python -m pip install "./python[rdkit]" numpy==2.6.0 rdkit==2026.9.3 scipy==1.18.1
sh bench/butina/reproduce.sh
```

The script uses the [ChEMBL downloader](../exact80/download.py) and checks the input and
reference pair hashes. It writes fresh measurements to `target/butina/full.csv`.
The checked-in [raw measurements](full.csv) use the wheel built from the Python code at
`fffc89c` with `maturin build --release --locked -m python/Cargo.toml`, no RUSTFLAGS,
Rust 1.100.1, Python 3.12.16, macOS 27.2, Apple M5 Max, 36 GiB RAM.

## Measurements

Each call starts with packed bytes in memory. Timings include the exact join from scratch
and output materialization. Butina also builds the graph, selects centers and constructs
the Python tuples. Pair search returns a NumPy array. Input I/O and checksum verification
are outside the timer. Every invocation runs in a fresh process. Block 0 warms up each path,
then seven shuffled blocks use seed 91735423. Darwin process counters cover the call on all
threads. Other platforms report NaN. RSS includes input, imports and runtime. Background
load is logged per run. These are medians with the full observed time range.

| Python path | Threads | s | Range (s) | Billion cycles | Billion instructions | Peak RSS (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| butina | 1 | 6.412 | 6.331–6.671 | 22.45 | 47.89 | 2.176 |
| butina | 6 | 1.833 | 1.680–2.075 | 22.61 | 48.13 | 2.260 |
| pairs | 6 | 1.276 | 1.228–1.495 | 21.98 | 43.90 | 2.050 |

## What was verified

* [Direct comparison](subsets.py) builds every RDKit Tanimoto distance on the first 1,024 and
  5,000 rows and calls unmodified `Butina.ClusterData` at distance 0.2. All 910 and 4,352
  ordered clusters respectively matched. Unit tests also exercise exact ties, empty rows,
  dense rows, overlapping neighborhoods, shuffles and duplicates.
* On the full input the little-endian uint32 pair stream matched the frozen SHA-256
  `607c4d6f23e3a0f0688eba4b34809d96f3fdcdc838eb0c9492f0eb63a93bff37`.
  The [audit](../exact80/audit.rs) checked every edge and exhaustively searched 1,024
  queries with seed 91735423, finding 3,383 directed hits.
* [Full clustering check](verify.py) uses this reference graph. RDKit only compares
  distances against the threshold, so hits can be encoded as 0 and misses as 1.
  With `reordering=False`, selecting a center only affects its own connected component.
  Within each component ascending global IDs preserve ties. We pass each nontrivial component
  to unmodified RDKit and merge clusters by decreasing original degree, then decreasing
  center ID. Isolated rows are singletons. The graph has 1,621,155 components, largest 21,022.
  Every tuple matched, including all member positions. This checks clustering conditional on
  the reference graph. It does not independently evaluate all 4.2 trillion full-corpus distances.
* Every timed clustering result matched SHA-256
  `9614cc7e7a14933875813f2b738037de58aba3e889d35d2fd34fb854dc57d866`,
  computed over each cluster length followed by its row IDs as little-endian uint32.

## Why sparse lists suffice

At fixed degree, RDKit orders centers by neighbor count and then row ID, both descending.
Omitting each point's self edge subtracts one from all counts. The join emits sorted unique
pairs with the smaller ID first. Inserting each edge in both directions therefore appends
lower neighbors in increasing order, then higher ones in increasing order. Visiting unseen
neighbors in this order yields the same members as scanning a dense row. Empty rows have
no off-diagonal matches under the tested RDKit binary Tanimoto convention.

The clustering step uses O(rows + edges) space. Duplicate-heavy inputs can still produce
quadratically many edges. There is no full dense RDKit time comparison here.
