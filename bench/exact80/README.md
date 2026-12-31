# Exact Jaccard self-join at 0.8

Given a collection of 2,048-bit fingerprints, return every pair of distinct rows whose
intersection is at least four fifths of their union. Empty rows never match. This is a
standalone research executable. The installed Fastscan commands retain their existing
candidate selection and support a wider range of inputs and thresholds.

## Run it

Use a 64-bit system with Rust 1.88 or newer, a POSIX shell and Python 3.9+.
Run from the repository root. The reported measurements use Apple Silicon.
Other CPUs have a scalar fallback for the eight-way distance check.

```sh
sh bench/exact80/test.sh
sh bench/exact80/build.sh
python3 bench/exact80/fps.py fingerprints.fps fingerprints.rows
target/exact80/ordered fingerprints.rows pairs.bin
target/exact80/audit fingerprints.rows pairs.bin
```

Skip conversion if you have raw rows. Each row occupies 256 consecutive bytes with no header.
FPS input has 512 hexadecimal digits, a tab and an ID per record. The converter preserves
record order. Keep the source IDs separately. Choose fresh output paths.

Output is a sorted sequence of little-endian u32 pairs, lower ID first. IDs start at zero.
To read the first ten pairs without loading the full file, use Python.

```python
import struct
with open("pairs.bin", "rb") as pairs:
    print(list(struct.iter_unpack("<II", pairs.read(80))))
```

The join prints method, rows, seconds and pair count. The three CPU counters on stderr
are process cycles, retired instructions and performance-core cycles on macOS. They are
unavailable elsewhere. The audit independently checks every pair and exhaustively
searches up to 1,024 distinct queries (seed 1738753). It can take longer than the join.

## What improved

On ChEMBL 37, sorting the input IDs once removed 360,733,859 visits to posting lists.
The earlier Fastscan experiment sorted long lists separately and scanned short ones
in both directions. Both builds emitted 145,069,111 postings, sent 58,934,432
candidate occurrences to deduplication and returned 4,499,495 pairs.

| Exact method | Threads | Billion cycles | Billion instructions | Median seconds | Min–max seconds | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| Ordered | 6 | 27.776 | 56.830 | 1.389 | 1.286–1.496 | 2.268 |
| Previous | 6 | 32.095 | 72.150 | 1.599 | 1.481–1.939 | 2.305 |
| Local partition join | 6 | 35.849 | 95.718 | 1.918 | 1.686–2.033 | 2.212 |
| Ordered | 1 | 21.517 | 56.783 | 5.074 | 5.049–5.134 | 2.141 |
| Previous | 1 | 24.826 | 72.085 | 5.863 | 5.817–6.048 | 2.128 |

Apple M5 Max, 36 GiB, rustc 1.100.1, native CPU, optimization level 3, LTO, one codegen unit.
One warmup (block zero) and seven randomized blocks per method. All seven six-thread
blocks favored ordered over previous on cycles, instructions and time. Median performance-core
cycle shares were 30.73% and 31.01% under load averages of 46.87–61.48. The timer starts
with raw rows in memory and includes key selection, ordering, indexing, verification,
pair materialization, deduplication and sorting. File I/O and the independent audit are
outside the timer. Peak RSS is for the whole process.

[Six-thread runs](results/full.csv) · [One-thread runs](results/serial.csv) ·
[Counter ranges and load](results/cpu.csv) · [Independent audit](results/audit.txt)

**Where it loses.** Across [121 additional inputs](results/SCORECARD.md) the index was
forced on both sides to exercise the change. Instructions fell on 121 and cycles fell
on 95. Cycles regressed by over 5% on small Pacific, PubMed and web inputs. All seven
262,144-row inputs improved on both counters and time. Small jobs can be faster with a
simple scan, which the executable can select automatically.

A [later experiment](results/reverse.md) read posting lists backward and skipped targets
with no possible later query of the same short tag. Both counters improved on 116 of
121 inputs, but the advantage shrank at scale. The [new session](results/followup.csv)
gave 1.140 s versus 1.144 s for ordered on ChEMBL, with 2.04% fewer instructions and
0.25% more cycles. The machine was less busy. We kept ordered as the baseline.

## Why it is exact

1. Let m ≥ n be the counts of set bits and I their intersection. A match requires
   **9I ≥ 4(m+n)** with I positive. Thus 5n ≥ 4m, and the number of differing bits
   d = m+n−2I is at most floor(2m/9).
2. Treat a row as a sorted list of its set bit positions. The larger row selects
   k = floor(2m/9)+1 disjoint windows of width min(4, floor(m/k)). One insertion
   or deletion can break at most one selected window. At least k−d windows survive
   intact in the smaller row, which indexes every contiguous window of the required
   width. A sampled frequency table helps choose cheap windows. Any legal disjoint
   choice gives the same guarantee.
3. Sort by population and then original ID. Workers process contiguous slices in
   this order. Collecting their output by job number and scattering stably keeps each
   list ordered. A probe only needs preceding entries with 5n ≥ 4m. The lower cursor
   advances monotonically. Equal-size ties use the original IDs. Same-row collisions
   are excluded. Equal windows always have equal tags.
4. XOR folding maps each bit to one bucket. Collisions can cancel differences but
   cannot introduce them. A folded distance greater than (m+n)/9 rules out a match.
   The eight-way screen uses the looser 2m/9 limit. Hash collisions can add candidates.
5. Count surviving encounters per pair. Reject if fewer than
   k−(m+n−2 ceil(4(m+n)/9)) remain, then apply the integer intersection test to the
   original rows. Each accepted pair is emitted once. The alternative small-input
   scan uses the same size, folding and final intersection bounds without the index.

See [prior work](../../docs/prior-art.md#exact-self-join-at-jaccard-08).
The implementation packs 23-bit row IDs and 32-bit shard offsets. It rejects more than
8,388,607 rows or a shard exceeding the offset limit. Dense groups, identical rows and
large outputs can still take quadratic space or time. Start with a subset if uncertain.

## Recheck the measurements

The published input is identified by its bytes. The ChEMBL release alone does not
specify fingerprint generation or row order. The dataset is not bundled. A different
encoding or order will fail the pinned comparison even if it represents the same molecules.

```sh
sh bench/exact80/build.sh compare
python3 bench/exact80/compare.py chembl.rows > six.csv
python3 bench/exact80/compare.py --serial chembl.rows > one.csv
```

The driver checks the input and every output digest. It compares the two Fastscan
variants using the [previous scan patch](baseline.patch). The archived rows called
`cost-stream` and `cost-lanes` correspond to ordered and previous. The public source
adds file and size checks and a non-NEON fallback. All five public builds (ordered and previous at one and six threads, partition at six)
were checked against the archived full output. The six-thread driver also times the [partition comparator](partition.rs).
External adapters are excluded from the runner.

- Input SHA-256 (2,897,819 rows) `f8774f6c333e1d9944b9f9466504cde257a823092df6b140875266ab43791707`
- Output SHA-256 (4,499,495 pairs) `607c4d6f23e3a0f0688eba4b34809d96f3fdcdc838eb0c9492f0eb63a93bff37`

The partition control used contiguous bit partitions, factor 1.25, and the same
verification backend. For each query it selects k low-cost cells from at least k
disjoint cells of the bit universe. At most d cells can differ. Targets index the
levels required by eligible query sizes, including empty cells. The [ssjoin 0.6](https://ssjoin.dbresearch.uni-salzburg.at/)
AllPairs, PPJoin and GroupJoin outputs [agreed byte for byte](results/independent.txt).
Our six-worker adapters replicated index construction and divided queries among workers.
Those were single checks under different loads. They establish independent agreement,
not a speed ranking of all available engines.
