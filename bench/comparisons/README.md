# Exact joins against public implementations

**26.03 ms vs 209.73 ms for PPJoin**, the quickest of the four
[ssjoin 0.6](https://ssjoin.dbresearch.uni-salzburg.at/) methods in this test.
Every method returned the same 44,826 pairs as exhaustive search on the first
100,000 ChEMBL 37 fingerprints. The ratio of medians was **8.06× in elapsed
time, 9.15× in CPU cycles and 4.90× in instructions**.

## First 100,000 rows

| Implementation | Median ms | Range ms | Billion cycles | Billion instructions |
|---|---:|---:|---:|---:|
| Fastscan prototype, worker buffer reuse | **26.03** | 25.25–28.73 | **0.559** | 1.723 |
| Fastscan, restored index | 26.18 | 25.61–28.81 | 0.562 | 1.796 |
| Fastscan, witness cache | 26.45 | 25.08–28.22 | 0.587 | 1.778 |
| Local grouped partition join | 27.80 | 26.96–30.25 | 0.587 | **1.629** |
| ssjoin PPJoin | 209.73 | 204.46–220.71 | 5.113 | 8.433 |
| ssjoin AllPairs | 214.43 | 213.52–224.33 | 5.314 | 9.793 |
| ssjoin GroupJoin | 223.49 | 219.13–233.77 | 5.475 | 8.663 |
| ssjoin MPJoin | 342.79 | 331.49–349.37 | 8.420 | 11.135 |

[Raw blocks](small.csv) · [Exhaustive count, input and output hashes](small.log)

Six workers on one Apple M5 Max, 36 GiB, macOS arm64. Seven randomized
blocks after one warmup (block 0), seed 4757311. Each process starts its
timer with 256-byte rows in memory. Preparation, indexing, verification,
sorting and materializing unique ID pairs are included. File I/O and
checking the output digest against the reference are outside the timer.
The test requires a positive intersection and Jaccard ≥ 0.8.

We adapted Mann, Augsten and Bouros's [source](https://ssjoin.dbresearch.uni-salzburg.at/)
for Apple clang and parallel execution. Six independent workers build
indexes and divide probes by row or group ID modulo six. Replicated
setup and memory cost the competitors work. The threshold is lowered
by 1e−12 for floating-point ties, smaller than the gap to any lower
score on 2,048 bits. These ratios apply to these builds and this
prefix of the dataset. A local partition implementation came within
1.77 ms and used fewer instructions. We did not benchmark chemfp,
the authors' SetJoin binary or [TwoL](https://www.vldb.org/pvldb/vol16/p2686-schmitt.pdf).

### Repeat trials and other baselines

In a second randomized trial the rolling prototype took **39.64 ms vs
406.16 ms** for PPJoin (10.25×), with 1.607 vs 8.503 billion instructions.
Reuse took 42.62 ms in that same trial. Core placement differed between
trials. Compare within a block before drawing conclusions from elapsed time.

[All ten archived subset sessions](history.csv) include warmups, slower
variants and earlier adapters. PPJoin had the lowest external median in all ten sessions, including two where it was the only external tool. The earlier competitive session also
included SISAP, rsetsim and FPSim2. Our own prefix join won that round
at 35.22 ms vs 36.64 ms for the Fastscan prototype. The SISAP positional
filter needed a local correction to recover all pairs. FPSim2 used six
striped GenericSearch workers. These are adapted implementations.

## All 2,897,819 rows

All completed runs below produced **4,499,495 identical pairs**.
The fastest recorded median in these sessions was **0.783 s**.
Each row compares methods run together. Machine load varied between sessions.

| Session | Fastscan median | Local partition median | Fastscan billion cycles / instructions |
|---|---:|---:|---:|
| [Published ordered build](../exact80/README.md) | 1.389 s | 1.918 s | 27.78 / 56.83 |
| [Buffer reuse](full.csv) | 0.831 s | 1.096 s | 18.93 / 44.56 |
| [Rolling keys](rolling.csv) | 0.783 s | 1.081 s | 17.56 / 40.69 |

The partition implementation changed after the ordered build. In the
rolling session the buffer reuse control took 0.811 s. Rolling keys
saved 3.37% elapsed time against that control. The 6.42% gain against the restored index missed the 10% target. Only the ordered build
ships here as a [standalone experiment](../exact80/README.md). The
other rows archive prototype results. Neither prototype nor the ssjoin
adapters are included in this checkout.

Separate single runs of [GroupJoin](group-full.txt) (382.818 s),
[PPJoin](pp-full.txt) (421.976 s) and [AllPairs](allpairs-full.txt)
also completed. They independently check the output. We have no
randomized full-size speed ratio against them. MPJoin exceeded a 900 s
process limit and FPSim2 exceeded 120 s. Neither yielded a timing.

Run `python3 bench/comparisons/check.py` from the repository root to
recompute the medians and check consistency of the recorded digests.
[Reuse hashes](full.log) · [Rolling hashes](rolling.log) ·
[Independent outputs](timed-independent.txt)

## Where the result changes

The 100,000-row subset is a speed test on one distribution. Across
121 other inputs, forcing the buffer reuse path beat automatic selection
between a scan, partition and window join on both CPU counters on just
16 inputs. Median cycles rose 53%. See the [prototype scorecard](transfer.md)
and the separate [ordered build results](../exact80/results/SCORECARD.md).
