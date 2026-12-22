# fastscan

**Finds every pair of similar moments in a long recording, in a fraction of a second.**

Small earthquakes on the same fault look alike. So do the notes of a whale's song. If you compare every moment of a
recording with every other moment, the repeats stand out, and you need no examples to look for. The trouble is the
number of comparisons: one day of sound has billions.

fastscan turns each moment into a fingerprint of 2,048 bits and finds the similar pairs without comparing them all.
On an M1 Pro laptop:

| Recording | Fingerprints | Pairs to consider | Similar pairs | Time | Found |
|---|---:|---:|---:|---:|---:|
| Earthquakes, 1 channel | 75 thousand | 2.8 billion | 293 thousand | 0.05 s | 99.4% |
| Earthquakes, 9 channels as one | 673 thousand | 227 billion | 2.4 million | 0.3 s | 99.7% |
| Blue whale song, 1 day | 86 thousand | 3.7 billion | 2.2 million | 0.2 s | 99.99% |
| Molecules, all of ChEMBL 37 | 2.9 million | 4.2 trillion | 4.5 million | 16 s | 99.9% |

Every pair it returns is checked bit by bit, so none is wrong. "Found" is the share of all similar pairs, counted by
comparing everything with everything, or for the molecules, 4,000 of them with all others. Molecules count as similar
from 0.8, the recordings from 0.4. Times are for the search alone, with 8 threads, once the fingerprints are in memory.

It is written in Rust with no dependencies, and is a fast relative of Stanford's
[FAST](https://github.com/stanford-futuredata/FAST) earthquake detector, whose file format it writes.

## Try it

You need [Rust](https://rustup.rs) 1.88 or newer. This searches 21 hours of ground motion recorded near the 1999
Hector Mine earthquake in California:

```sh
git clone https://github.com/crimeacs/fastscan && cd fastscan
cargo build --release
curl -LO https://raw.githubusercontent.com/stanford-futuredata/FAST/master/data/waveformsCDY/Deci5.Pick.19991015130000.CI.CDY.EHZ.sac
target/release/fastscan fingerprint Deci5.Pick.19991015130000.CI.CDY.EHZ.sac cdy.fp 20 0 10 6 0.2 32 5 200 32 8
target/release/fastscan pairs cdy.fp cdy-pairs 115 5 8
```

## Commands

**`fastscan pairs IN.fp OUT_PREFIX LEAST NEAR THREADS`** finds the pairs.

- `IN.fp` is a plain file of fingerprints, 256 bytes each, in the order they were recorded. They can come from anywhere.
- `LEAST` is how many set bits two fingerprints must share. If each has *k* set bits, a
  [Jaccard similarity](https://en.wikipedia.org/wiki/Jaccard_index) of *J* means sharing 2*kJ* / (1 + *J*). For 200 set
  bits and 0.4 that is 115.
- `NEAR` skips pairs closer than this many fingerprints, because neighbours overlap and always match.
- The output is what FAST's `parse_results.py` reads: little-endian 32-bit numbers, as one record per fingerprint with
  its number, twice the number of its partners, and for each partner its number and the shared bits.

**`fastscan alike IN.fps OUT.tsv SIMILARITY THREADS`** finds similar molecules, or any other fingerprints without a time
order and with different numbers of set bits.

- `IN.fps` is a [chemfp FPS](https://chemfp.com/fps_format/) file with 2,048-bit fingerprints, such as
  [the one ChEMBL publishes](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/). Unpack it first.
- `SIMILARITY` is the least Tanimoto (Jaccard) similarity. From 0.6 to 0.9 it found at least 99.9% of the pairs. Lower
  values take longer.
- The output has one pair per line: two names and their similarity.

**`fastscan fingerprint IN.sac OUT.fp RATE MINF MAXF WINDOW LAG LENGTH STEP KEEP ROWS THREADS`** makes fingerprints
the way FAST does, from a gap-free SAC file. `KEEP` is the number of set bits. For `pairs`, `ROWS` times `LENGTH` must
be 1,024.

**`fastscan search IN.fp OUT_PREFIX BITS TABLES HASHES VOTES NEAR SEED THREADS [LEAST]`** is FAST's own method, which
counts votes from hash tables. It takes fingerprints of any size.

From Rust, call `fastscan::join::join(&bytes, least, near, threads)`. It returns `(i, j, shared bits)`.
`fastscan::alike::alike(&bytes, similarity, threads)` returns `(i, j, similarity)`.

## Know before you use it

- **`pairs` needs time order.** It follows each match to its neighbours in time. On the same data in random order it found
  93%, not 99%. Use `alike` if yours have none.
- **Lone matches are easier to miss.** At 673 thousand fingerprints it found 98.3% of matches with no other match beside
  them, and 97.0% on three quiet stations. On a larger synthetic set, nine scrambled copies of one channel, that fell
  to 93.7%, while 99.7% of all matches were still found.
- **It was tuned on earthquakes** with 200 set bits and a similarity of 0.4. Whale song with 100 set bits worked
  without changes. For very different data, check a sample against a full comparison first.
- **More matches take more time.** Whale song repeats all day, so it takes 4 to 5 times longer than an earthquake channel
  of the same length. Thousands of identical fingerprints in a row, as from a dead sensor, all match each other:
  10,000 make 50 million pairs.
- **A match is only a repeat.** It can be an earthquake, a whale, a ship or a fault in the recorder.
- `fingerprint` does not handle gaps, miniSEED or timestamp files.

## Compared with other tools

We know of no public leaderboard for this task, so we ran other tools on the same earthquake channel (75 thousand
fingerprints, similarity of at least 0.4) and the same laptop. CPU cycles are summed over all threads. The laptop was busy
with other programs, which changes times a lot and cycles only a little.

| Tool | CPU cycles, billions | Similar pairs found |
|---|---:|---:|
| **fastscan** | **0.6** | 99.4% |
| [FAISS](https://github.com/facebookresearch/faiss), binary IVF index | 20 | 99.5% |
| [FAST](https://github.com/stanford-futuredata/FAST), 100 tables of 4 hashes, 2 votes | 98 | 90% |
| FAISS, exact | 160 | 100% |
| [PPJoin](https://ssjoin.dbresearch.uni-salzburg.at/), an exact set similarity join | about 2,400 | 100% |

These tools were built for other jobs, so read this as "a special tool wins at its own task":

- **FAISS** answers any query against any collection. Here it finds each pair twice, once from each side. We tried three
  index sizes, and show the cheapest that found 99.4%.
- **FAST** does not compare the fingerprints themselves, so 4 in 5 of its pairs are below 0.4. Its number includes reading
  and writing files.
- **PPJoin** (Mann and colleagues' [2016 study](http://www.vldb.org/pvldb/vol9/p636-mann.pdf), version 0.6) relies on rare
  elements, such as unusual words. Fingerprints have none. It runs on one thread, and took 774 seconds of CPU time, from which we
  estimated the cycles. We changed a few lines so that it compiles on a Mac.

For molecules we took the first 300 thousand of ChEMBL 37 and a similarity of at least 0.8:

| Tool | CPU cycles, billions | Similar pairs found |
|---|---:|---:|
| **fastscan** | **3.3** | 99.98% |
| Our own comparison of all pairs whose numbers of set bits allow a match | 380 | 100% |
| [FPSim2](https://github.com/chembl/FPSim2) 0.7.5, `symmetric_distance_matrix` | 830 | 100% |

FPSim2 is exact, and is built to answer single queries, so part of its work here is starting 300 thousand of them from Python.

The scripts are in [`bench/compare`](bench/compare).

## How it works

1. **Hash.** Each fingerprint gets short hashes that agree more often the more similar two fingerprints are. A table
   joins five of them, and holds only fingerprints whose hashes are small, because those agree most often.
2. **Narrow down.** Every fingerprint goes through the first fifth of the tables. Only those that met a similar one there go
   through the rest. In a test that was 3 in 10.
3. **Reject cheaply.** Candidates are first compared by 512-bit summaries.
4. **Follow.** Similar moments come in chains, because the windows overlap. Each match leads to its neighbours, which
   finds what the hashing missed.
5. **Check.** Every pair is counted on the full fingerprints.

The inner loops use the vector instructions of ARM processors, such as Apple silicon. Other processors run plain Rust that
gives the same results, more slowly.

`alike` has no chains to follow, so it does steps 1, 3 and 5 with more tables, and searches rows with few set bits again on
their own.

## Check our numbers

The earthquake data is public, so you can rebuild it and score any version of the code. This needs macOS on Apple
silicon, because it counts processor cycles, which repeat much better than time.

```sh
eval/data.sh       # once, about 10 minutes: downloads 54 MB, makes the fingerprints, compares all pairs
eval/judge.sh .    # speed, and the share of pairs found, on six sets
cargo test --release
```

`bench/` has the tools for looking at single steps. The whale recording is from MBARI's
[Pacific Ocean Sound](https://docs.mbari.org/pacific-sound/), 2 November 2017.

## Credits

The idea and the fingerprints come from FAST: Yoon and colleagues,
[Earthquake detection through computationally efficient similarity search](https://doi.org/10.1126/sciadv.1501057), 2015, and Rong
and colleagues, [Locality-sensitive hashing for earthquake detection](https://arxiv.org/abs/1803.09835), 2018. The waveforms are from
the Southern California Seismic Network and come with FAST. The code was written with Claude Code.

Apache License 2.0. See [NOTICE](NOTICE).
