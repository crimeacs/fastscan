# Benchmarks

"Possible" pairs are all pairs, n(n - 1)/2: what a search without an index would compare. fastscan does not compare
them all. "Compared" counts comparisons of the short summaries of two rows, again each time a pair meets in another
table, and "checked" counts comparisons of all 2,048 bits. `alike`, `vast`, `pairs` and `dedup` print all three.

## Work and spread

24 December 2026, five runs each with 8 threads, mean ± standard deviation, for the whole run from file to result.
MacBook with Apple M5 Max (18 cores), 36 GB of memory, macOS 27.2 (26B123), rustc 1.100.1. **The computer was busy**, with a
load of 40.97 to 51.59, so the times are longer than those below from 23 December, and cycles are the better measure.

| Command | Input | Possible | Compared | Checked | Pairs found | Billions of cycles | Billions of instructions | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `alike` at 0.8 | ChEMBL 37, 2,897,819 molecules | 4.2 trillion | 21.7 billion | 4.96 million | 4,493,675 | 116.2 ± 3.2 | 378.5 ± 1.1 | 33.74 ± 8.22 |
| `dedup` at 0.8 | 1 million made-up records, 403 MB | 500 billion | 717 million | 92,687 | 53,514 | 39.7 ± 1.1 | 92.2 ± 0.4 | 4.24 ± 0.88 |
| `pairs` at 115 bits | Hector Mine, 74,793 fingerprints | 2.8 billion | 13.1 million | 1.11 million | 291,226 | 1.15 ± 0.02 | 3.22 ± 0.01 | 0.11 ± 0.01 |
| `alike_file` at 0.85, one run, 6 threads | PubMed, 29,029,586 abstracts | 421 trillion | 87.2 billion | 59,607 | 48,974 | 1,943 | not measured | 220 |

The records are those that `texts(1_000_000, 1)` in `.github/speed.py` makes. The run on PubMed is the search in the README,
repeated to count, and found the same number of pairs.

## Which part of all pairs is compared

If this part stays the same as the rows get more, the work grows with their square. Each corpus was sampled at random, and a
smaller sample is part of a larger one. Recordings were sampled in blocks of 1,024 neighbours, because `pairs` uses the
neighbours. Recall is from 500 random rows of each sample, compared with all others, and added over the samples.

| Corpus | Search | From | Rows | Compared, fewest rows | Compared, most rows | Checked, most rows | Cycles for the last doubling | Found |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Molecules, ChEMBL 37 | `alike` | 0.7 | 90,000 to 2.88 million | 1.55% | 1.54% | 0.000436% | 3.8× | 9,982 of 10,001 |
| Molecules, ChEMBL 37 | `alike` | 0.8 | 90,000 to 2.88 million | 0.523% | 0.516% | 0.000118% | 3.7× | 2,669 of 2,675 |
| Molecules, ChEMBL 37 | `alike` | 0.9 | 90,000 to 2.88 million | 0.157% | 0.154% | 0.0000322% | 3.4× | 749 of 752 |
| Molecules, ChEMBL 37 | `vast` | 0.7 | 90,000 to 2.88 million | 0.451% | 0.0885% | 0.00846% | 3.6× | 9,978 of 10,001 |
| Molecules, ChEMBL 37 | `vast` | 0.8 | 90,000 to 2.88 million | 2.31% | 0.0581% | 0.00198% | 3.0× | 2,670 of 2,675 |
| Molecules, ChEMBL 37 | `vast` | 0.9 | 90,000 to 2.88 million | 0.128% | 0.00144% | 0.000269% | 1.7× | 750 of 752 |
| Abstracts, PubMed | `alike` | 0.7 | 125,000 to 4 million | 0.0621% | 0.0636% | 0.00000191% | 3.1× | 66 of 66 |
| Abstracts, PubMed | `alike` | 0.8 | 125,000 to 4 million | 0.118% | 0.0325% | 0.00000189% | 3.5× | 66 of 66 |
| Abstracts, PubMed | `alike` | 0.9 | 125,000 to 4 million | 0.0672% | 0.0175% | 0.00000185% | 3.5× | 66 of 66 |
| Abstracts, PubMed | `vast` | 0.7 | 125,000 to 4 million | 0.0505% | 0.00296% | 0.00000527% | 1.6× | 66 of 66 |
| Abstracts, PubMed | `vast` | 0.8 | 125,000 to 4 million | 0.0336% | 0.00155% | 0.00000185% | 1.6× | 66 of 66 |
| Abstracts, PubMed | `vast` | 0.9 | 125,000 to 4 million | 0.0146% | 0.000838% | 0.00000181% | 1.6× | 66 of 66 |
| Recordings, 9 channels | `pairs` | 115 bits | 42,000 to 672,000 | 0.290% | 0.0787% | 0.00791% | 2.4× | 4,449 of 4,455 |
| Recordings, 9 channels | `pairs` | 134 bits | 42,000 to 672,000 | 0.112% | 0.0160% | 0.00157% | 2.1× | 529 of 529 |
| Recordings, 9 channels | `pairs` | 150 bits | 42,000 to 672,000 | 0.0463% | 0.00504% | 0.000346% | 2.0× | 115 of 116 |

- **`alike` compares a constant part of all pairs**, so its work is quadratic, and the last doubling costs up to 4 times.
- **`vast` compares a smaller part when its keys get longer**, which happens in steps. On abstracts the work is then nearly
  proportional to the rows. On molecules it is not: at 0.7 and 0.8 the part stayed the same from 360 thousand rows on,
  and the last doubling cost 3.6 and 3.0 times.
- **`pairs` compares a smaller part as the recording gets longer**, over these sizes.

So a billion rows are within reach for texts, where this was [tried](#up-to-two-billion-rows) with mostly made-up rows, and
not shown for molecules. There the result is a limit too: 4.4 million pairs among 2.88 million molecules at 0.8, times 4 for each
doubling, would be about 500 billion pairs among a billion.

All 87 measurements are in [`bench/scale/curve.tsv`](../bench/scale/curve.tsv). Repeat them with
`cargo run --release --manifest-path bench/scale/Cargo.toml -- curve FILE alike 1 0.8 4 500 90000 180000`. Recall for abstracts
rests on few pairs, because few abstracts are alike. The similarity is that of the rows, not of the texts.

## Measured with the program

Apple M5 Max, 8 threads, on 23 December 2026, while the computer had other work too. Times are for the whole run, from
the file to the result.
The number of runs and their spread were not kept; a range is that of the runs seen.

| Command | Input | Result | Time |
|---|---|---|---:|
| `clones` | SciPy, 0.56 million lines | 1,469 pairs of blocks | 0.7–1.0 s |
| `clones` | a Python environment with PyTorch, 5.3 million lines in 12,297 files | 17,938 pairs of blocks | 10–15 s |
| `dedup` | 1 million made-up records, 731 MB, 4% near-duplicates | 45,172 pairs, 1.3 GB of memory | 1.5–2.3 s |
| `alike` at 0.8 | ChEMBL 37, 2,897,819 molecules | 4,493,675 pairs | 9 s, of which the search is 6 s |
| `pairs` at 115 bits | Hector Mine, 74,793 fingerprints | 291,226 pairs | 0.04 s, of which the search is 0.03 s |

### Copies of code that are found

`python3 eval/clones.py PROGRAM` plants copies of 900 functions of Python's standard library in other files.

| Copy | Tokens | 0.2.0 | 0.3.0 |
|---|---|---:|---:|
| exact | 50 to 99 | 86.9% | 95.9% |
| exact | 100 or more | 88.3% | 100.0% |
| other names | 50 to 99 | 75.2% | 93.4% |
| other names | 100 or more | 86.0% | 96.7% |
| other names and two new lines | 50 to 99 | 47.1% | 65.4% |
| other names and two new lines | 100 or more | 62.7% | 90.0% |

### Records removed without a check

Version 0.2.0 trusted the fingerprints unless told to `--verify`. On the million records above it removed 47,092, of
which 3,684 have no chain of pairs at the threshold to an earlier record. `--estimate` still does this, and takes about
0.3 s less.

## Web pages

`fastscan dedup --ngram 5 --threshold 0.75 --numbers-alike` against the near-duplicate removal of FineWeb and FineWeb2:
MinHash over groups of five words, 14 bands of 8 hashes, pages with one equal band linked without a comparison, one page
kept per chain. Apple M5 Max, 26 December 2026, with much other work on the computer, which is why the work is given in
instructions and cycles of all threads: instructions repeat between runs, cycles moved by up to a factor of two.

English pages of 50 words or more from 100 random files of the Common Crawl of April 2024, 1,268,555 pages, 10 GB.
The truth is the exact similarity of 4,995 random pages with every other page. A copy is a page at 0.75 or more.

| Program | Instructions, billions | Cycles, billions | Pages removed | Pages with a copy that are grouped | Grouped pages without a copy |
|---|---:|---:|---:|---:|---:|
| datatrove 0.11.0, as for FineWeb | 162,179 | 42,310 | 13.7% | 99.0% | 31.5% |
| The same method in Rust | 3,736 | 742 | 13.7% | 98.9% | 31.9% |
| `fastscan dedup --estimate` | 1,196 | 340 to 580 | 10.0% | 97.0% | 9.3% |
| `fastscan dedup` | 1,657 | 577 | 9.3% | 99.7% | 0.3% |

Most of datatrove's work is splitting words in Python. Of fastscan's, nine tenths is reading the texts and making the
fingerprints; the search for groups is a twentieth. The pages that `--estimate` groups without a copy all have a page
between 0.60 and 0.75. On 59,075 pages whose main text was taken with trafilatura, as for FineWeb, MinHash grouped 13.7%
without a copy, and the checked search none.

With 12.7 million such pages, MinHash with 14 bands of 8 removed 28.8% and fingerprints alone 21.2%. The largest group of
MinHash had 28,292 pages, which were 11,145 groups by fingerprints. A search for all pairs at this size found 158 million,
took 2,075 billion cycles and wrote over 200 GB of temporary files; the search for groups took 288 billion and wrote none,
for the same groups.

These tables were measured with one page kept per chain of similar pairs, which is now `--chain`. A chain can join pages
that are not similar: on the 59,075 pages, 484 of the 2,896 pages it removed had no page left at 0.75 or more. By default
`dedup` now removes a page only if a page that stays is that similar. It removes 2,746, of which 2 have no such page,
for 36.1 billion instructions against 36.0. This rule was not measured on millions of pages.

FineWeb sample-10BT, 14,868,862 pages in one file of 46.6 GB, which were deduplicated once already, within each crawl:

| | Instructions, billions | Cycles, billions | Time | Memory | Removed |
|---|---:|---:|---:|---:|---:|
| `fastscan dedup` | 6,768 | 4,470 | 385 s | 12.5 GB | 77,994 (0.52%) |
| `fastscan dedup --estimate` | 6,543 | 4,652 | 504 s | 16.9 GB | 82,459 (0.55%) |

The file is larger than the memory of the computer, and two thirds of the processor time went to the system for reading
it. The author of fastdedup reports 36 min 44 s and 23 GB on a server with 16 processors for the same pages, with groups
of three characters at 0.8, no comparison of texts, and 105,044 removed, so the two results are not the same task.
`bench/webdedup` has the output of these runs and the scripts that made the pages from the crawl.

## Up to two billion rows

`fastscan vast` at a similarity of 0.8, with 14 to 16 threads on an Apple M5 Max with 36 GB of memory and other work.
The first 29 million rows are abstracts in PubMed. The others are made up: joined from parts of these, and 1 in 100 a
changed copy of an earlier row. No real collection of a billion rows was tried.

| Rows | Time | Memory | Temporary files | Cycles per row | Planted pairs found | Those from 0.80 to 0.85 |
|---:|---:|---:|---:|---:|---:|---:|
| 29 million | 6.4 s | 1.4 GB | 3.7 GB | 5,300 | | |
| 100 million | 25 s | 1.2 GB | 16 GB | 5,500 | 99.77% | 99.1% |
| 1 billion | 212 s | 2.6 GB | 174 GB | 5,400 | 99.77% | 99.1% |
| 2 billion | 656 s | 3.5 GB | 368 GB | 6,100 | 99.77% | 99.1% |

600 random rows compared with all of the billion had 9 similar pairs, and all 9 had been found.

Billions of cycles for the same rows in memory:

| Rows | Similarity | `alike` | `vast` |
|---|---:|---:|---:|
| 16 million abstracts | 0.8 | 529 | 78 |
| 2.9 million molecules | 0.8 | 95 | 54 |
| 1 million molecules | 0.6 | 281 | 102 |
| 100 thousand rows with half of the bits set | 0.8 | 35.7 | 5.0 |

Below one or two million abstracts, `alike` takes less.

## Sixteen million proteins

`fastscan proteins` at 90% identity against the clustering commands of [DIAMOND](https://github.com/bbuchfink/diamond)
2.2.9 and [MMseqs2](https://github.com/soedinglab/MMseqs2) 20: 16,003,086 random proteins of TrEMBL 2026_04, 8 threads,
10 GB allowed to the others, on an Apple M5 Max with other work. One run each. The settings of fastscan were chosen on
another sample, and what would count as a success was written down before this one was searched.

| Program | Billions of cycles | Memory | True pairs in one cluster | Those from 90 to 95% |
|---|---:|---:|---:|---:|
| `fastscan proteins` | 2,135 | 4.2 GB | 93% | 91% |
| DIAMOND `linclust` | 12,192 | 9.6 GB | 69% | 58% |
| MMseqs2 `linclust`, version 1 | 12,990 | 16.8 GB | 63% | 52% |
| MMseqs2 `linclust`, version 2, the default | 41,029 | 11.7 GB | 89% | 85% |

- The true pairs are 1,881, from comparing 1,000 random proteins with all others by edit distance. The 4 points between
  fastscan and the default of MMseqs2 are within chance (95% interval −2 to 10).
- A true pair has 90% identity over the whole length of both proteins, as fastscan counts it. The others ask for 90% in
  the aligned part and for 80% coverage, so this measure favours fastscan.
- fastscan's cycles include reading the FASTA file and writing the names; making the databases of the others is left out.
  With the original names of TrEMBL instead of short numbers, fastscan took 2,386.
- The lead shrinks with size. On the first sample it was 19 times against DIAMOND at 1 million proteins, 13 at 4 million
  and 5.5 at 16 million. If this goes on, it ends somewhere above 100 million.

### Limits of the protein search

**Pairs just above 90% are missed more often.** Made-up pairs of random proteins, 5,000 for each number, with letters
replaced at random places, which is the hardest case: nearly every change spoils three groups of letters. Share found:

| Length | 90% identity | 91% | 92% | 93% | 95% |
|---:|---:|---:|---:|---:|---:|
| 100 | 68% | 85% | 96% | 99% | 100% |
| 350 to 400 | 81% | 95% | 99% | 100% | 100% |
| 1,000 | 90% | 97% | 99% | 100% | 100% |

At 90%, 54% are found at a length of 20 and 63% at 60. In real proteins the changes lie closer together, and the pairs
of the table above from 90 to 95% were found in 91% of cases. Whoever needs all pairs at 90% should use an exact method.

**Large families of near copies are slow.** All pairs in a family are compared, so twice the members take four times
the work. One family of made-up proteins with 1,200 letters, 8 threads:

| Members | Time | Memory |
|---:|---:|---:|
| 2,500 | 6 s | 0.1 GB |
| 5,000 | 24 s | 0.4 GB |
| 10,000 | 99 s | 1.3 GB |
| 20,000 | 333 s | 5.0 GB |

About 45,000 different proteins that are all alike have the billion pairs at which it stops by default
(`--most-pairs`). Collections with many variants of one protein, such as those of a virus under surveillance, are not
for this command. Exact copies cost little, because each is looked at once.

**Size.** The largest run had 16 million proteins. There, four times the proteins took 13 times the cycles, against 5 to
6 times for the other programs. All of TrEMBL, 154 million, was not tried, and its pairs would not fit in 36 GB.

**Meaning of a cluster.** Every member has the asked identity with its representative, but two members may have less
with each other, down to about 80%. A fragment does not join its whole protein. Letters such as X and U count as
ordinary letters, and regions of low complexity are not masked. Identity below 90% is refused, as the search was not
measured there.

## Recordings cut at uneven gaps

Share of planted pairs with a similarity of 0.65 or more somewhere, with fingerprints every 5 frames and at uneven gaps
of 5.2 on average. 220 clips of [ESC-50](https://github.com/karolpiczak/ESC-50), cut to one length, were each added
twice to recordings of wind and rain, at random times. Fingerprints span 0.56 s, and a frame is 16 ms.

| Length of the sound | Even, 12 dB | Uneven, 12 dB | Even, 3 dB | Uneven, 3 dB |
|---|---:|---:|---:|---:|
| 0.15 s | 10% | 34% | 3% | 8% |
| 0.3 s | 16% | 45% | 8% | 18% |
| 0.6 s | 17% | 51% | 11% | 24% |
| 1.2 s | 21% | 65% | 11% | 33% |
| 2.4 s | 25% | 73% | 17% | 44% |

`join` finds 99.3 to 99.9% of all similar pairs among such fingerprints of four recordings of the ground, against 99.4 to
99.97% with even gaps. For known repeating earthquakes at Parkfield, recorded at two stations, 94% of the pairs reach
0.65 at both, against 49%. That was measured with a prototype of the same pattern.

## Comparisons of methods

These are from the time of version 0.2.0, and were not repeated since. They compare **methods**: apart from FAISS, FAST
and FPSim2, the others were written in C++ or Rust for the comparison, so the times say nothing about the products that
use these methods. `bench/` has the programs for recordings and molecules.

**Recordings**: 75 thousand fingerprints, similarity from 0.4.

| Method | Billions of CPU cycles | Similar pairs found |
|---|---:|---:|
| `fastscan pairs` | 0.6 (M1 Pro), 1.3 (M5 Max) | 99.4–99.9% |
| [FAISS](https://github.com/facebookresearch/faiss) binary IVF | 20 | 99.5%, each twice |
| [FAST](https://github.com/stanford-futuredata/FAST), 100 tables, 2 votes | 98 | 90%; 4 of 5 reported pairs are below 0.4 |
| [PPJoin](https://ssjoin.dbresearch.uni-salzburg.at/), exact | 450–2,400 | 100% |

**Molecules**: 300 thousand from ChEMBL, similarity from 0.8.

| Method | Billions of CPU cycles | Similar pairs found |
|---|---:|---:|
| `fastscan alike` | 1.2 (M5 Max), 3.3 (M1 Pro) | 99.2–99.98% |
| PPJoin, exact | 51 | 100% |
| All pairs with bounds on the number of bits, exact | 380–404 | 100% |
| [FPSim2](https://github.com/chembl/FPSim2) `symmetric_distance_matrix`, exact | 830 | 100% |
