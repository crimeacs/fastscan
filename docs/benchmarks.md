# Benchmarks

Start with the [exact comparison against four ssjoin methods](../bench/comparisons/README.md),
[web deduplication](#web-pages) and [protein clustering](#sixteen-million-proteins).
The [standalone exact join](../bench/exact80/README.md) has its own reproduction steps.
The CLI measurements below include separate recall and file-processing costs.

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

`fastscan dedup --ngram 5 --threshold 0.75 --numbers-alike --chain` against a FineWeb-style recipe using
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

Of the 630 sampled pages with a copy, Fastscan grouped 628, DataTrove 624 and Rust MinHash 623.
The final column counts pages with **no qualifying match anywhere** among sampled pages assigned to
a group of at least two. The counts were 2/630, 287/911 and 292/915 respectively. A page with a copy
elsewhere can still be grouped incorrectly. Neither percentage measures pair recall or the fraction
of removed pages that lost their last copy.

Checked Fastscan used **55.6% fewer instructions** than Rust MinHash (1,657 vs 3,736 billion).
DataTrove used 97.9× as many instructions as Fastscan. This includes tokenization and is a poor
estimate of the difference between search algorithms.

Most of datatrove's work is splitting words in Python. Of fastscan's, nine tenths is reading the texts and making the
fingerprints; the search for groups is a twentieth. The pages that `--estimate` groups without a copy all have a page
between 0.60 and 0.75. On 59,075 pages whose main text was taken with trafilatura, as for FineWeb, MinHash grouped 13.7%
without a copy, and the checked search none.

With 12.7 million such pages, MinHash with 14 bands of 8 removed 28.8% and fingerprints alone 21.2%. The largest group of
MinHash had 28,292 pages, which were 11,145 groups by fingerprints. A search for all pairs at this size found 158 million,
took 2,075 billion cycles and wrote over 200 GB of temporary files; the search for groups took 288 billion and wrote none,
for the same groups.

The Common Crawl results above kept one page per chain of similar pairs. Use `--chain` in a build from main. A chain can join pages
that are not similar: on the 59,075 pages, 484 of the 2,896 pages it removed had no page left at 0.75 or more. By default
the source build now removes a page only if a page that stays is that similar. It removes 2,746, of which 2 have no such page,
for 36.1 billion instructions against 36.0. This rule was not measured on millions of pages.

### More web tools on extracted text

On the smaller set, 58,997 of 59,075 pages were scored against the collection, including 4,074
with a qualifying copy. The prototype and reference both normalize numbers, favoring Fastscan.
Results use each tool's grouping policy. The percentages use the same definitions as above.

| Implementation | Pages with a copy grouped | Grouped without a copy | Billion instructions |
|---|---:|---:|---:|
| Fastscan checked prototype | 100.0% | 0.0% | 24 |
| Fastscan estimate | 97.6% | 3.4% | 22 |
| Rust MinHash 14 × 8 | 98.7% | 13.7% | 74 |
| datasketch 2.1.0, 128 permutations, estimate check | 89.5% | 1.4% | 483 |
| rensa 0.6.0, RMinHashDeduplicator | 91.2% | 2.2% | 156 |
| fastdedup d2c4614, five words | 91.0% | 2.3% | 114 |
| duplodocus 02cf2f7, nine uniseg tokens | 96.1% | 14.0% | 262 |

Keeping numbers distinct in Fastscan against the same reference changed the scores to 99.2% and 5.1%.
The prototype included encoding and joining. The datasketch run also scored unchecked candidates.
Tokenization, defaults and language overhead differ. These results do not establish a training quality benefit.

### Already deduplicated pages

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

### Loose similarity

`alike` and `vast` are made for pairs that share much. Two measurements show where that ends.

**`alike` misses pairs when the limit is low.** Share of the pairs found by `alike` of version 0.4.0, not repeated since,
in fingerprints of short windows of recordings and sequences:

| Data | Similarity from | Pairs found |
|---|---:|---:|
| sleep, phone motion | 0.28 to 0.32 | 95–97% |
| heartbeats | 0.07 to 0.13 | 72% |
| human DNA | 0.07 to 0.13 | 55% |
| birdsong | 0.07 to 0.13 | 49% |

**`vast` lists every pair, which gets dear.** Windows of 300 letters of the human genome at a similarity of 0.20, version
0.5.0. The prototype keeps only about ten close relatives of each window, and is not part of the program.

| Method, 600 thousand windows | Billions of cycles |
|---|---:|
| Every pair (calculated) | 2,500 |
| `fastscan vast` | 842 |
| FAISS 1.16.1 on the same bits, lightly tuned; 82% of the repeats with a relative linked | 281 |
| Prototype with ten relatives; 85% linked | 30 |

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

- The true pairs are 1,881, from comparing 1,000 random proteins with all others by edit distance. Fastscan grouped 93.2%, DIAMOND 69.2%, Linclust 1 63.1% and Linclust 2 89.2%.
  The 4.0-point lead over Linclust 2 is uncertain (95% interval −1.7 to +10.3 points).
- A true pair has 90% identity over the whole length of both proteins, as fastscan counts it. The others ask for 90% in
  the aligned part and for 80% coverage, so this measure favours fastscan.
- fastscan's cycles include reading the FASTA file and writing the names; making the databases of the others is left out.
  With the original names of TrEMBL instead of short numbers, fastscan took 2,386.
- On the [development sample](https://github.com/crimeacs/fastscan/blob/64ddf1f20945d241de87114fe14a4a7929ba926a/bench/planetary/scaling/RESULTS.md),
  DIAMOND used 22.7×, 14.0× and 5.6× the cycles of the banded implementation at 1, 4 and 16 million.
  At 16 million, Linclust 2 used 17.6× the cycles. The table above uses a fresh sample.
  No full TrEMBL clustering run establishes a crossover.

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

## Sorting a recording into its parts

Can a recording sort itself? It is cut into short windows, each becomes a fingerprint, every window is compared with every
other, and the alike are grouped. No labels are used except for scoring. **fastscan has no command for this.** These are
scripts around its fingerprints, with an exact comparison of all pairs instead of its search, which misses pairs at such
low limits (see [Loose similarity](#loose-similarity)). Measured from 23 to 26 December 2026.

Agreement with the true parts is adjusted mutual information: 0 is chance, 1 is perfect. *First* is one setup for each
kind, frozen and scored once on recordings kept aside. *Best* is the best of 1,726 setups on other recordings, then
scored on the same recordings, so for a second time. The leading tools ran with their defaults or a small choice of
settings, and did not get that search. In brackets: 95% interval over recordings.

| Data | Recordings | First | Best | Leading tool | Its score | Best minus leading tool |
|---|---:|---:|---:|---|---:|---:|
| Phone motion | 12 | 0.77 | 0.84 | CLaP | 0.69 | +0.15 (0.04 to 0.32) |
| Birdsong, syllables | 6 | 0.72 | 0.82 | UMAP and HDBSCAN | 0.83 | −0.02 (−0.10 to 0.06) |
| Two voices in turn | 3 | 0.81 | 0.82 | DiariZen | 0.82 | 0.00 (−0.08 to 0.07) |
| Languages of code | 8 | 0.64 | 0.78 | Magika | 0.78 | −0.01 (−0.04 to 0.03) |
| Meetings, who speaks | 7 | 0.71 | 0.71 | DiariZen | 0.75 | −0.05 (−0.09 to −0.02) |
| Sounds that return, artificial mixes | 20 | 0.50 | 0.57 | CLAP vectors, grouped | 0.74 | −0.17 (−0.20 to −0.14) |
| Python projects | 5 | 0.37 | 0.56 | Qwen3 vectors, grouped | 0.53 | +0.04 (0.01 to 0.06) |
| Stages of sleep | 8 | 0.52 | 0.53 | YASA | 0.59 | −0.07 (−0.10 to −0.03) |
| Bacterial DNA | 6 | 0.28 | 0.48 | ISEScan and two gene finders | 0.76 | −0.28 (−0.39 to −0.15) |
| Two voices at once | 3 | 0.48 | 0.46 | DiariZen | 0.39 | +0.07 (0.00 to 0.17) |
| Parts of songs | 30 | 0.41 | 0.41 | SongFormer | 0.55 | −0.15 (−0.25 to −0.04) |
| Server logs | 12 | 0.36 | 0.37 | Drain and LogCluster | 0.41 | −0.04 (−0.08 to 0.00) |
| Plays, who speaks | 8 | 0.15 | 0.28 | Qwen3 vectors, grouped | 0.23 | +0.05 (0.04 to 0.07) |
| Aftershocks | 5 | 0.18 | 0.22 | CLaP | 0.13 | +0.09 (0.07 to 0.11) |
| Heartbeats | 7 | 0.14 | 0.19 | none found | | |
| Human DNA, repeats | 11 | 0.08 | 0.10 | Red | 0.22 | −0.12 (−0.15 to −0.10) |
| Quiet against earthquakes | 6 | 0.02 | 0.08 | none compared | | |
| Heart rhythm | 2 | 0.06 | 0.01 | CLaP | 0.14 | −0.13 (−0.14 to −0.13) |

- It works where the same thing returns and looks the same each time. Phone motion is easier than it looks: equal or
  shifted pieces already score 0.65.
- **The fingerprints add no accuracy.** Without them, the same numbers score the same within 0.002 at the median.
- The voices use a trained voice model to describe a window. For plays and aftershocks the true parts could not be
  told from the first descriptions even with labels, so those scores say little.
- Edges are poor: with the silence kept, those of birdsong are found worse than by chance (F1 0.16 against 0.27).
- Live, on field recordings of streets and birds, joining windows by their nearest neighbours lost to simple running
  averages on all three test sets.

Cost with the first setup, on one development recording of each kind, in millions of cycles and instructions per window,
from the recording to the groups. The low cost comes from the short pipeline: making a fingerprint of 256 numbers takes
0.15 million cycles, and comparing two takes 14 cycles.

| Data | Tool | fastscan, cycles | Tool, cycles | fastscan, instructions | Tool, instructions |
|---|---|---:|---:|---:|---:|
| Phone motion | CLaP | 0.31 | 1,040 | 0.71 | 4,980 |
| Sounds that return | CLAP vectors | 0.99 | 289 | 3.0 | 925 |
| Languages of code | Magika | 7.6 | 124 | 20.8 | 591 |
| Bacterial DNA | ISEScan and two gene finders | 0.48 | 6.3 | 1.3 | 21 |
| Stages of sleep | YASA | 0.78 | 3.3 | 1.9 | 8.0 |
| Server logs | Drain and LogCluster | 0.23 | 0.61 | 1.1 | 2.1 |
| Birdsong | UMAP and HDBSCAN | 0.44 | 0.62 | 0.91 | 1.6 |
| Human DNA | Red | 0.19 | 0.13 | 0.59 | 0.42 |

### Naming groups in months of ocean sound

A person cannot label months of sound, but can name one typical moment of each large group. Does that beat naming other
moments? 100 names each, given by the published lists of whales, ships, fish and explosions, on 10-second windows of the
[SanctSound](https://sanctsound.ioos.us/) recorder MB01 in Monterey Bay. Scored once a year, F1 averaged over the listed
sounds: four in 2019, three in 2020. The two years cannot be compared with each other.

| 100 names on | 2019, 40 days | 2020, 109 days |
|---|---:|---:|
| Groups, hand-made description | 0.235 | 0.287 |
| Groups, network trained on animal sounds | | 0.233 |
| Groups, 70 names on the first and 30 on the second | | 0.301 |
| k-means groups, hand-made description | 0.165 | 0.258 |
| Loud moments, best variant | 0.174 | 0.223 |
| Random moments, best variant | 0.163 | 0.227 |

- **It missed the bar set beforehand in both years**: 10 points above random moments in 2019, and above the best other way
  in 2020. Blue whales score about 0.5 and ships
  0.3 to 0.4; explosions and fish stay near 0.
- Finding relatives for all 3.94 million windows of both years took 20 s, 0.64 trillion cycles and 1.34 trillion
  instructions with the prototype above. A sample of 300 thousand windows still held 53 of 56 groups that returned in both
  years without matching a list, so the size was not needed. None of the 56 was shown to be a new sound.

### More data around the same DNA

Here size did help. The same 30 stretches of the human genome, with 100 names, while more of the genome is sorted along
with them; settings frozen, scored once:

| Windows in all | Repeats named right | Named wrong | Billions of cycles for the links |
|---:|---:|---:|---:|
| 20 thousand | 12.2% | 0.1% | 1.1 |
| 200 thousand | 15.6% | 0.2% | 10 |
| 2 million | 19.2% | 0.1% | 107 |
| 6 million | 20.5% | 0.1% | 383 |

The gain is 8.3 points (95% interval 6.2 to 10.7). Four in five repeats stay without a name.

## Where other methods win

- **Dense vectors.** Early speedups on centered FineWeb embeddings were withdrawn. Thresholds used
  scored pairs and a rival evaluated pairs twice. With thresholds chosen on held-out data and raw
  embeddings, a tuned sign-bit IVF join lost by at most 1.5× on FineWeb at cosine 0.90 and won on
  Wikipedia and at 0.85. With SME2 it was faster by elapsed time on both collections at 0.90.
- **Video.** At equal source recall on 288 queries over 506,564 frames, indexed signs used
  62.27 billion instructions and 31.51 billion cycles versus 68.11 and 33.44 for Fastscan.
  On 94 recuts, Fastscan used 12.9% fewer instructions but only 1.1% fewer cycles end to end.
- **Exact joins.** [The full prototype comparison](../bench/comparisons/README.md) shows why
  choosing between a scan and an index matters on smaller inputs.

## Comparisons of methods

These historical runs used version 0.2-era methods. Machines, output conventions and recall differ.
These are comparisons of **methods**. Apart from FAISS, FAST
and FPSim2, the others were written in C++ or Rust for the comparison, so the times say nothing about the products that
use these methods. `bench/` has the programs for recordings and molecules.

**Recordings**: 75 thousand fingerprints, similarity from 0.4.

| Method | Billions of CPU cycles | Similar pairs found |
|---|---:|---:|
| `fastscan pairs` | 0.6 (M1 Pro), 1.3 (M5 Max) | 99.4–99.9% |
| [FAISS](https://github.com/facebookresearch/faiss) binary IVF | 20 | 99.5%, each twice |
| FAISS exact binary search | 160 | 100% |
| [FAST](https://github.com/stanford-futuredata/FAST), 100 tables, 2 votes | 98 | 90%; 4 of 5 reported pairs are below 0.4 |
| [PPJoin](https://ssjoin.dbresearch.uni-salzburg.at/), exact | 450–2,400 | 100% |

**Molecules**: 300 thousand from ChEMBL, similarity from 0.8.

| Method | Billions of CPU cycles | Similar pairs found |
|---|---:|---:|
| `fastscan alike` | 1.2 (M5 Max), 3.3 (M1 Pro) | 99.2–99.98% |
| PPJoin, exact | 51 | 100% |
| All pairs with bounds on the number of bits, exact | 380–404 | 100% |
| [FPSim2](https://github.com/chembl/FPSim2) `symmetric_distance_matrix`, exact | 830 | 100% |
