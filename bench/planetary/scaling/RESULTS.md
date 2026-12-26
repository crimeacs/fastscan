# Clustering random TrEMBL proteins at 90%, 1 to 16 million (24 Dec 2026)

Cycles in billions, 8 threads, all steps after the tool's own input format. `banded` = 64-byte rows, 64 tables, exact banded edit distance.
Mean of 3 runs at 1M (vast: 1 run), of 2 for fastscan at 4M and for banded at 16M; one run for every other cell.

| | 1,001,028 | 4,001,488 | 16,002,194 | growth 4M to 16M | peak GB at 16M |
|---|---:|---:|---:|---:|---:|
| fastscan banded | 18.8 | 160.5 | 2,165 | 13.5x | 4.2 |
| fastscan packed (full edit distance) | 31.1 | 364.1 | 5,426 | 14.9x | 4.1 |
| fastscan vast, as it was | 974 | not run: forecast ~2 TB of temporary files | not run | | |
| DIAMOND 2.2.9 linclust | 426.8 | 2,240 | 12,053 | 5.4x | 9.8 |
| MMseqs2 20, Linclust 1 | 433.8 | 2,530 | 12,403 | 4.9x | 6.6 |
| MMseqs2 20, Linclust 2 (default) | 1,187 | 6,081 | 38,165 | 6.3x | 10.9 |

Recall at 16M, true pairs in one cluster (1,744 pairs of 215 proteins; 95% interval of fastscan's lead, resampling proteins, `recall.py`):

| | 90-95% (1038) | 95-98% (470) | 98-100% (236) | all | fastscan ahead by, points |
|---|---:|---:|---:|---:|---:|
| fastscan | .843 | .998 | .979 | .903 | |
| Linclust 2 | .831 | .972 | .966 | .888 | 1.5 [-1.2, 5.1] |
| Linclust 1 | .534 | .768 | .941 | .652 | 25.1 [15.9, 35.6] |
| DIAMOND | .502 | .755 | .932 | .628 | 27.5 [18.0, 37.6] |

## The rule
- `vast` as it is: GONE (temporary files over 200 GB by forecast at 4M).
- `packed`: HOLDS, 2.2x fewer cycles than DIAMOND, 7.0x fewer than Linclust 2. Made after seeing the first run.
- `banded`: HOLDS, 5.6x and 17.6x. Made after seeing all other runs; cluster files byte-identical to `packed` at all three sizes.
- No rival is within 2 points of fastscan in every band (Linclust 2 misses by 0.6 in the 95-98% band), so the cheapest rival of all was used; the verdict is the same against each.

## Growth
fastscan grows 3.7x per doubling, close to quadratic; rivals 2.2 to 2.5x. The lead over DIAMOND and Linclust 1 was 23x at 1M, 14 to 16x at 4M, 5.6x at 16M.
Carried on, it ends between about 120 and 210 million proteins (full quadratic, or the last growth kept); all of TrEMBL is 153.6 million. An extrapolation, not a run.
At 16M the join is 73% of the cycles: 84 billion meetings for 48 million candidates.

## Limits
- One shared Mac (load 14 to 20), one run per rival at 4M and 16M; repeats at 1M differed by up to 6%.
- Truth is identity over the whole length, which is fastscan's own definition; MMseqs2 and DIAMOND ask for 90% in the aligned part and 80% coverage. Members at 90% whole-length to their head: 1.00, .69, .73, .47.
- A random 10% of TrEMBL has fewer relatives per protein than all of it.
- Pairs are all held in memory; at the full 153.6 million they would not fit in 36 GB.
- At 1M, packed and vast give the same number of clusters and recall, but the files differ in a few lines (185,613 against 185,631 candidates).

## Fresh sample (FRESH.md): CONFIRMED
16,003,086 other proteins, `fastscan proteins` as built on scale-1b, nothing changed after the first run. One run each, billions of cycles.

| | cycles | against fastscan | peak GB | seconds | recall 90-95% (1159) | 95-98% (418) | 98-100% (304) | all (1881) | fastscan ahead by, points |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fastscan proteins | 2,135 | | 4.2 | 110 | .905 | .957 | 1.000 | .932 | |
| the same, original names | 2,386 | | 4.3 | 160 | the same clusters, checked line by line | | | | |
| DIAMOND | 12,192 | 5.7x | 9.6 | 567 | .578 | .811 | .961 | .692 | 24.0 [17.1, 32.1] |
| Linclust 1 | 12,990 | 6.1x | 16.8 | 817 | .523 | .727 | .911 | .631 | 30.1 [21.9, 39.2] |
| Linclust 2 | 41,029 | 19.2x | 11.7 | 2,730 | .851 | .938 | .987 | .892 | 4.0 [-1.7, 10.3] |

Rule: 5.7x (needed 4) and 19.2x (needed 12); recall 4.0 points above Linclust 2 (allowed 2 below). With original names 5.1x and 17.2x: still confirmed.
The first run used numbered names for all tools. createdb (122) and makedb (823) are not in the rivals' cycles.

## Limits, measured on made-up pairs (24 Dec 2026)
Random substitutions, 5,000 pairs a point. Found at exactly 90%: length 20 54%, 30 58%, 40 60%, 60 63%, 100 68%, 200 75%, 400 81%, 1,000 90%. At 93%: 99 to 100% from length 100 on.
One family of 1,200-letter variants: 2,500 6 s, 5,000 24 s, 10,000 99 s, 20,000 333 s (5.0 GB); a run at 40,000 was stopped by me. The rivals were not run on these.

## Status and how to repeat (25 Dec 2026)
- `fastscan proteins` is in main (crimeacs/fastscan#13, 9dee650) and in release 0.5.0. Its numbers and limits: `docs/benchmarks.md` there.
- `Cargo.toml` of bench/planetary now builds against that commit; checked. All of bench/planetary is on the branch planetary-bench.
- `fresh.sh` remakes every rival's run. Its databases and temporary folders (`fresh/db`, `mmtmp1`, `mmtmp2`) and `scaling/16002194.fa` were deleted on 24 Dec to free disk; `bench.sh` remakes the last from `all.fa`.
- The large sequence files (`fresh/real.fa`, `all.fa`, `all.seq`; `scaling/all.fa`, `all.seq`, `4001488.fa`) were deleted on 26 Dec to free 35 GB; results, times and truth are kept. In ~/.cache/fastscan-planetary, `gunzip -c trembl/uniprot_trembl.fasta.gz | target-pk/release/scale extract scaling` (or `fresh fresh`) makes them again: a slice of 3.1 million records gave the same bytes. This needs TrEMBL 2026_04, md5 9caff67e3e4dd77dbae30d7ddc708f85.
- Not done: comparing with representatives only, which would cure both the growth and the slow large families; all of TrEMBL; rivals on large families and on made-up pairs at 90%.
