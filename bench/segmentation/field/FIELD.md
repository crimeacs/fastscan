# Live colouring of real field recordings, six sound models, and an archive cost test (2026-12-24)

**In short:** fastscan has no unfair advantage for colouring live sound. Running averages of the same vectors colour better on all three test
sets, and need only 6 to 20 comparisons a window, so there is nothing for a similarity index to speed up. Over an archive of 97,424 real windows
fastscan's index costs 7 to 62 times fewer cycles than an exact scan (up to 100 matches a query), but FAISS on the original vectors costs about the same.

## Live colouring
Each window's colour is final when it ends and uses past sound only. Score `recognised()`: correlation of "same class" and "same colour" over pairs
of single-class windows at least 30 s apart, per recording, averaged. 0 is chance, 1 perfect. It replaced AMI after tuning runs and before any test
scoring, because a clock that ignores the sound got as much AMI as the best method on streets. Settings and encoder (sl-BEATs) were chosen on Powdermill birds and TUT
development streets, frozen in `plan.json`; each test set was scored once.

| Test set, sl-BEATs | Recordings | fastscan | Exact links | Running averages | BIRCH | Clock | fastscan minus averages (95%) |
|---|---|---|---|---|---|---|---|
| City streets (TUT 2017 evaluation) | 7 | -0.025 | -0.030 | 0.121 | 0.079 | 0.009 | -0.146 (-0.216 to -0.069) |
| Coffee farm birds | 23 | 0.147 | 0.171 | 0.259 | 0.233 | 0.082 | -0.112 (-0.172 to -0.046) |
| Sierra Nevada birds | 79 | 0.122 | 0.117 | 0.232 | 0.143 | 0.065 | -0.110 (-0.155 to -0.065) |

fastscan's codes are not the weak part: minus exact links +0.004, -0.024, +0.005, every interval includes 0. The rule (link to the nearest earlier windows) is.
The new encoder and `fly_f32` score alike (-0.003, +0.005, +0.009), as do the live index and the full scan.

## Sound models
Running averages / fastscan, test sets. Only the sl-BEATs column was chosen beforehand; the rest is description, not a new choice.

| Model | Streets | Coffee | Sierra | Mean, averages |
|---|---|---|---|---|
| sl-BEATs | 0.121 / -0.025 | 0.259 / 0.147 | 0.232 / 0.122 | 0.204 |
| Perch 2 | -0.014 / -0.002 | 0.267 / 0.161 | 0.256 / 0.221 | 0.170 |
| CLAP larger | 0.093 / -0.008 | 0.110 / 0.113 | 0.145 / 0.184 | 0.116 |
| CLAP unfused | 0.044 / 0.049 | 0.145 / 0.113 | 0.150 / 0.126 | 0.113 |
| EAT | 0.154 / 0.051 | 0.101 / 0.042 | 0.071 / 0.072 | 0.109 |
| Spectrum, no model | 0.050 / 0.000 | 0.117 / 0.060 | 0.039 / 0.040 | 0.069 |

Averages are ahead in 12 of 18 cells. The largest lead of fastscan is CLAP larger on Sierra (+0.04; no interval computed).
sl-BEATs and TUT are for non-commercial use only.

## Archive cost
1,000 windows of held-out recordings against 97,424 windows of the others (all five sets); centred, length 1; one thread; `archive_prep.py`, `archive.rs`,
`archive_faiss.py` and `results/archive` in `bench/embeddings`. The cosine limit gives the stated number of matches a query on average. Million cycles a query (million instructions) for the
cheapest setting that finds at least 95% of them; fastscan includes making the code and checking each hit with the true cosine.

| Model | Matches | Exact scan | fastscan index | FAISS IVF, original vectors | FAISS HNSW |
|---|---|---|---|---|---|
| sl-BEATs | 1 | 20.3 | 0.71 (1.89) | 0.51 (1.46) | 1.32 |
| | 10 | 20.3 | 0.85 (2.11) | 0.74 (2.08) | 6.10 |
| | 100 | 20.3 | 1.39 (2.31) | 1.27 (3.76) | not reached |
| CLAP unfused | 1 | 16.2 | 0.26 (0.33) | 0.32 (0.69) | 0.80 |
| | 10 | 16.2 | 0.26 (0.33) | 0.48 (1.02) | 6.76 |
| | 100 | 16.2 | 2.34 (4.37) | 1.27 (2.61) | not reached |
| Perch 2 | 1 | 35.8 | 0.66 (1.45) | 0.47 (1.24) | 0.80 |
| | 10 | 35.8 | 0.66 (1.45) | 0.84 (2.33) | 3.10 |
| | 100 | 35.8 | 1.25 (1.99) | 1.61 (4.24) | not reached |

- At 1,000 matches FAISS is level or cheaper everywhere: 2.6 against 2.9, 2.5 against 5.4; on Perch 2 the index stops at 90% found.
- Strict and incomplete search is fastscan's best case: sl-BEATs, 1 match, 81% found at 0.09 against 75% at 0.24.
- Adding a row: code plus insert 0.05 to 0.06 M cycles; FAISS IVF with 256 lists 0.04 to 0.09, plus training; HNSW 0.57 to 0.71.
- A CLAP window costs 359 M cycles, so either search is at most 1.5% of it at this size.
- Not tested: real archives beyond 97,424 windows, FAISS on fastscan's codes (done on text only), RaBitQ, more than one split. Both sides' settings were picked from the same runs,
  and the Mac was busy, which makes cycles noisy; instructions agree with the picture.

## Data notes
Five coffee FLACs do not open in libsndfile; decoded with `afconvert`, sample MD5 equal to the one stored in each file. Sixteen Sierra recordings are 3 to 4 s shorter than their labels.
