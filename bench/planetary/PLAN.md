# A billion real proteins: benchmark plan

Status: stage 0 and the repeated TrEMBL sweep done on 24 December 2026, see [RESULTS.md](RESULTS.md). The discovery search across phyla closed on 25 December 2026 with no new protein. Still open: score the sealed blind test ([blind-test-2026-12-24](blind-test-2026-12-24/README.md)) at the first UniProt release after 2026_04 that fills in 1,000 or more entries. Stage 1 fits. **Stage 2 does not fit on this disk**
with `vast` as it is: thresholds that find similar proteins need far more temporary space than assumed below.

## Question

Does `fastscan vast` keep its cost per row and its recall on a real collection of a billion rows? So far only
29 million of the billion were real (PubMed abstracts); the rest were made from them (`docs/benchmarks.md` on `scale-1b`).

## What fits on the M5 Max (36 GB of memory, 1.3 TB free)

| Source | Size of the source | Rows | As 256-byte rows | Verdict |
|---|---|---:|---:|---|
| UniRef100 2026_04 | 63 GB | 227,086,028 | 58 GB | stage 1 |
| GlobDB r232 proteins | 185 GB | not checked | over 215 GB | stage 2 |
| CELLxGENE Census, LTS 2025-11-08 | not checked | 99.6 million human cells, plus mouse | 26 GB or more | separate study |
| ESM Atlas SAE features | 5.1 TB for the first 1,000 shards; more follow | 6.8 billion | 1.7 TB | not on this disk; sample only |
| GenBank 275.0 | 67.74 trillion bases | 7.17 billion records | needs windows, not records | not now |
| AlphaFold DB | not checked | 241 million | 62 GB | needs a structure encoding first |

GlobDB r226 (159 GB) is the release in the original brief, said to have over 838 million proteins. r232 replaced it in June 2026.
With either, stages 1 and 2 together should pass a billion real rows.

## Stages, each with a gate

0. **Encoding, on Swiss-Prot (576,073 entries, 94 MB).** Choose the k-mer length and threshold against alignment identity.
   `vast` compares bits, not k-mer sets: by the formula in `encode.rs`, 0.8 on bits is about 0.88 on k-mers, or
   roughly 98.7% identity with 5-mers if differences are scattered. 90% identity is about 0.29 on bits, where `vast` is
   untested and will cost far more. Gate: recall and cost at the chosen threshold.
1. **UniRef100 alone.** Gate: cycles per row within 1.5 times the 5,400 measured before, and the number of pairs is manageable.
   Large protein families can make the output grow with the square of the family; UniRef100 has no identical full-length
   sequences, which removes the worst case.
2. **UniRef100 + GlobDB.** Remove exact copies by hash first, and report them separately. Needs about 800 GB at the peak
   if the downloads are kept: 250 GB of downloads, some 300 GB of rows, some 230 GB of temporary files. Encode while reading.
3. **Findings.** Unnamed proteins that match a reviewed one, and matches across kingdoms. Check each by alignment and
   against the source genome.

## What makes the result believable

- Recall: compare a few hundred random rows with every row, exactly. Also plant changed copies and report recall by similarity.
- Baselines on the same machine, at the same identity: MMseqs2 `linclust` and DIAMOND DeepClust. Compare the pairs or clusters found as well as time.
- Report cycles, instructions, peak memory and temporary bytes. Report time too, separately for encoding and for the join.
- Say "possible pairs", not "pairs compared". Exact copies need only a hash, so do not credit them to fastscan.

## The brief against the sources

| Brief | Source |
|---|---|
| GenBank 275.0: 7.17 billion records, 67.74 trillion bases | agrees with `gbrel.txt` |
| TrEMBL 2026_04: about 153.86 million | 153,646,132 (`relnotes.txt`) |
| Swiss-Prot: about 589 thousand | 576,073 (`relnotes.txt`) |
| Census: 96 million primary cells | 99.6 million unique human cells alone in LTS 2025-11-08 |
| ESM Atlas: 6.8 billion | agrees with the AWS registry |
| 4.23 million assemblies; 91.57 million "Predicted"; 838 million GlobDB proteins; 241.1 million AlphaFold | not checked |

The earlier sweep's summary gives 76.3 trillion possible pairs for all of TrEMBL, but 16.5 trillion for the 33.0 million
unnamed proteins from which the 44,292 came. Quote the second number with that finding.

## TODO: a billion proteins on one Mac

Status: not started. The packing was checked; the rest is design and arithmetic (24 December 2026).

Two different questions:

- **Known names for unnamed proteins (one side small).** Hold Swiss-Prot in memory and stream the billion past it. Needs
  almost no disk. The TrEMBL sweep already worked this way. Add GlobDB to the same sweep.
- **All similar pairs among a billion.** This is what does not fit. Three changes to `vast`:

1. [ ] **Rows of 64 bytes, not 256, without loss.** Protein rows set exactly one of 16 bits in each of 128 groups, so 4 bits
       per group are enough. Checked on all 576,073 rows of Swiss-Prot: every row comes back identical (33 empty ones need a
       mark). 1.1 billion rows: 70 GB, not 282 GB. This works only for rows from `oph_*`, not molecules.
2. [ ] **Tables in passes.** Write 8 tables, match, check, delete, go on. 141 GB of entries at a time for 1.1 billion rows, not
       722-2,658 GB. 95% needs 6 passes (keys of 4), 90% needs 19. Each pass reads the rows and computes its keys again.
       To list a pair once, keep it only if no earlier table joins it, which its two rows show.
3. [ ] **Pairs checked within the pass.** Today all candidates wait on disk, and so do rows sent to them (272 bytes per pair).
       Their number at a billion rows is not known.

Gates, in this order:

- [ ] Same pairs as `vast` today on Swiss-Prot, and cycles and instructions within 1.3 times.
- [ ] Real proteins at 5, 20, 80 and 227 million rows (UniRef100, 63 GB download, ask first). Go on only if cycles grow clearly
      slower than the square of the rows. Passes save disk, not cycles: on Swiss-Prot the join cost 2.6-3.1 times as
      much for twice the rows. This, not the disk, may be the real limit. Longer keys help, at the price of more tables
      (90%: 381 for keys of 5).
- [ ] UniRef100 + GlobDB, over a billion rows.
