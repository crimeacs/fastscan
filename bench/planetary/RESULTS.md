# Stage 0: near-identical proteins in Swiss-Prot

24 December 2026. 576,073 sequences, Apple M5 Max, 8 threads, other work running. Nothing was downloaded except the two
baseline programs.

**Truth.** 4,972 random proteins against all others by exact edit distance (`src/edit.rs`): 32,203 pairs from 90%.
Similarity here is 1 - distance / longer length, over whole sequences. No tool under test took part.

## Words and threshold decide what is found

Part of the true pairs found, `vast` with recall 0.98, then checked by edit distance. Billions of cycles, all steps.

| Letters | Threshold on bits | 90-95% | 95-98% | 98-100% | Cycles |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.80 | | 3.9% | 86.1% | 19 |
| 4 | 0.56 | 14.7% | 91.6% | 100% | 41 |
| 4 | 0.40 | 80.9% | 100% | 100% | 87 |
| 3 | 0.55 | | 99.5% | 100% | 51 |
| **3** | **0.40** | **98.6%** | **100%** | **100%** | **132** |
| 3 | 0.35 | 99.9% | 100% | 100% | 439 |

Rows 1 and 4 kept only pairs from 95%, the others from 90%. Use 3 letters at 0.55 for 95%, and 3 letters at 0.40 for 90%.

`bench/joinkey` uses the first setting: right for similarity of rows, but not a search for similar proteins.
The TrEMBL sweep used the second (4 letters, 0.56, the same encoding). See the last section.

## Against other programs: clusters at 90%

Billions of cycles and instructions of the whole program, children included. Median; runs of one program differ by at most 1.5%.

| | Cycles | Instructions | Runs | Peak memory | Clusters | 90-95% | 95-98% | 98-100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vast`, 3 letters, 0.40, then greedy clusters | 131 | 416 | 3 | 5.7 GB | 342,808 | 96.0% | 98.6% | 99.7% |
| DIAMOND 2.2.9 `linclust` | 636 | 2,254 | 3 | 1.1 GB | 367,121 | 68.2% | 87.9% | 91.7% |
| MMseqs2 20 `linclust` | 897 | 2,609 | 3 | 1.7 GB | 338,481 | 93.6% | 98.0% | 99.1% |
| DIAMOND 2.2.9 `cluster` | 1,788 | 6,538 | 2 | 4.3 GB | 365,315 | 70.8% | 89.4% | 92.0% |

The percentages are true pairs that ended in one cluster. Limits of this comparison:

- Making the databases of MMseqs2 and DIAMOND is not counted; reading the sequences is, for fastscan.
- The definitions differ. MMseqs2 and DIAMOND ask for 90% within the aligned part and 80% coverage, and DIAMOND estimates
  identity from the score. Truth uses whole sequences, as fastscan's check does, which favours fastscan.
- They also find similar parts of proteins and work far below 90%. fastscan does neither.
- The threshold was chosen on this truth, so its recall is slightly flattered.
- fastscan takes 3 to 5 times the memory of the linear-time programs.

## Growth, and why stage 2 does not fit

| Rows | 95%: join | 90%: join |
|---:|---:|---:|
| 72 thousand | 1.1 | 3.4 |
| 144 thousand | 2.7 | 8.0 |
| 288 thousand | 5.4 | 22 |
| 576 thousand | 14 | 70 |

At the last doubling the join costs 2.6 and 3.1 times as much, not 2. The 5,400 cycles per row at a billion rows were for
0.8 on bits and do not carry over. Low thresholds need many tables, and each takes 16 bytes per row on disk:

| | Tables | Temporary files, UniRef100 | Same, 1.1 billion rows |
|---|---:|---:|---:|
| 95% (0.55, keys of 4) | 41 | 149 GB | 722 GB |
| 95% (0.55, keys of 5) | 76 | 276 GB | 1,338 GB |
| 90% (0.40, keys of 4, the longest that `vast` allows) | 151 | 548 GB | 2,658 GB |

With 0.93 TiB free, UniRef100 fits. A billion rows do not, unless `vast` works through its tables in several passes.

## The TrEMBL sweep, repeated

24 December 2026. All of TrEMBL (153,646,132 records, md5 as published) streamed against 533,883 named proteins of
Swiss-Prot with `sweep stream`: 3 letters, 0.40, then exact edit distance. The old setting (4 letters, 0.56) was judged on
the same matches. Unnamed proteins by similarity to the closest named one:

| | New setting | Old setting | First sweep, as reported |
|---|---:|---:|---:|
| 90-95% | 43,055 | 11,968 | 10,770 |
| 95-100% | 32,453 | 31,095 | 28,250 |
| Identical | 5,272 | 5,272 | 5,272 |
| All | **80,780** | 48,335 | 44,292 |

2,115 billion cycles, 3,686 billion instructions, without `gzip`; 213 s with other work running. Records, unnamed (33,034,046),
searched (30,883,578) and identical agree exactly with the first sweep. That sweep kept 4 candidates per protein and
estimated identity, which probably explains 44,292 against 48,335.

**The forecast was too high.** Stage 0 said 60,000-70,000 at 90-95%; it is 43,055. The old setting finds 28% of these, not 15%.
Part of the reason: a protein counts as found if any of its matches is. With one possible match it is 23%, with five or
more 51%. The rest is not explained.

**The 32,445 that only the new setting finds** (`analyse.py`): 49% match a protein with evidence at protein level (PE 1:
it exists; not that its function was tested), 80% have one name among all matches, 5% a name that says little. 12,031 pass
all three (`new_matches_shortlist.tsv`; the third is a pattern on names, so approximate). In 95% the known protein is
eukaryotic. 25 have a known kingdom other than the match's, several of them beetle proteins like bacterial ones, perhaps
contamination; for about a third of all, the kingdom is not in the species list.

**Names at this distance.** Among Swiss-Prot proteins whose closest other is at 90-95% (413), it has exactly the same name in
83%. Curators name by similarity too, so this is flattering.

The first sweep's 377 identical proteins across kingdoms covered named TrEMBL proteins too, so this sweep does not repeat
that count.

## Novelty: 1,000 random proteins of the shortlist

Looked up in UniProt 2026_04 on 24 December 2026 (`novelty.py`, seed in the file; 95% intervals).

| UniProt already lists | Proteins | |
|---|---:|---:|
| Function (GO function or process, or a comment on function, catalysis or pathway) | 576 | 55-61% |
| Only a family or domain | 145 | 12-17% |
| Nothing useful | 279 | 25-31% |

**This is not new biology.** Of the 279, 274 became public on 4 November 2026 with this release and have no signature of any
kind, though every one of their matches has InterPro domains: not processed yet, rather than unknown. Of the other 726, 721
(99.3%) are already described.

**The matches hold up.** Where both have InterPro entries (717), all share one and 685 have the same set. PANTHER
subfamilies, where both have one: 479 of 508 the same.

**What a match adds.** In 60 of 1,000 (5-8%) UniProt lists a family only, its entries do not spell the name (an automatic
comparison of words), and the known protein has a function; in 31 of these it has experimental evidence.

25,605 of the 80,780 matches have accessions A0ACS or A0ACT; all 274 of these in the sample were empty. The matches of the
first sweep were not sampled.

The names for these 25,605 were sealed on 24 December 2026, when UniProt listed no family or function for any of them:
[blind-test-2026-12-24](blind-test-2026-12-24/README.md) has the rules and the script that scores them.

## Unnamed proteins shared across phyla

24 December 2026. Question: is any protein that no database describes nearly identical in distant organisms? UniRef90
(release 2026_04) already groups proteins from 90% identity, so the planned all-against-all run (`src/bin/dark.rs`, tested on
4.5 million records only) was cancelled. Scripts and the list: `dark/`, in the order below.

| Step | Clusters left |
|---|---:|
| UniRef90 named "Uncharacterized protein", 5 or more members, 80 letters or more | 257,418 |
| Common taxon above phylum; not low complexity | 4,359 |
| No listed member with a name or a signature in any linked database; not only new entries | 1,950 |
| Listed members in UniProt (569 had none and were not examined) and in two or more phyla | 542 |
| Not only a phage and its host | 259 |
| Not ribosomal RNA, a cloning vector or PhiX read as protein | 253 |
| No later member named; two or more species in each of two phyla | 41 |

For the 41, the genes beside up to two members per phylum were read from GenBank (147 genes):

| Verdict | Clusters |
|---|---:|
| On mobile DNA: plasmid, phage or transposon genes next door (22 by rule, 9 by reading) | 31 |
| Contamination or wrong taxonomy, certain or likely | 5 |
| Unclear (contigs under 1 kb) | 1 |
| Leads | 4 |

**No discovery, four leads** (`dark/candidates.tsv`). The best: UniRef90_A0A411WLJ9, 309 letters, in Limnobaculum,
Enterobacter (Pseudomonadota) and Dysgonomonas, Bacteroides (Bacteroidota); in all three genomes read, the next gene is
an N-acetyltransferase. Second: UniRef90_A0LQ22, 461 letters, among restriction enzymes and helicases.

**The four leads, tested** (25 December 2026; Pfam by HMMER, and Foldseek on the AlphaFold models against AlphaFold DB,
PDB and CATH). Pfam finds nothing significant in any of them. By structure, none is new:

| Lead | Closest by structure | Verdict |
|---|---|---|
| A0A411WLJ9, 309 | Catalytic domain of histidine--tRNA ligase (PDB 1kmm, E 1e-13, 80% covered, 10-15% identity); unnamed relatives at 37-68% identity in Bacteroidota | Known fold, unnamed family, function unknown |
| A0LQ22, 461 | Cluster head named HNH endonuclease (83%); 43% of it like transposase and integrase cores (E 1e-3) | Mobile DNA |
| C7NDF7, 104 | Relatives at 26-34%, one named DUF1516 | Known family of unknown function |
| A0A0B5CNG1, 81 | Relative named Immunity protein 43 (25%, E 2e-4) | Probably a known immunity family |

HHpred (PDB, run for leads 1 and 4 only) agrees on lead 1: histidine--tRNA ligase and its relative HisZ at 98.6% probability.
For lead 4 it finds nothing above 95%.

So the search ends with **no new protein**. What is left of lead 1 is a hypothesis: a tRNA-ligase-like protein always beside an
acetyltransferase, moving between phyla. Not tested: whether it keeps the residues that bind histidine and ATP.

**Limits.** The search returns 10 members per cluster, so signatures were checked for at most 10. Phyla of further members
come from their genus. "Mobile" rests on the names of neighbouring genes. No search for distant relatives (HHpred, Foldseek)
was made, so the leads may belong to known families. Clusters under 5 members and the 569 without UniProt records are open.
A literature search found the grouping (UniRef90), dark families and contamination screens all published, but no study of
unnamed clusters across phyla.

## Run

`cargo build --release` needs the worktree of `scale-1b`. Then `planetary truth|run|cluster|score`; see `src/main.rs`.
Data and logs: `~/.cache/fastscan-planetary`. Sequences: `sprot.tsv` from `bench/joinkey/data.sh`.
