# Where does the lead over MMseqs2 end? Written before any run (24 Dec 2026)

Data: random proteins of TrEMBL 2026_04 (file on disk), chosen by a hash of the accession, nested: about 1, 4 and 16 million.
Task: clusters at 90%. fastscan: 3 letters, 0.40 on bits, recall 0.98, exact edit distance, then greedy clusters (as in stage 0).
MMseqs2 20 linclust: --min-seq-id 0.9 -c 0.8 --cov-mode 0. 8 threads each. DIAMOND linclust at 90% as a second baseline if time allows.
Measure: cycles and instructions of all steps (not createdb, given apart), memory, temporary bytes.
Truth: 1,000 random queries from the first million against all rows by exact edit distance, no tool under test involved.
Recall: true pairs in one cluster, at 90-95, 95-98, 98-100%.

Rule at 16 million:
- HOLDS: fastscan at least 2 times fewer cycles, and recall at most 2 points lower in every band.
- GONE: as many cycles as MMseqs2, or more; or it cannot run within 200 GB of temporary files and 12 GB of memory.
- Between: the lead shrinks; fix growth before offering anything.
Stop before 16 million if the forecast from 1 and 4 million breaks the disk or memory limit; that counts as GONE for vast as it is.
Known forecast: lead gone near 30 million, 7 times at 0.58 million. Swiss-Prot is not TrEMBL, so this may be off either way.
Repeats: three at 1 million, one or two at 4 million, one at 16 million; the Mac is shared, earlier runs differed by up to 1.5%.

Added before any run, after the literature check: MMseqs2 20 uses Linclust2 by default (new in release 19), so both `--linclust-version 1` and `2` run,
and DIAMOND linclust runs at every size, not only if time allows. The rule is applied against the cheapest of the three whose
recall is at most 2 points below fastscan's in every band; the MMseqs2 numbers alone are given too.
Published growth at 90% (Linclust paper): Linclust N^1.01, UCLUST N^1.62, CD-HIT N^2.75.

Added AFTER the first run at 1 million (vast 974 billion cycles, Linclust2 1,191): the 64-bit sketch hardly filters at 0.40 (508 of 877 million
meetings pass, 0.19 million are candidates). `packed` is a second fastscan join: 64-byte rows, 64 tables, keys of 5 groups taken straight from the
row, rows compared directly, all in memory, a pair listed only by its first table. Same threshold, same check, same clusters.
The rule above is judged for `vast` as it is, and separately for `packed`, which is always named as a change made after seeing data.

Added AFTER all runs above: `banded` is `packed` with an exact banded edit-distance check in place of the full one. It may only change cycles:
its cluster files must be byte-identical to those of `packed` at every size, otherwise it is dropped.
