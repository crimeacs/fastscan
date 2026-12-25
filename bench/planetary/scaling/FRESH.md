# Confirming the repaired search on fresh proteins. Written before the sample was searched (24 Dec 2026)

Data: about 16 million TrEMBL 2026_04 proteins from the next range of the accession hash, so none is in the first sample.
Tool: `fastscan proteins`, the command on branch scale-1b, not the test program. Its settings are fixed as they were (3 letters, 74 of 128 groups,
64 tables of 5 groups, exact check at 90%). Whatever changes after the first run on this sample is named.
Rivals as before: DIAMOND linclust, MMseqs2 with --linclust-version 1 and 2, 8 threads, 10 GB. One run each.
Counting: fastscan's cycles include reading FASTA and writing names; the rivals' createdb/makedb is counted apart, in their favour.
Truth: 1,000 new random queries against all rows by exact edit distance.
CONFIRMED if both hold: at least 4 times fewer cycles than the cheapest rival and at least 12 times fewer than Linclust 2 (seen: 5.6 and 17.6);
and pair recall over all bands no more than 2 points below Linclust 2 (seen: 1.5 above). Otherwise the claim is changed to what this run shows.
