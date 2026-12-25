# Blind test: names for proteins that UniProt has not analysed yet

Sealed on 24 December 2026, before the answers exist.

**The entries.** 25,605 proteins of TrEMBL without a useful name, all public since 4 November 2026 (release 2026_04). On the
day of sealing, each was looked up: none had an entry in InterPro, Pfam, PANTHER or GO.

**The predictions.** `predictions.tsv`: for each, the closest named protein of Swiss-Prot by whole-sequence identity (90% or
more), found by the fastscan sweep in `../RESULTS.md`, with the InterPro and PANTHER entries this protein had on that day.
All matches with these accessions (A0ACS, A0ACT) are included, not only the shortlist.

**Scoring, fixed now.** `python3 -I score.py`, once a later UniProt release has filled in at least 1,000 of the entries.

- **Main:** of the entries that then have InterPro entries, the share with at least one in common with the prediction.
  Forecast 98% or more. **Below 95% the test has failed.**
- **Chance:** the same with the predictions dealt out at random. Rehearsal: 7%.
- **Second:** the same set of InterPro entries (forecast 93% or more) and the same PANTHER subfamily (about 90%).
- Entries that UniProt has removed are counted and left out.

**Rehearsal** on 2,000 random older matches from the same sweep, already analysed by UniProt: main 1,989 of 1,989, same set
95.9%, subfamily 89.9%. So a pass is expected; the test shows that it also holds for entries nobody had analysed.

**Limits.** This tests the family, not the exact name: UniProt rarely replaces "Uncharacterized protein" (1,832 of the 2,000 in
the rehearsal still have it). InterPro works from the sequence too, so agreement is not proof in the laboratory.

**Seal.** `shasum -a 256 -c SHA256SUMS`. A checksum on one computer shows that files did not change, but not to others when they
were made. For that, the checksum must be placed somewhere public with a date.
