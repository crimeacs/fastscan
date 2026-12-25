# Are the new protein matches news? Mostly not (24 Dec 2026)

300 random rows (seed 7) of the 12,031 shortlist, looked up in UniProt 2026_04. Rule in PLAN.md. Page: brief/index.html.

- Same UniRef90 cluster as the named match 145 (48%); family or domain signature 213 (71%); GO term 186 (62%); none of the three 64 (21%, 95% interval 17-26%).
- By the rule: between 20% and 50%, so only the 64 were worth a look.
- Added after seeing that: all 64 were first public in 2026-11 (64 of the 84 from that release; 0 of the 216 older ones). 47 of the 64 are in a cluster with a telling name (a pattern on names, approximate); 17 are not.
- That UniProt will annotate the new ones later is an inference. The sample says nothing about the 80,780 as a whole.
- Next proposed: fastscan against MMseqs2 linclust at 1, 4, 16 million TrEMBL proteins. Crossover near 30 million is extrapolated: 61*2^n + 70*3.1^n = 897*2^n billion cycles, n doublings from 576,073, assuming linclust is linear.

Run: lookup.py, then after.py.

A parallel session did the same on 1,000 (../novelty.py, ../RESULTS.md) and agrees: 721 described, 274 of the 279 others from the 2026-11 release.
