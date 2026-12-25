# Are the new protein matches news? Written before any lookup (24 Dec 2026)

Sample: 300 random rows (seed 7) of the 12,031 in ../new_matches_shortlist.tsv: unnamed TrEMBL proteins whose match only the new setting found.
For each, from UniProt's public service (current release):
1. SAME CLUSTER: UniRef90 already puts the unnamed protein and its named match in one cluster (so UniProt already links them).
2. FAMILY: the entry already carries a family or domain signature (InterPro, Pfam, PANTHER, CDD, SMART, PROSITE, SUPFAM, Gene3D, NCBIfam, HAMAP, PIRSF, PRINTS, SFLD).
3. GO: the entry already carries a Gene Ontology term.
4. NOTHING: none of these three.
Rule: NOTHING in 50% or more, a real gap, go on. Under 20%, stop calling these findings. Between, only the NOTHING part is worth a look.
A signature says the family, not the exact name; so I also report how many are in the same cluster, which is the direct test.
