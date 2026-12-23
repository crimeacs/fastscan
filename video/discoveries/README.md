# The second fastscan film: what it found

`discoveries-film.mp4` is a 2-minute film, 1920 × 1080 at 60 frames a second. The first film explains
the method and ends with what it found; this one begins with what it found and explains the method
afterwards. It uses only tools that macOS, Node and Chrome provide.

```sh
node score.mjs score.wav
node ../render.mjs film frames 60 1920 discoveries/film.html
swiftc -O ../encode.swift -o encode && ./encode frames 60 score.wav discoveries-film.mp4
```

To preview without rendering, open `film.html#play` with `score.wav` beside it.
`node ../render.mjs sheet OUT.png 12,34.5,70 3 discoveries/film.html` draws stills at those seconds,
which is the quick way to check a scene without rendering 7,200 frames.

`facts.json` holds every title, abstract, subject heading and count the film shows. `facts.js` is the
same file as a script tag. The fingerprints and the Mars recording come from `../data.js`, the first
film's data.

## Where the numbers come from

| On screen | Source |
|---|---|
| The gestational diabetes paper, its dermatology abstract and its "Dermatitis, Exfoliative" heading | PMID 38736131, fetched live from NCBI on 23 December 2026. Its abstract is that of PMID 38736130, the next record in the same issue. |
| 507 papers, 528 pairs, 431 identical to the character, 268 with subject headings from the other paper | `verified_census_stats.json` and `whole_pubmed_live_verified_wrong_abstract_errata.tsv` in [the published census](https://gist.github.com/crimeacs/fd9e28beb54977e0046efac8b2983398). I drew 8 pairs from that file at random and fetched them from PubMed: all 8 still showed the other paper's abstract, 3-gram similarity 0.96 to 1.00. |
| The three cards: 38736131, 32674217, 11654201 | Their live titles and abstracts, same fetch. |
| 11 of 13 subject headings, PMID 32674217 | Its live MeSH list against that of PMID 32674214, whose abstract it carries. The eleven in common are shown marked. |
| 29,029,586 papers, 421.36 trillion pairs, 274 seconds | `whole_pubmed_summary.json` from the same run. One machine, no index built in advance. |
| 533,883 Swiss-Prot against 153,646,132 TrEMBL, 76.29 trillion pairs, 21 minutes | `trembl_250m_rescue_summary.json` in [the atlas](https://gist.github.com/crimeacs/706272c41349c4d47a924a2320685335); `wall_seconds` 1274.15. |
| 44,292 rescued, 5,272 in every amino acid | The same file. |
| A7ZR84, "a domain of unknown function", Ribosome assembly factor YggL | `trembl_250m_human_and_clinical_rescues.tsv`. Its stored name is `DUF469 domain-containing protein`; DUF is "domain of unknown function". 108 of 108 amino acids identical to P38521. |
| 377 records whose nearest match is in another kingdom, and the three shown | `trembl_250m_cross_kingdom_contaminants.tsv`, which has 377 rows. |
| 39.6 million windows, 281 trillion pairs, 29 seconds; the family of 65 across 613 days | `fastscan mars`, as in `../README.md`, which gives the three bands that make up the total. |
| Eight patches upstream | Redis 16578, Valkey 6148, LLVM 255678, OpenSSL 34665, Vim 22389, tmux 6058, gunicorn 3863, nng 2461. All open; none merged. |
| 169 bits in common, 21 for a random moment | The real fingerprints of MQS events T0207a and T0903a and of a random window, from `../data.js`. The bits drawn in blue are the ones the two share. |
| 45 billion, 9.5 million, 54 thousand, 3,134; 13.4 ms against 16.36 s; 1,200×; 97% | An instrumented copy of `join::join` on 300,000 windows of the 1.45–3.45 Hz band, `least` 116, `near` 8, as recorded in `../README.md`. The 1,200× compares one measured run against another on the same windows. Two other slices gave 95.3% and 97.4% found, with no false pairs. |
| PMID 40560638, corrected within half an hour, 12 headings still shared | Its live record on 23 December 2026. Its abstract is now its own; 12 of its MeSH headings are still those of PMID 40560637, "Financial Stress" among them. |

Every figure above was either measured or fetched. Nothing in the film is extrapolated, and no speed
is quoted against an estimated baseline.

The quick bangs in the soundtrack are the Mars recordings, 60 to 90 times faster.
