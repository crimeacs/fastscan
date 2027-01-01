# Changes

## Unreleased

- Python adds `exact_butina` for sparse, RDKit-ordered clustering at binary Tanimoto ≥ 0.8 on 2,048-bit fingerprints.

## 0.8.0 (2027-01-01)

- New `fastscan exact IN.fps OUT.tsv`, Rust `fastscan::exact::pairs` and Python
  `fastscan.exact_pairs` share one engine for all nonempty 2,048-bit pairs at binary
  Tanimoto ≥ 0.8. Existing approximate interfaces keep their behavior.
- Install `fastscan[exact]` for NumPy or `fastscan[rdkit]` for direct RDKit bit vectors.
- [Reproduce the full ChEMBL benchmark](bench/exact80/README.md) from the public EBI archive,
  with independent checks, randomized trials and an archived partition comparison.

## 0.7.0 (2027-01-01)

The default deduplication rule changed. Use `--chain` to reproduce 0.6.0 grouping.
Rust users constructing `DedupConfig` can use `..Default::default()` for the new fields.

### Added

- [`fastscan music`](docs/music.md) identifies a clip against a local folder. Build with `--features music`
  for the file matcher and loopback browser interface. The GitHub binary workflow enables this feature.

- `fastscan dedup` takes files larger than memory: from a gigabyte on, a file is mapped and not read, and 256 bytes are
  kept per record.
- From a million records on, `dedup` searches for groups and not for all pairs. Two records that are in one group
  already are not compared again, so a group of thousands of near copies no longer has millions of pairs. On 12.7
  million web pages the search took 288 billion cycles instead of 2,075 billion and no temporary files instead of over
  200 GB, with the same groups. With `--clusters`, which lists every pair, it searches for pairs as before.
- `dedup --groups FILE` lists each removed record with the record that stays in its place.
- `dedup --numbers-alike` counts every number as the same word, as datatrove does for FineWeb.
- In the library: `vast::vast_groups` and `vast::Links`, `encode::text_shingles_with`, and the fields `groups_path`,
  `groups_from` and `numbers_alike` of `dedup::DedupConfig`.
- `alike`, `vast`, `pairs` and `dedup` print how many pairs were possible, how many comparisons of summaries they made
  (`compared`) and how many of all bits (`checked`). In the library, `alike_into` and `cross_into` return these as
  `seeds::Counts`, and `join_counted`, `alike_wide_counted` and `alike_file_counted` are new.
- [Which part of all pairs is compared](docs/benchmarks.md#which-part-of-all-pairs-is-compared), measured on three
  collections, and [what is new here, and what is not](docs/prior-art.md).
- The exact comparison in `bench/` runs on any processor, not only on ARM, and the benchmarks build without macOS.

### Changed

- `dedup` removes a record only if it resembles an earlier record that stays. Until now it removed every record that a
  chain of similar pairs linked to an earlier one, also when the two ends of the chain were not similar. On 59,075 web
  pages at 0.75, 484 of the 2,896 removed pages had no page left at 0.75 or more; now 2 of 2,746 have none, for the same
  work. `--chain` gives the old rule. `dedup::dedup_texts` follows the new rule, and `DedupConfig` has the
  field `chain`.
- `fastscan alike` and `alike::alike` compare all pairs where their first 8 tables show that this costs less than the
  other tables, and then miss none. This is so at low limits, and for rows that all have much in common, such as signs of
  embeddings. 125,000 proteins at a bit similarity of 0.143 take 233 billion cycles, from 557, and 30,000 rows of signs
  at 0.5 take 25, from 282. Elsewhere the pairs are the same, for up to about 1% more instructions. `alike::cross` and
  `vast` do not do this.

- The README called all possible pairs "compared". It now gives the possible pairs and the comparisons made.

### Fixed

- The npm launcher now forwards `vast`, `mars`, `mars-density`, `quant`, `quant-live` and
  `coinbase-paper` to the CLI. Prefix a folder name with `./` if it matches a command.

- `fastscan dedup --against` compared the records within each file too, and then threw those pairs away. It now compares
  only records of different files. 200,000 training records against 30,106 benchmark questions at a similarity of 0.5
  take 24 s of processor time, from 90 s, and at the usual 0.8 2.7 s, from 3.4 s. The pairs are the same.

## 0.6.0 (2026-12-26)

### Changed

- `fastscan discover`, `studio` and `fingerprint` cut recordings at uneven gaps instead of at equal ones, so that two
  copies of a signal line up whatever the time between them. The number of fingerprints is about the same. For repeating
  earthquakes at two stations, 94% of the known pairs reach a similarity of 0.65, from 49%, and for sounds planted in
  wind and rain 34 to 73%, from 10 to 25% (`docs/benchmarks.md`).
- `fastscan fingerprint` also writes `OUT.fp.starts`, with the start of each fingerprint in seconds. Programs that
  multiply the number of a fingerprint by the step must read it, or ask for equal gaps with `--even`, which gives the
  same bytes as before.
- `fastscan mars` keeps equal gaps, as its results are in the paper.
- In the library, `fingerprint::Params` has `starts` instead of `step`, and `discover::Lens` has the new field `even`
  and no longer `dt_sec`. The module `starts` has the pattern.

## 0.5.0 (2026-12-25)

### Added

- `fastscan vast` and `vast::vast_file` find all similar pairs among billions of rows in a file, and `vast::vast` does so
  in memory. Keys get longer as the rows get more, so the work per row hardly grows. A billion rows took 212 s and 2.6 GB
  of memory on an Apple M5 Max, with 174 GB of temporary files. `bench/scale` has the program that measured this.
- `fastscan proteins` and `proteins::cluster` put the proteins of a FASTA file in clusters with at least 90% identity. Every
  member is compared letter by letter with its representative.
- `fastscan alike --early-stop`, `alike::alike_early` and `alike_bytes(early_stop=True)` in Python stop once about 99.9%
  of the pairs are found, by an estimate from two sets of tables that agree. 576,073 proteins at a similarity of 0.7 take
  3.3 billion cycles, from 8.0, and keep 99.95% of the pairs. 600,000 molecules at 0.8 take 7.9, from 11.1, and keep
  99.96%. With few pairs it does not stop early. The missing pairs are mostly close to the limit.
- `fastscan discover` finds the repeating moments in one SAC or WAV recording, and their stacks. `fastscan studio` shows
  them in a browser.
- `fastscan mars` searches the recordings of the whole NASA InSight mission, 2019 to 2022, and `fastscan mars-density`
  measures how closely the families it finds repeat.
- `fastscan quant`, `quant-live` and `coinbase-paper` look for repeating moments in market prices. They are experiments and
  trade on paper only. If `COINBASE_API_KEY` is set, or is in a `.env` file, `coinbase-paper` uses it to sign in to Coinbase.
- The library has the modules `atlas`, `discover`, `mars`, `mseed`, `quant` and `studio`.

### Changed

- `alike` takes the largest row into account in its first filter. Where rows have equal numbers of ones, as codes of vectors
  do, this rejects most candidates earlier: 172,032 rows of neuron weights at 0.4 take 3.4 billion cycles, from 6.0, and
  151,669 token embeddings 27.6, from 33.9. The pairs were the same on all seven datasets tried.
- The package on crates.io no longer contains the draft paper, which had made it too large.
- The macOS tests have their own workflow, and are tried again when GitHub has no machine for them.

### Fixed

- `fastscan dedup --against` compared the records within each file too, and then threw those pairs away. It now compares
  only records of different files. 200,000 training records against 30,106 benchmark questions at a similarity of 0.5
  take 24 s of processor time, from 90 s, and at the usual 0.8 2.7 s, from 3.4 s. The pairs are the same.
- npm: `npx fastscan-clones pmdm-lint` ran `clones` in 0.4.0. Version 0.4.1, which was for npm only, had this fix first.

## 0.4.0 (2026-12-23)

### Added

- `fastscan pmdm-lint` (and Python `fastscan.lint_pmdm_xml`), a pre-deposit XML linter for publisher JATS (`<article>`)
  and NLM PubMed (`<PubmedArticle>`) bundles (`.xml` and `.xml.gz`) that catches carried-over or swapped
  `<AbstractText>` blocks, recurring series boilerplate in abstracts, and unflagged duplicate publications.
- `alike::alike_into` and `alike::cross_into` streaming callbacks, avoiding multi-gigabyte output vectors on
  billion- and trillion-pair runs, and `alike::alike_file` (plus Python `fastscan.alike_file` and `fastscan.cross_bytes`)
  for bounded-RAM out-of-core tiled `mmap` scans scaling past `u32::MAX` (`u64` row indices; verified across all
  29,029,586 PubMed abstracts / 421.36 trillion pairs).

### Changed

- **5.13x lower peak RAM (`396 B/row -> 77 B/row`)** in `alike`, `cross`, and `join`: 5-bit `PackedLane` rank storage,
  active-row-only rank transposition (`seeds::ranks_indexed`), zero-copy virtual concatenation in `cross` (saving
  `256 * (M + N)` bytes), direct bucket scatter without an intermediate `kept` buffer, and wave-by-wave seed
  compaction.
- GitHub Actions `test` and `release` workflows consolidate all Darwin builds (`aarch64` + `x86_64` binaries and
  `universal2` Python wheels, plus source `sdist`) onto a single `macos-latest` runner with a 60-minute queue window
  so CI and releases no longer time out or starve under concurrent hosted macOS runner caps.

## 0.3.0 (2026-12-23)

### Fixed

- **npm: `npx fastscan-clones` started itself without end** unless the program was cached. The script looked for
  `fastscan` on the PATH, where npm puts the script itself. Version 0.2.0 has this fault.
- **`dedup` dropped the rest of a file after a line that is not UTF-8.** Records now keep their bytes.
- `dedup` compared a key of a nested object, or text that looks like a key, if it came before the column. It compared whole
  lines if the column was missing, and now says so instead. It reads characters above U+FFFF in escapes.
- `alike::cross`, and with it `--against`, missed many pairs of rows with few bits: 13 of 36 in a test with 500,000 rows.
- `clones` missed 12% of the exact copies with 100 tokens or more, and now none in the same test. Copies are found
  wherever they start, and the lines reported are those that repeat. See [benchmarks](docs/benchmarks.md).
- `clones` took `//` in Python, and `/*` in shell patterns such as `build/*`, for the start of a comment. It now knows raw strings,
  nested comments and long strings.
- `clones` ignored patterns with `*` in `.gitignore`, and `.gitignore` files in other folders than the one given. It followed links.
- Tanimoto similarities of fingerprints with more than 2,048 bits were those of the folded fingerprints.
- Python: `MinHash` split and changed items with spaces, capitals or signs, and needed Python 3.10.
- The program no longer ends with a crash report on wrong arguments, missing files or a closed pipe.

### Changed

- `dedup` compares the texts of all pairs before it removes records, as with `--verify` before. `--estimate` turns this off.
- Unknown options are errors. Before, they were skipped, and their values were taken for paths.
- `clones` is up to 5 times faster on large repositories with generated or repetitive files.
- The pre-commit hook fails above 5% of repeated lines. Before, it never failed.
- Rust: `dedup::run_dedup` returns a `Result`, and `dedup::extract_jsonl_field` an `Option`.
- Python: `dedup_texts` and `SemHash` compare texts by default.
- The installer, the npm package and the GitHub Action check the checksum of what they download. The action no longer runs
  its inputs as part of a script.

### Added

- `fastscan hook`, which tells coding agents when an edit repeats existing code.
- `clones --only FILE`, `dedup --against-column NAME`, `dedup --output -`, and `--help` for each command.
- JSON reports have the fields of `jscpd` reports.
- `alike::alike_wide` for rows of any width, `dedup::cross_dedup_texts`, and the modules `json` and `ignore`.
- `eval/clones.py`, which measures how many copies of code are found.
