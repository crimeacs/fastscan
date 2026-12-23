# Changes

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
