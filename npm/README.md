# fastscan-clones

Find repeated blocks of code, including copies with renamed variables and small edits.

```sh
npx fastscan-clones ./src
npx fastscan-clones clones --help
npx fastscan-clones dedup records.jsonl --output -
```

The first run downloads the matching [Fastscan release](https://github.com/crimeacs/fastscan/releases),
checks its SHA-256 checksum and caches it in `~/.cache/fastscan-npm`. Requires Node 16+ and
`tar` on macOS or Linux (x64 or arm64) or Windows (x64). Set `FASTSCAN_BINARY` to an
existing executable for offline use. Prefix a directory with `./` if its name matches a command.

Candidate selection can miss matches. See the [guide](https://github.com/crimeacs/fastscan#repeated-code)
for thresholds, SARIF reports and GitHub Actions.
