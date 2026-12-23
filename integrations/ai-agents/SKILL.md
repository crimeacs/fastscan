---
name: fastscan
description: Finds repeated code in a repository, also with other names and changed lines, and near-duplicate records in datasets. Use after writing or refactoring code to see whether it exists already, and to clean datasets or look for test data in training data.
---

# fastscan

## Repeated code

```sh
fastscan clones . --only path/to/changed_file.py --reporters ai   # does the changed file repeat other code?
fastscan clones packages/new --against packages/core --reporters ai
```

Each line `CLONE 92% a.py:10..40 == b.py:5..35 (31 lines)` names two places that resemble each other. Read both before
you change them. If one has a check or a fix that the other lacks, that may be a bug, so tell the user. Blocks below 50
tokens are not reported; `--min-tokens 30` finds shorter ones.

## Datasets

```sh
fastscan dedup train.jsonl clean.jsonl --column text --threshold 0.8
fastscan dedup eval.jsonl clean-eval.jsonl --against train.jsonl --column prompt --against-column text
```

The first removes near-duplicates and keeps the first of each. The second removes test records that resemble training
records. `--clusters pairs.tsv` lists the pairs, by record number from 0. It compares words, not meanings.
