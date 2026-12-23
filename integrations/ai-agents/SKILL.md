---
name: fastscan
description: Sub-second Type-1/2/3 & AI-generated code clone detection across monorepos and million-document/sec JSONL dataset deduplication. Use after writing/refactoring code to catch duplicate logic, or when deduplicating/auditing LLM & RAG datasets.
---

# fastscan Skill for Coding & Data Agents

`fastscan` is a zero-dependency SIMD binary (`aarch64` NEON + `x86_64` AVX2) that finds near-duplicate code blocks and fuzzy text/molecular duplicates orders of magnitude faster than `jscpd`, `SourcererCC`, `datasketch`, or `text-dedup`.

## 1. Catching Code Clones & AI Reimplementations (`< 50 ms`)

Run in token-compact `ai` mode so output fits cleanly in context:

```sh
fastscan jscpd . --min-lines 10 --min-tokens 50 --similarity 0.70 --reporters ai
```

Check only a new directory/package against an existing core library (`M x N` cross-check):

```sh
fastscan clones ./packages/new-service --against ./packages/core --reporters ai
```

Emit GitHub Code Scanning SARIF v2.1.0:

```sh
fastscan clones . --reporters sarif > fastscan.sarif
```

## 2. Deduplicating JSONL / LLM / RAG Datasets & Checking Eval Leakage

Deduplicate a JSONL corpus (`~0.6 s` per million documents):

```sh
fastscan dedup --path train.jsonl --output train.clean.jsonl --column text --threshold 0.80
```

Strip eval-set contamination (`M x N` cross-dedup against reference corpus):

```sh
fastscan dedup --path eval.jsonl --against train.clean.jsonl --output eval.decontaminated.jsonl --column prompt --threshold 0.75 --verify
```
