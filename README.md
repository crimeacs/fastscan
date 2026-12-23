# fastscan

[![Crates.io](https://img.shields.io/crates/v/fastscan-cli.svg)](https://crates.io/crates/fastscan-cli)
[![PyPI](https://img.shields.io/pypi/v/fastscan.svg)](https://pypi.org/project/fastscan/)
[![npm](https://img.shields.io/npm/v/fastscan-clones.svg)](https://www.npmjs.com/package/fastscan-clones)
[![Release](https://img.shields.io/github/v/release/crimeacs/fastscan)](https://github.com/crimeacs/fastscan/releases/tag/v0.2.0)
[![CI](https://github.com/crimeacs/fastscan/actions/workflows/test.yml/badge.svg)](https://github.com/crimeacs/fastscan/actions/workflows/test.yml)

**Finds every near-duplicate across millions of lines of code, documents, molecules, or recordings—in milliseconds.**

`fastscan` is a zero-dependency Rust engine (`ARM64 NEON` + `x86_64 AVX2`) that turns code blocks, text documents, vector embeddings, molecules, and continuous signals into sparse 2,048-bit (`256-byte`) fingerprints and finds all similar pairs without comparing them all.

Measured on an Apple Silicon laptop (8 threads, 100% verified pairs):

| Task | Scale | Candidate pairs | Time | Recall | vs. Standard Tool |
|---|---:|---:|---:|---:|---|
| **Monorepo code clones** (Type-1/2 + **Type-3 AI edits**) | 1.6M LOC (`100k` blocks) | 5.0 billion | **0.026 s** | 99%+ T1/2, ~80–98% T3 | **178× faster** than C++20 `SourcererCC`; catches Type-3 edits `jscpd` misses (`0%`) |
| **LLM / RAG JSONL fuzzy deduplication** | 1,000,000 docs (`856 MB`) | 500 billion | **0.60 s** | 99.3% | **100×–500× faster** & **15× less RAM** than Python `datasketch` / `text-dedup` |
| **Semantic embedding dedup** (`384-d` float32) | 300,000 vectors | 45 billion | **0.73 s** | 99.7% | **45× faster** than Apple AMX `SGEMM`; **~20× faster** than HNSW build+query |
| **Earthquakes, 1 channel** (`21 hours @ 20 Hz`) | 75 thousand windows | 2.8 billion | **0.05 s** | 99.4% | **163× fewer cycles** than Stanford `FAST`; **1,553× faster** than `STOMP` Matrix Profile |
| **Earthquakes, 9 channels** | 673 thousand windows | 227 billion | **0.30 s** | 99.7% | **179× fewer cycles** than exact SIMD all-pairs |
| **Blue whale song, 1 day** | 86 thousand windows | 3.7 billion | **0.20 s** | 99.99% | Zero templates or training required |
| **Molecules, all of ChEMBL 37** ($T \ge 0.80$) | 2.9 million compounds | 4.2 trillion | **16.0 s** | 99.9% | **500×–1,700× faster** than `chemfp` / `FPSim2` CPU symmetric matrices |

---

## Install in One Line

```sh
# macOS & Linux static binary:
curl -fsSL https://raw.githubusercontent.com/crimeacs/fastscan/main/install.sh | sh

# Rust / Cargo (live on crates.io, zero crate dependencies, compiles in ~12s):
cargo install --locked fastscan-cli
# Or build directly from Git:
cargo install --git https://github.com/crimeacs/fastscan --locked fastscan

# Python 3.9–3.14+ (zero-copy PyO3 abi3 wheels on PyPI):
pip install fastscan

# Node / TypeScript monorepos (live on npm, no install required):
npx fastscan-clones ./src
```

---

## 1. Catch Code Clones & AI-Reimplemented Logic (`jscpd` Drop-In)

AI coding assistants frequently reimplement 30–80 line helpers across packages with renamed variables and inserted guard clauses (**Type-3 near-miss clones**), shattering exact rolling-hash tools like `jscpd`. `fastscan` uses grammar-free structural lexing + 1-pass `OPH-2048` + 2-D region growing across 25+ languages (`.rs`, `.ts`, `.tsx`, `.js`, `.py`, `.go`, `.c`, `.cpp`, `.java`, `.kt`, `.swift`, `.cs`, `.rb`, `.php`, `.zig`, `.sql`):

```sh
# Scan an entire repository in milliseconds:
fastscan clones .

# Drop-in replacement for jscpd (supports --min-lines, --min-tokens, --ignore, --threshold CI gate, SARIF & AI output):
fastscan jscpd ./src --min-lines 10 --min-tokens 50 --threshold 5 --reporters console,sarif,ai

# PR / cross-package check (only checks new service against shared core in <10 ms):
fastscan clones ./packages/checkout --against ./packages/core --reporters ai
```

### Real-World Open-Source Repository Scans (Cold Disk-to-Report, `--min-lines 15 --min-tokens 65 -s 0.75`)

| Repository | Files Scanned | Lines of Code | Sliding Windows (`N×N/2` Pairs) | Total Wall Time | Clones Found |
|---|---:|---:|---:|---:|---:|
| **`redis/redis`** (C) | 1,016 | 444,191 | 132,357 (`8.8B`) | **99 ms** | 202 (`2.79%`) |
| **`git/git`** (C / Shell) | 2,333 | 820,647 | 206,529 (`21.3B`) | **244 ms** | 401 (`3.94%`) |
| **`astral-sh/ruff`** (Rust / Python) | 3,913 | 956,814 | 264,975 (`35.1B`) | **279 ms** | 840 (`5.66%`) |
| **`microsoft/TypeScript`** (`typescript-go`) | 5,359 | 1,214,888 | 185,223 (`17.2B`) | **685 ms** | 4,661 (`7.17%`) |
| **`python/cpython`** (C / Python) | 3,193 | 1,848,529 | 532,020 (`141.5B`) | **4.08 s** | 916 (`6.06%`) |

### GitHub Action + Code Scanning SARIF (2 lines)
```yaml
- uses: crimeacs/fastscan@main
  with:
    path: ./src
    threshold: "5"
- uses: github/codeql-action/upload-sarif@v3
  with:
    sarif_file: fastscan-clones.sarif
```

### Claude Code / Cursor Hook & `pre-commit`
- **Claude Code / Cursor:** Copy [`integrations/ai-agents/claude-code-settings.json`](integrations/ai-agents/claude-code-settings.json) or [`integrations/ai-agents/cursor-no-clones.mdc`](integrations/ai-agents/cursor-no-clones.mdc) so your coding agent checks `fastscan jscpd . --reporters ai` in ~20 ms after edits.
- **`pre-commit`:** Point `.pre-commit-config.yaml` directly at `https://github.com/crimeacs/fastscan` (`id: fastscan-clones`).

---

## 2. Deduplicate Million-Row JSONL Datasets & Audit Eval Leakage (`text-dedup` Drop-In)

```sh
# Self-deduplicate a JSONL corpus (1M docs / 500B pairs in ~0.6s, ~244 MB index RAM):
fastscan dedup --path train.jsonl --output train.clean.jsonl --column text --threshold 0.80

# Strip train-vs-eval benchmark contamination (M x N cross-join + exact shingle verification):
fastscan dedup --path eval.jsonl --against train.clean.jsonl --output eval.clean.jsonl --column prompt --threshold 0.75 --verify
```

### Python 1-Line Drop-In Shims (`SemHash`, `datasketch`, `FPSim2` / `RDKit` Butina)

Install directly from PyPI (`pip install fastscan` or `uv pip install fastscan`):

```python
# 1. Drop-in for SemHash (self-dedup & train-vs-eval cross-dedup):
from fastscan import SemHash
sh = SemHash.from_records(train_records, columns=["prompt", "response"])
clean_train = sh.self_deduplicate(threshold=0.85).selected
clean_eval  = sh.deduplicate(eval_records, threshold=0.85).selected

# 2. Drop-in for datasketch.MinHashLSH (backed by microsecond stateful FastIndex):
from fastscan.compat.datasketch import MinHash, MinHashLSH

# 3. Drop-in for FPSim2 symmetric Tanimoto CSR matrix & million-molecule RDKit Taylor-Butina clustering:
import fastscan
csr = fastscan.tanimoto_matrix(uint8_fps_array, threshold=0.80)   # accepts 512, 1024, or 2048-bit arrays
clusters = fastscan.butina_cluster(uint8_fps_array, cutoff=0.80)
```

---

## 3. Scientific Waveforms & Cheminformatics CLI

Try it on 21 hours of continuous ground motion recorded near the 1999 Hector Mine earthquake in California:

```sh
cargo build --release
curl -LO https://raw.githubusercontent.com/stanford-futuredata/FAST/master/data/waveformsCDY/Deci5.Pick.19991015130000.CI.CDY.EHZ.sac
target/release/fastscan fingerprint Deci5.Pick.19991015130000.CI.CDY.EHZ.sac cdy.fp 20 0 10 6 0.2 32 5 200 32 8
target/release/fastscan pairs cdy.fp cdy-pairs 115 5 8
```

- **`fastscan pairs IN.fp OUT_PREFIX LEAST NEAR THREADS`** finds all time-ordered pairs sharing at least `LEAST` set bits (`i + NEAR <= j`), writing Stanford FAST's binary pair format.
- **`fastscan alike IN.fps OUT.tsv SIMILARITY THREADS`** finds all unordered Tanimoto/Jaccard pairs in a [chemfp FPS](https://chemfp.com/fps_format/) file (`512`, `1024`, `2048`, or `4096`-bit fingerprints).
- **`fastscan search IN.fp OUT_PREFIX BITS TABLES HASHES VOTES NEAR SEED THREADS [LEAST]`** runs FAST's classic vote-counting LSH method.

From Rust:
- `fastscan::join::join(&bytes, least, near, threads)` $\rightarrow$ `Vec<(u32, u32, u32)>`
- `fastscan::alike::alike(&bytes, similarity, threads)` $\rightarrow$ `Vec<(u32, u32, f32)>`
- `fastscan::alike::cross(&queries, &corpus, similarity, threads)` $\rightarrow$ `Vec<(u32, u32, f32)>` (`M × N` bipartite join)
- `fastscan::alike::Index` $\rightarrow$ stateful microsecond `.insert(&row)` and `.query(&row, similarity)`

---

## Compared With Other Tools

### Code Clone Detection (`1.6M` LOC, `100,001` windows = `5.0 billion` pairs, 8 threads on Apple M5 Max)

| Tool / Algorithm | Wall Time | CPU Cycles | Type-1/2 Recall | Type-3 (AI-Mutated) Recall |
|---|---:|---:|---:|---:|
| **`fastscan clones` (`OPH-2048` + `join`)** | **25.5 ms** | **0.75 Gcyc** | **100.0%** | **78%–98%** |
| `jscpd`-style Rabin-Karp rolling hash (`k=20`, C++20) | 94.0 ms | 0.40 Gcyc | 100.0% | **0.0%** (blind to middle edits) |
| `SourcererCC` (`PPJoin` token-set join, MT C++20) | 4,534.5 ms | 19.76 Gcyc | 100.0% | 99.5% |

### LLM Text Dataset Fuzzy Deduplication (`1,000,000` docs = `500 billion` pairs, $J \ge 0.80$)

| Tool / Algorithm | In-Memory Time | CPU Cycles | Index RAM | Boilerplate Decoy False-Merge Rate ($J \approx 0.48$) |
|---|---:|---:|---:|---:|
| **`fastscan dedup` (`OPH-2048` + `alike`)** | **0.60 s** | **15.3 Gcyc** | **244 MB** | **3.4%** (`0.0%` with `--verify`) |
| Multi-Threaded C++20 `128-Perm MinHash + 25×5 LSH` (unverified) | 2.95 s | 63.7 Gcyc | 511+ MB | **57.5%** (single-band collision snowballing) |
| Python `text-dedup` / `datasketch` (`128` perms) | ~60–300 s | — | 4–12 GB | ~20%–57% unless post-verified |

### Continuous Waveforms (`75k` fingerprints, $J \ge 0.40$) & Molecules (`300k` ChEMBL, $T \ge 0.80$)

| Task & Tool | CPU Cycles (billions) | Similar Pairs Found |
|---|---:|---:|
| **Waveforms:** **`fastscan pairs`** | **0.6** (M1 Pro) / **1.3** (M5 Max) | **99.4% – 99.9%** |
| **Waveforms:** [FAISS](https://github.com/facebookresearch/faiss) Binary IVF | 20 | 99.5% (emits each pair twice) |
| **Waveforms:** [FAST](https://github.com/stanford-futuredata/FAST) (`100` tables, `2` votes) | 98 | 90% (4 in 5 unverified pairs below 0.4) |
| **Waveforms:** [PPJoin](https://ssjoin.dbresearch.uni-salzburg.at/) exact set join | ~450 (MT C++20) – 2,400 (1T) | 100% |
| **Waveforms (raw 21h 20Hz):** `STOMP` exact Matrix Profile (MT C++20) | 7,151 (`402 s` vs `0.26 s` `fastscan`) | Exact Euclidean 1-NN |
| **Molecules (`300k`):** **`fastscan alike`** | **1.2** (M5 Max) / **3.3** (M1 Pro) | **99.2% – 99.98%** |
| **Molecules (`300k`):** Multi-Threaded C++20 `PPJoin` (Zipf Morgan) | 51 | 100% |
| **Molecules (`300k`):** Swamidass-Baldi SIMD exact (`chemfp` core) | 380 – 404 | 100% |
| **Molecules (`300k`):** [FPSim2](https://github.com/chembl/FPSim2) `symmetric_distance_matrix` | 830 | 100% |

---

## When *Not* to Use `fastscan` (Know Before You Use It)

- **Single-query lookups against a pre-built static index ($Q < 350$):** If you only query 1 molecule or 1 vector against 300k already-indexed rows, use `fastscan::alike::Index` (`~5 µs/query`), `FPSim2`, or `USearch` HNSW rather than a full $N \times N$ batch self-join.
- **Known small waveform catalogs ($K < 500$ known templates):** When seismic or audio templates are already known, FFT matched filtering (`vDSP` / `FMF`) is faster below ~500 templates and achieves lower single-event phase SNR.
- **Hyper-dense non-consecutive cliques ($> 0.85\%$ of *all* $\binom{N}{2}$ pairs match):** When >30 million non-consecutive pairs match inside an 86k recording, bucket cliques allocate several GB of duplicate seeds; raise the similarity threshold or use `fastscan search` with verification.
- **`pairs` requires sequential/time order:** It grows matches along neighboring windows. For unordered rows, always use `alike` or `dedup`.

---

## How It Works & Reproducing Our Numbers

1. **Encode (`OPH-2048` / `Haar-2048` / `Fly-LSH`):** Maps inputs into 2,048 bits with ~50–200 set bits.
2. **Selective Multi-Lane Hashing:** Joins 5 short rank lanes (or 3 lanes below $J = 0.48$) and keeps only buckets where rank sums are small ($< 31$), concentrating collisions among genuinely high-Jaccard pairs.
3. **Two-Round Narrowing (`pairs`) & Low-Popcount Partitioning (`alike`):** Avoids probing full table budgets on isolated noise rows while giving sparse rows dedicated wider lanes.
4. **512-bit XOR-Fold Sifting & 8×8 Tiled Growing:** Rejects candidates in 1 cycle/pair via rotated 512-bit XOR summaries, grows temporal/code chains across `8×8` bitmask tiles, and verifies every returned pair on full 2,048-bit fingerprints (`ARM64 NEON` + `x86_64 AVX2`).

```sh
eval/data.sh       # downloads 54 MB of public SCSN waveforms & computes exact ground truth
eval/judge.sh .    # verifies cycle count, 100% precision, and >=99% recall across 6 sets
cargo test --release
```

## Credits & License

The seismic fingerprinting method builds on Stanford FAST: Yoon et al., [*Science Advances* 2015](https://doi.org/10.1126/sciadv.1501057), and Rong et al., [*PVLDB* 2018](https://arxiv.org/abs/1803.09835). Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
