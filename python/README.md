# fastscan (Python Bindings & 1-Line Drop-In Shims)

Zero-dependency Rust SIMD (`ARM64 NEON` + `x86_64 AVX2`) bindings for million-document fuzzy text deduplication (`OPH-2048`), Type-1/2/3 code clone detection, and billion-pair binary/Tanimoto similarity joins.

## Quickstart & 1-Line Drop-In Replacements

```python
# 1. SemHash drop-in (self-dedup & train-vs-eval cross-dedup):
from fastscan import SemHash
sh = SemHash.from_records(train_records, columns=["prompt", "response"])
clean_train = sh.self_deduplicate(threshold=0.85).selected
clean_eval  = sh.deduplicate(eval_records, threshold=0.85).selected

# 2. datasketch.MinHashLSH drop-in (backed by microsecond stateful FastIndex):
from fastscan.compat.datasketch import MinHash, MinHashLSH

# 3. FPSim2 symmetric Tanimoto CSR matrix & RDKit Taylor-Butina clustering:
import fastscan
csr = fastscan.tanimoto_matrix(uint8_fps_array, threshold=0.80)
clusters = fastscan.butina_cluster(uint8_fps_array, cutoff=0.80)
```

Full documentation and benchmarks: <https://github.com/crimeacs/fastscan>
