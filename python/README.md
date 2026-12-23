# fastscan for Python

Finds all similar pairs among many texts, code files or binary fingerprints.

```python
import fastscan

# Texts to keep, and the pairs (text, text, similarity) found:
kept, pairs = fastscan.dedup_texts(texts, threshold=0.8)
# Test texts that are not in the training data:
clean, leaks = fastscan.cross_dedup_texts(test_texts, train_texts, threshold=0.8)

# Similar fingerprints, such as those of molecules, from a 2-D uint8 array (needs NumPy):
matrix = fastscan.tanimoto_matrix(fingerprints, threshold=0.8)
clusters = fastscan.butina_cluster(fingerprints, cutoff=0.8)
```

The similarity of texts is the share of common groups of five words. It finds copies and small edits, and not the same
meaning in other words. Similarities are exact, but a few pairs may be missed.

## Instead of other libraries

**datasketch**: `MinHash` and `MinHashLSH` have the main methods, but no `remove` and no storage outside memory.

```python
from fastscan.compat.datasketch import MinHash, MinHashLSH
```

**SemHash**: the class has the same methods, but compares words and uses no language model. Choose the threshold anew.

```python
from fastscan import SemHash

found = SemHash.from_records(records, columns=["prompt", "response"]).self_deduplicate(threshold=0.85)
found.selected, found.filtered
```

More on <https://github.com/crimeacs/fastscan>.
