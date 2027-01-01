# fastscan for Python

Finds similar pairs among many texts, code files or binary fingerprints.

## Exact binary Tanimoto search

```sh
python -m pip install "fastscan[rdkit]"
```

```python
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
import fastscan

generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
molecules = [Chem.MolFromSmiles(s) for s in ["CCO", "CCN", "OCC"]]
fps = [generator.GetFingerprint(mol) for mol in molecules]
pairs = fastscan.exact_pairs(fps, threads=6)
print(pairs.tolist())  # [[0, 2]]
```

Already have fingerprints? Install `fastscan[exact]` and pass packed bytes or a NumPy
`uint8` matrix of shape `(N, 256)`. The result is a read-only `uint32` array of shape
`(matches, 2)`.

The threshold is fixed at 0.8, inclusive. Empty rows never match. The output contains each
unordered pair of original zero-based row indices once in ascending order, without self-pairs.
Results are materialized in memory and can be quadratic. The maximum input size is 8,388,607 rows.

### Exact Butina clustering

From a source checkout, run `python -m pip install "./python[rdkit]"` in the repository root.
The 0.8.0 PyPI wheel predates this function. Using the fingerprints above, run

```python
clusters = fastscan.exact_butina(fps, threads=6)
print(clusters)  # ((2, 0), (1,))
```

Each tuple starts with the center, followed by the original row IDs of its unassigned
neighbors. This matches RDKit Butina with distance 0.2 and `reordering=False`.
Equal degrees favor the higher row ID. Empty rows form singletons.
The same inputs as `exact_pairs` work here. Memory scales with rows and matching
pairs, so dense neighborhoods can still be expensive.
The older `butina_cluster` supports other cutoffs and uses approximate search.

### Other similarity searches

```python
import numpy as np
import fastscan

rows = np.zeros((3, 256), dtype=np.uint8)
rows[:, 0] = [31, 0, 15]
assert fastscan.exact_pairs(rows).tolist() == [[0, 2]]
```

## Approximate search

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
