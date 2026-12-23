"""fastscan: Sub-second text deduplication, code clone detection & billion-pair binary similarity joins.

Includes 1-line drop-in compatibility shims for:
- SemHash (`from fastscan import SemHash`)
- datasketch (`from fastscan.compat.datasketch import MinHash, MinHashLSH`)
- FPSim2 / RDKit Taylor-Butina (`fastscan.tanimoto_matrix`, `fastscan.butina_cluster`)
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from ._fastscan import (
    FastIndex,
    alike_bytes,
    cross_dedup_texts,
    dedup_texts,
    join_bytes,
    oph_sketch,
    scan_code_clones,
)


@dataclass
class DeduplicationResult:
    """Drop-in result object matching MinishLab SemHash's `DeduplicationResult`."""
    selected: List[Any]
    filtered: List[Any]
    duplicate_pairs: List[Tuple[int, int, float]]


class SemHash:
    """1-line drop-in replacement for `semhash.SemHash` powered by `OPH-2048` + `fastscan::alike`."""

    def __init__(self, records: Sequence[Any], texts: List[str], columns: Optional[Sequence[str]] = None, ngram: int = 5):
        self._records = list(records)
        self._texts = texts
        self._columns = list(columns) if columns else None
        self._ngram = ngram

    @classmethod
    def _extract_texts(cls, records: Sequence[Any], columns: Optional[Sequence[str]]) -> List[str]:
        if not records:
            return []
        if isinstance(records[0], str):
            return [str(r) for r in records]
        if columns:
            return [" ".join(str(r.get(c, "")) for c in columns) for r in records]
        if isinstance(records[0], dict):
            return [" ".join(str(v) for v in r.values()) for r in records]
        return [str(r) for r in records]

    @classmethod
    def from_records(
        cls,
        records: Sequence[Any],
        columns: Optional[Sequence[str]] = None,
        model: Any = None,
        ngram: int = 5,
        **_: Any,
    ) -> "SemHash":
        texts = cls._extract_texts(records, columns)
        return cls(records=records, texts=texts, columns=columns, ngram=ngram)

    def self_deduplicate(self, threshold: float = 0.85, verify_exact: bool = False, threads: int = 0) -> DeduplicationResult:
        kept_idx, pairs = dedup_texts(self._texts, threshold=threshold, ngram=self._ngram, verify_exact=verify_exact, threads=threads)
        kept_set = set(kept_idx)
        selected = [self._records[i] for i in kept_idx]
        filtered = [self._records[i] for i in range(len(self._records)) if i not in kept_set]
        return DeduplicationResult(selected=selected, filtered=filtered, duplicate_pairs=pairs)

    def deduplicate(self, records: Sequence[Any], threshold: float = 0.85, threads: int = 0) -> DeduplicationResult:
        q_records = list(records)
        q_texts = self._extract_texts(q_records, self._columns)
        clean_idx, pairs = cross_dedup_texts(q_texts, self._texts, threshold=threshold, ngram=self._ngram, threads=threads)
        clean_set = set(clean_idx)
        selected = [q_records[i] for i in clean_idx]
        filtered = [q_records[i] for i in range(len(q_records)) if i not in clean_set]
        return DeduplicationResult(selected=selected, filtered=filtered, duplicate_pairs=pairs)


FastHash = SemHash


def tanimoto_matrix(fps: Any, threshold: float = 0.8, threads: int = 0):
    """Computes a symmetric sparse Tanimoto matrix from a 2-D `uint8` NumPy array (`N x B`, e.g. `N x 256` or `N x 128`).
    Returns a `scipy.sparse.csr_matrix` if SciPy is installed, otherwise `(n, pairs)`.
    """
    import numpy as np

    arr = np.ascontiguousarray(fps, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError("fps must be a 2-D uint8 array of shape (N, row_bytes)")
    n, row_bytes = arr.shape
    pairs = alike_bytes(arr.tobytes(), row_bytes=row_bytes, similarity=threshold, threads=threads)
    try:
        from scipy.sparse import csr_matrix

        if not pairs:
            return csr_matrix((n, n), dtype=np.float32)
        rows = [p[0] for p in pairs] + [p[1] for p in pairs]
        cols = [p[1] for p in pairs] + [p[0] for p in pairs]
        vals = [p[2] for p in pairs] * 2
        return csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
    except ImportError:
        return n, pairs


def butina_cluster(fps: Any, cutoff: float = 0.8, threads: int = 0) -> List[Tuple[int, ...]]:
    """Drop-in replacement for RDKit's O(N^2) Taylor-Butina workflow (`cutoff` = Tanimoto similarity threshold,
    equivalent to `distThresh = 1.0 - cutoff` in `Butina.ClusterData`). Scales to millions of molecules.
    """
    import numpy as np

    arr = np.ascontiguousarray(fps, dtype=np.uint8)
    n, row_bytes = arr.shape
    pairs = alike_bytes(arr.tobytes(), row_bytes=row_bytes, similarity=cutoff, threads=threads)

    nbrs: List[List[int]] = [[] for _ in range(n)]
    for i, j, _ in pairs:
        nbrs[i].append(j)
        nbrs[j].append(i)

    order = sorted(range(n), key=lambda idx: len(nbrs[idx]), reverse=True)
    seen = [False] * n
    clusters: List[Tuple[int, ...]] = []
    for centroid in order:
        if seen[centroid]:
            continue
        members = [centroid] + [m for m in nbrs[centroid] if not seen[m]]
        for m in members:
            seen[m] = True
        clusters.append(tuple(members))
    return clusters


__all__ = [
    "FastIndex",
    "SemHash",
    "FastHash",
    "DeduplicationResult",
    "dedup_texts",
    "cross_dedup_texts",
    "alike_bytes",
    "join_bytes",
    "oph_sketch",
    "scan_code_clones",
    "tanimoto_matrix",
    "butina_cluster",
]
