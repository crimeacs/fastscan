"""Finds similar pairs among many texts, code files or binary fingerprints.

`SemHash`, `tanimoto_matrix`, `butina_cluster` and `fastscan.compat.datasketch` follow the interfaces of other
libraries. They compare words and bits, not meanings: unlike the original, `SemHash` uses no language model.
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from ._fastscan import (
    _exact_pairs,
    _exact_butina,
    FastIndex,
    alike_bytes,
    alike_file,
    cross_bytes,
    cross_dedup_texts,
    dedup_texts,
    join_bytes,
    lint_pmdm_xml,
    oph_sketch,
    scan_code_clones,
)


@dataclass
class DeduplicationResult:
    """Records to keep, the others, and the pairs `(record, record, similarity)`."""
    selected: List[Any]
    filtered: List[Any]
    duplicate_pairs: List[Tuple[int, int, float]]


class SemHash:
    """Finds near-duplicate records with the interface of `semhash.SemHash`.

    The similarity is the Jaccard similarity of groups of `ngram` words. Texts with the same meaning in other
    words do not count as duplicates, and thresholds for the original `SemHash` do not carry over.
    """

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
        records = list(records)
        texts = cls._extract_texts(records, columns)
        return cls(records=records, texts=texts, columns=columns, ngram=ngram)

    def self_deduplicate(self, threshold: float = 0.85, verify_exact: bool = True, threads: int = 0) -> DeduplicationResult:
        kept_idx, pairs = dedup_texts(self._texts, threshold=threshold, ngram=self._ngram, verify_exact=verify_exact, threads=threads)
        kept_set = set(kept_idx)
        selected = [self._records[i] for i in kept_idx]
        filtered = [self._records[i] for i in range(len(self._records)) if i not in kept_set]
        return DeduplicationResult(selected=selected, filtered=filtered, duplicate_pairs=pairs)

    def deduplicate(self, records: Sequence[Any], threshold: float = 0.85, threads: int = 0, verify_exact: bool = True) -> DeduplicationResult:
        q_records = list(records)
        q_texts = self._extract_texts(q_records, self._columns)
        clean_idx, pairs = cross_dedup_texts(q_texts, self._texts, threshold=threshold, ngram=self._ngram, threads=threads, verify_exact=verify_exact)
        clean_set = set(clean_idx)
        selected = [q_records[i] for i in clean_idx]
        filtered = [q_records[i] for i in range(len(q_records)) if i not in clean_set]
        return DeduplicationResult(selected=selected, filtered=filtered, duplicate_pairs=pairs)


FastHash = SemHash


def exact_pairs(fingerprints, threshold: float = 0.8, threads: int = 0):
    """All nonempty Jaccard >= 0.8 pairs, sorted by original zero-based row.

    Accept packed bytes, a uint8 NumPy matrix (N, 256), or an iterable of
    2048-bit RDKit ExplicitBitVect objects. Return a read-only (M, 2) uint32
    NumPy array. Each pair appears once, smaller index first. Zero threads
    selects available cores. The output can be quadratic in the input size.
    """
    if threshold != 0.8:
        raise ValueError("exact_pairs supports only inclusive Jaccard 0.8")
    import numpy as np

    data = _pack_fingerprints(fingerprints)
    return np.frombuffer(_exact_pairs(data, threads), dtype=np.uint32).reshape(-1, 2)


def exact_butina(fingerprints, *, threads: int = 0) -> Tuple[Tuple[int, ...], ...]:
    """Cluster 2048-bit fingerprints at inclusive Tanimoto 0.8.

    Accept the same inputs as exact_pairs. Return tuples of original row IDs,
    center first, in RDKit Butina order (distance 0.2, reordering=False).
    Empty fingerprints are singletons. Memory grows with rows and matching
    pairs, which can be quadratic for dense neighborhoods.
    """
    return _exact_butina(_pack_fingerprints(fingerprints), threads)


def _pack_fingerprints(fingerprints):
    import numpy as np

    if isinstance(fingerprints, bytes):
        data = fingerprints
    elif isinstance(fingerprints, np.ndarray):
        if fingerprints.dtype != np.uint8 or fingerprints.ndim != 2 or fingerprints.shape[1] != 256:
            raise ValueError("expected a packed uint8 matrix of shape (N, 256)")
        data = fingerprints.tobytes()
    else:
        from rdkit import DataStructs

        packed = bytearray()
        for i, fp in enumerate(fingerprints):
            if not isinstance(fp, DataStructs.ExplicitBitVect) or fp.GetNumBits() != 2048:
                raise ValueError(f"row {i} must be a 2048-bit RDKit ExplicitBitVect")
            packed.extend(DataStructs.BitVectToBinaryText(fp))
        data = bytes(packed)
    return data


def tanimoto_matrix(fps: Any, threshold: float = 0.8, threads: int = 0):
    """Tanimoto similarities of at least `threshold` between the rows of a 2-D `uint8` array, without the diagonal.

    Returns a symmetric `scipy.sparse.csr_matrix`, or `(n, pairs)` without SciPy. Values are exact, but a few
    pairs may be missing.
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
    """Approximate Taylor-Butina clusters. Use exact_butina for exact RDKit order at 0.8.

    `cutoff` is a similarity, so it is `1 - distThresh` of RDKit's `Butina.ClusterData`.
    """
    import numpy as np

    arr = np.ascontiguousarray(fps, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError("fps must be a 2-D uint8 array of shape (N, row_bytes)")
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
    "cross_bytes",
    "alike_file",
    "lint_pmdm_xml",
    "join_bytes",
    "oph_sketch",
    "scan_code_clones",
    "exact_pairs",
    "exact_butina",
    "tanimoto_matrix",
    "butina_cluster",
]
