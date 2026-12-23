"""Drop-in replacement for `datasketch.MinHash` and `datasketch.MinHashLSH`."""

from contextlib import contextmanager
from typing import Any, Hashable, Iterable, List, Optional, Tuple
from .._fastscan import FastIndex, oph_sketch


class MinHash:
    """Drop-in replacement for `datasketch.MinHash` backed by 1-pass `OPH-2048`."""

    def __init__(self, num_perm: int = 128, seed: int = 1):
        self.num_perm = num_perm
        self.seed = seed
        self._tokens: List[str] = []
        self._digest: Optional[bytes] = None

    def update(self, b: bytes) -> None:
        self._tokens.append(b.decode("utf-8", errors="ignore"))
        self._digest = None

    def update_batch(self, items: Iterable[bytes]) -> None:
        self._tokens.extend(x.decode("utf-8", errors="ignore") for x in items)
        self._digest = None

    def digest_bytes(self) -> bytes:
        if self._digest is None:
            self._digest = bytes(oph_sketch(" ".join(self._tokens), ngram=1))
        return self._digest

    def jaccard(self, other: "MinHash") -> float:
        a, b = self.digest_bytes(), other.digest_bytes()
        both = sum((x & y).bit_count() for x, y in zip(a, b))
        return max(0.0, min(1.0, (both - 8.0) / 120.0))


class MinHashLSH:
    """Drop-in replacement for `datasketch.MinHashLSH` backed by `fastscan::alike::Index`."""

    def __init__(self, threshold: float = 0.8, num_perm: int = 128, **_: Any):
        self.threshold = threshold
        self.num_perm = num_perm
        # Convert token Jaccard to OPH-2048 bit-Jaccard threshold
        shared_est = max(16.0, 8.0 + 120.0 * threshold - 5.0)
        self._bit_thresh = shared_est / (256.0 - shared_est)
        self._index = FastIndex(threshold=self._bit_thresh, typical_ones=128.0)
        self._keys: List[Hashable] = []

    def insert(self, key: Hashable, minhash: MinHash) -> None:
        self._index.insert_bytes(minhash.digest_bytes())
        self._keys.append(key)

    def query(self, minhash: MinHash) -> List[Hashable]:
        hits: List[Tuple[int, float]] = self._index.query_bytes(minhash.digest_bytes(), self._bit_thresh)
        return [self._keys[idx] for idx, _ in hits]

    @contextmanager
    def insertion_session(self, batch_size: int = 10000):
        yield self
