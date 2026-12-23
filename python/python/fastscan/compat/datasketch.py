"""`MinHash` and `MinHashLSH` with the main methods of `datasketch`.

Covers `update`, `update_batch`, `merge`, `copy`, `is_empty` and `jaccard`, and `insert`, `query`, `in`,
`is_empty` and `insertion_session`. A sketch always has 2,048 bits, so `num_perm` only has to agree between
sketches. There is no `remove`, no storage outside memory, and no exchange of sketches with `datasketch`.
"""

from contextlib import contextmanager
from typing import Any, Hashable, Iterable, Iterator, List, Optional, Set

from .._fastscan import FastIndex, oph_set, shared_bits


class MinHash:
    """A sketch of a set of byte strings, from which to estimate the Jaccard similarity of two sets."""

    def __init__(self, num_perm: int = 128, seed: int = 1, **_: Any):
        self.num_perm = num_perm
        self.seed = seed
        self._items: Set[bytes] = set()
        self._digest: Optional[bytes] = None

    def update(self, b: bytes) -> None:
        self.update_batch([b])

    def update_batch(self, b: Iterable[bytes]) -> None:
        self._items.update(bytes(item) for item in b)
        self._digest = None

    def merge(self, other: "MinHash") -> None:
        self._check(other)
        self.update_batch(other._items)

    def copy(self) -> "MinHash":
        new = MinHash(self.num_perm, self.seed)
        new._items = set(self._items)
        new._digest = self._digest
        return new

    def is_empty(self) -> bool:
        return not self._items

    def digest_bytes(self) -> bytes:
        if self._digest is None:
            self._digest = bytes(oph_set(list(self._items)))
        return self._digest

    def jaccard(self, other: "MinHash") -> float:
        self._check(other)
        # Sets without common items still share 8 of the 128 bits on average.
        return max(0.0, min(1.0, (shared_bits(self.digest_bytes(), other.digest_bytes()) - 8.0) / 120.0))

    def _check(self, other: "MinHash") -> None:
        if (self.num_perm, self.seed) != (other.num_perm, other.seed):
            raise ValueError("the sketches differ in num_perm or seed")


class MinHashLSH:
    """Finds the inserted sketches that are similar to a given one."""

    def __init__(self, threshold: float = 0.9, num_perm: int = 128, **options: Any):
        if options.get("storage_config") not in (None, {"type": "dict"}):
            raise NotImplementedError("sketches are only kept in memory")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be above 0 and at most 1")
        self.threshold = threshold
        self.num_perm = num_perm
        # The number of shared bits varies by chance, so look a little below the threshold.
        shared = max(16.0, 8.0 + 120.0 * threshold - 5.0)
        self._least = shared / (256.0 - shared)
        self._index = FastIndex(threshold=self._least, typical_ones=128.0)
        self._keys: List[Hashable] = []
        self._known: Set[Hashable] = set()

    def insert(self, key: Hashable, minhash: MinHash, check_duplication: bool = True) -> None:
        self._check(minhash)
        if check_duplication and key in self._known:
            raise ValueError("The given key already exists")
        self._index.insert_bytes(minhash.digest_bytes())
        self._keys.append(key)
        self._known.add(key)

    def query(self, minhash: MinHash) -> List[Hashable]:
        self._check(minhash)
        return [self._keys[row] for row, _ in self._index.query_bytes(minhash.digest_bytes(), self._least)]

    def is_empty(self) -> bool:
        return not self._keys

    def __contains__(self, key: Hashable) -> bool:
        return key in self._known

    @contextmanager
    def insertion_session(self, buffer_size: int = 50000) -> Iterator["MinHashLSH"]:
        yield self

    def _check(self, minhash: MinHash) -> None:
        if minhash.num_perm != self.num_perm:
            raise ValueError(f"expected a sketch with num_perm={self.num_perm}, got {minhash.num_perm}")
