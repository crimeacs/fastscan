"""Check every full cluster with RDKit on the frozen, independently audited graph."""
import hashlib
from pathlib import Path
import sys

import fastscan
import numpy as np
from rdkit.ML.Cluster import Butina
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from measure import digest, load_rows, PAIRS


def reference(n, edges):
    # Separate components cannot affect one another with fixed degrees.
    # Stable grouping preserves the row ID tie breaks inside each component.
    a, b = edges.T
    graph = csr_matrix((np.ones(len(a), np.uint8), (a, b)), shape=(n, n))
    graph = graph + graph.T
    count, labels = connected_components(graph, directed=False)
    ids = labels.argsort(kind="stable")
    sizes = np.bincount(labels)
    offsets = np.r_[0, sizes.cumsum()]
    degree = np.diff(graph.indptr).tolist()
    clusters = [(int(i),) for i in np.flatnonzero(np.diff(graph.indptr) == 0)]
    # Remap once so each component occupies a contiguous diagonal block.
    graph = graph[ids][:, ids].tocoo()
    by_row = graph.row.argsort(kind="stable")
    rows, cols = graph.row[by_row], graph.col[by_row]
    starts = np.searchsorted(rows, offsets)
    print(count, "components, largest", sizes.max(), flush=True)
    for k in np.flatnonzero(sizes > 1):
        lo, hi = offsets[k:k + 2]
        group = ids[lo:hi].tolist()
        # RDKit only compares distances with the cutoff. Encode hits as 0, misses as 1.
        dist = np.ones((len(group), len(group)), dtype=np.uint8)
        np.fill_diagonal(dist, 0)
        block = slice(starts[k], starts[k + 1])
        dist[rows[block] - lo, cols[block] - lo] = 0
        for cluster in Butina.ClusterData(dist, len(group), 0.2, isDistData=True):
            clusters.append(tuple(group[i] for i in cluster))
    clusters.sort(key=lambda c: (degree[c[0]], c[0]), reverse=True)
    return tuple(clusters)


if __name__ == "__main__":
    data = load_rows()
    raw = Path(sys.argv[1]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PAIRS:
        raise ValueError("Reference pair hash mismatch")
    expected = reference(len(data) // 256, np.frombuffer(raw, "<u4").reshape(-1, 2))
    actual = fastscan.exact_butina(data, threads=6)
    if expected != actual:
        raise ValueError("RDKit cluster mismatch")
    print("Ordered clusters agree", len(actual), digest(actual))
