"""FAISS on the task of `fastscan pairs CDY.fp OUT 115 5 8`. Needs eval/data.sh, and pip install faiss-cpu."""
import os
import faiss, numpy as np
from cycles import cycles

faiss.omp_set_num_threads(8)
data = os.path.expanduser("~/.cache/fastscan/CDY")
rows = np.fromfile(data + ".fp", np.uint8).reshape(-1, 256)
truth = np.fromfile(data + ".truth", np.uint32).reshape(-1, 3).astype(int)
count = len(rows)
truth = truth[:, 0] * count + truth[:, 1]
# Rows of 200 ones that share 115 differ in 170 bits. FAISS wants a limit above that.
radius = 171

def recall(found):
    ends, _, partners = found
    own = np.repeat(np.arange(count), np.diff(ends.astype(np.int64)))
    keep = partners - own >= 5
    return np.isin(truth, own[keep] * count + partners[keep]).mean()

start = cycles()
flat = faiss.IndexBinaryFlat(2048)
flat.add(rows)
found = flat.range_search(rows, radius)
print(f"flat: {cycles() - start:.1f} billion cycles, recall {recall(found):.4f}")
for lists in (256, 512, 1024):
    start = cycles()
    index = faiss.IndexBinaryIVF(faiss.IndexBinaryFlat(2048), 2048, lists)
    index.cp.niter = 5
    index.train(rows[::4].copy())
    index.add(rows)
    index.nprobe = 32
    found = index.range_search(rows, radius)
    print(f"IVF, {lists} lists, 32 probed: {cycles() - start:.1f} billion cycles, recall {recall(found):.4f}")
