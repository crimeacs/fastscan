"""fpsim2_pairs.py IN.fps COUNT SIMILARITY : FPSim2 on the task of `fastscan alike`. Needs pip install FPSim2."""
import binascii, itertools, sys
import numpy as np
from FPSim2 import FPSim2Engine
from cycles import cycles

count, least = int(sys.argv[2]), float(sys.argv[3])
with open(sys.argv[1], "rb") as lines:
    lines = itertools.islice((line for line in lines if line[:1] != b"#"), count)
    rows = np.frombuffer(b"".join(binascii.unhexlify(line.split(b"\t")[0]) for line in lines), np.uint8).reshape(-1, 256)
ones = np.unpackbits(rows, axis=1).sum(1).astype(np.uint64)
order = np.argsort(ones, kind="stable")
ones = ones[order]
# The table that FPSim2 loads from its files: number, 32 words and count of ones, in order of the count.
table = np.column_stack([order.astype(np.uint64), rows.view("<u8")[order], ones])

class Engine(FPSim2Engine):
    fps = table
    popcnt_bins = [(int(n), (int(np.searchsorted(ones, n)), int(np.searchsorted(ones, n, "right")))) for n in np.unique(ones)]

    def __init__(self):
        pass

start = cycles()
found = Engine().symmetric_distance_matrix(least, n_workers=8)
print(f"{cycles() - start:.1f} billion cycles, {found.nnz // 2} pairs")
