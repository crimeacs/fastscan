"""sets.py IN.fp OUT.txt : fingerprints as sets of numbers, one per line, for the set similarity joins of Mann et al.
A larger number is a more frequent bit. Sets are in order of size, then content, as their program expects."""
import sys
import numpy as np

bits = np.unpackbits(np.fromfile(sys.argv[1], np.uint8).reshape(-1, 256), axis=1)
rank = np.empty(2048, int)
rank[np.argsort(bits.sum(0), kind="stable")] = np.arange(2048)
sets = sorted((np.sort(rank[np.flatnonzero(row)]).tolist() for row in bits), key=lambda s: (len(s), s))
with open(sys.argv[2], "w") as out:
    out.writelines(" ".join(map(str, s)) + "\n" for s in sets)
