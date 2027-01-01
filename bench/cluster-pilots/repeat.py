"""From a directory populated by fetch.sh, run seven shuffled blocks plus warmup."""
from pathlib import Path
import random
import subprocess
import sys

rng = random.Random(22)
script = Path(__file__).with_name("compare.py")
hashes = {}
for block in range(8):
    for dataset, methods in [("datamol", ["default", "graph", "stream"]),
                             ("rdkit", ["base", "pr", "graph", "stream"])]:
        rng.shuffle(methods)
        for method in methods:
            line = subprocess.check_output([sys.executable, script, dataset, method], text=True)
            digest = line.split()[-1]
            if hashes.setdefault(dataset, digest) != digest:
                raise ValueError("Ordered cluster mismatch: " + line)
            print(block, line.strip(), flush=True)
