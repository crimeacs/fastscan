"""End-to-end RDKit comparison without the frozen pair graph."""
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina

import fastscan
from measure import load_rows

data = load_rows()
for n in (1024, 5000):
    sample = data[:n * 256]
    fps = [DataStructs.CreateFromBinaryText(sample[i:i + 256]) for i in range(0, len(sample), 256)]
    distances = []
    for i in range(1, n):
        distances.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i], True))
    expected = Butina.ClusterData(distances, n, 0.2, isDistData=True)
    actual = fastscan.exact_butina(fps, threads=6)
    if expected != actual:
        raise ValueError(f"RDKit mismatch at {n} rows")
    print(f"{n} rows, {len(distances)} distances, {len(actual)} ordered clusters agree")
