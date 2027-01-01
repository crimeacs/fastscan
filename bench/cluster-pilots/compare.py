"""Run from the directory populated by fetch.sh. Use a fresh process per method."""
import csv
import hashlib
import json
import resource
import runpy
import sys
import time

import fastscan
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


def counters():
    if sys.platform != "darwin":
        return 0, 0
    import ctypes
    import os
    # Darwin rusage_info_v4, including the 16-byte leading UUID.
    buf = (ctypes.c_uint64 * 64)()
    if ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 4, buf):
        raise OSError("proc_pid_rusage failed")
    return buf[31], buf[32]


def graph_clusters(fps, method):
    # RDKit Butina at distance 0.2 with reordering=False. Self adds one
    # to every degree, so dropping all self edges preserves the sort.
    if any(fp.GetNumOnBits() == 0 for fp in fps):
        raise ValueError("Empty fingerprints need separate handling")
    if method == "graph":
        pairs = fastscan.exact_pairs(fps, threads=1).tolist()
    else:
        pairs = [(j, i) for i in range(1, len(fps))
                 for j, score in enumerate(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]))
                 if score >= 0.8]
    neighbors = [[] for _ in fps]
    for i, j in pairs:
        neighbors[i].append(j)
        neighbors[j].append(i)
    seen = set()
    clusters = []
    for _, i in sorted(((len(row), i) for i, row in enumerate(neighbors)), reverse=True):
        if i in seen:
            continue
        cluster = (i, *sorted(j for j in neighbors[i] if j not in seen))
        seen.update(cluster)
        clusters.append(cluster)
    return tuple(clusters), len(pairs)


def lesson():
    import numpy as np
    from sklearn.model_selection import train_test_split

    with open("EGFR_compounds_lipinski.csv") as f:
        rows = list(csv.DictReader(f))
    train, test = train_test_split(range(len(rows)), test_size=0.2, random_state=22)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(r["smiles"])) for r in rows]
    training = set(train)
    cross = {(i, j) if i in training else (j, i)
             for i, j in fastscan.exact_pairs(fps, threads=1).tolist()
             if (i in training) != (j in training)}
    reference = [fps[i] for i in train]
    scores = {(train[k], j): score for j in test
              for k, score in enumerate(DataStructs.BulkTanimotoSimilarity(fps[j], reference))
              if score >= 0.8}
    assert cross == scores.keys()
    active = np.array([float(r["pIC50"]) >= 6.3 for r in rows])
    print(len(train), len(test), len(cross), len({j for i, j in cross}))
    print("Opposite labels", sum(active[i] != active[j] for i, j in cross))
    from rdkit.Chem import MACCSkeys
    keys = [MACCSkeys.GenMACCSKeys(Chem.MolFromSmiles(r["smiles"])) for r in rows]
    from collections import defaultdict
    by_key = defaultdict(list)
    for i in train:
        by_key[keys[i].ToBitString()].append(i)
    identical = {(i, j) for j in test for i in by_key[keys[j].ToBitString()]}
    print("All identical MACCS", len(identical), len({j for i, j in identical}),
          "opposite labels", sum(active[i] != active[j] for i, j in identical))
    print("Identical MACCS among hits", sum(keys[i] == keys[j] for i, j in cross))
    print("train_id,test_id,train_pIC50,test_pIC50,tanimoto,same_MACCS")
    for i, j in sorted(cross, key=lambda pair: (-scores[pair], pair)):
        print(rows[i]["molecule_chembl_id"], rows[j]["molecule_chembl_id"],
              rows[i]["pIC50"], rows[j]["pIC50"], scores[i, j], keys[i] == keys[j], sep=",")


def cluster(dataset, method):
    if dataset == "datamol":
        import datamol as dm
        with open("chembl_drugs.csv") as f:
            mols = [dm.to_mol(row["smiles"]) for row in csv.DictReader(f)]
        assert all(mols)
        # Resolve lazy imports for both methods.
        original, to_fp = dm.cluster_mols, dm.to_fp
    else:
        assert dataset == "rdkit"
        with open("first_5K.smi") as f:
            mols = [Chem.MolFromSmiles(line.split()[0]) for line in f]
        mols = [mol for mol in mols if mol is not None]
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        fps = [gen.GetFingerprint(mol) for mol in mols]
        if method in ("base", "pr"):
            original = runpy.run_path(method + ".py")["ClusterData"]
    edges = None
    instructions, cycles = counters()
    start = time.perf_counter()
    if method in ("graph", "stream"):
        if dataset == "datamol":
            fps = [to_fp(mol, as_array=False) for mol in mols]
        clusters, edges = graph_clusters(fps, method)
        if dataset == "datamol":
            grouped = [[mols[i] for i in c] for c in clusters]
    elif dataset == "datamol":
        assert method == "default"
        clusters, grouped = original(mols)
    else:
        assert method in ("base", "pr")
        distances = []
        for i in range(1, len(fps)):
            distances.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i], True))
        clusters = original(distances, len(fps), 0.2, isDistData=True)
    seconds = time.perf_counter() - start
    end_i, end_c = counters()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if dataset == "datamol":
        assert [[mols[i] for i in c] for c in clusters] == [list(group) for group in grouped]
    assert sorted(i for c in clusters for i in c) == list(range(len(mols)))
    digest = hashlib.sha256(json.dumps(clusters).encode()).hexdigest()
    print(dataset, method, len(mols), len(clusters), edges, round(seconds, 5),
          round(rss / (2**20 if sys.platform == "darwin" else 1024), 1), end_i - instructions, end_c - cycles, digest)


if __name__ == "__main__":
    if sys.argv[1] == "lesson":
        lesson()
    else:
        cluster(*sys.argv[1:])
