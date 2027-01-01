"""Independent exhaustive edge checks outside the timed runs."""
import csv

import datamol as dm
import fastscan
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


def check(fps):
    pairs = fastscan.exact_pairs(fps, threads=1).tolist()
    expected = {(j, i) for i in range(1, len(fps))
                for j, score in enumerate(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]))
                if score >= 0.8}
    assert len(pairs) == len(expected) and set(map(tuple, pairs)) == expected
    print(len(fps), len(expected), "edges agree")


with open("chembl_drugs.csv") as f:
    check([dm.to_fp(dm.to_mol(r["smiles"]), as_array=False) for r in csv.DictReader(f)])

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
with open("first_5K.smi") as f:
    mols = [Chem.MolFromSmiles(line.split()[0]) for line in f]
    check([gen.GetFingerprint(m) for m in mols if m is not None])

with open("EGFR_compounds_lipinski.csv") as f:
    mols = {r["molecule_chembl_id"]: Chem.MolFromSmiles(r["smiles"])
            for r in csv.DictReader(f) if r["molecule_chembl_id"] in {"CHEMBL250130", "CHEMBL403785"}}
a, b = mols["CHEMBL250130"], mols["CHEMBL403785"]
assert Chem.MolToSmiles(a, False) == Chem.MolToSmiles(b, False)
print(Chem.FindMolChiralCenters(a), Chem.FindMolChiralCenters(b))
chiral = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
print(DataStructs.TanimotoSimilarity(chiral.GetFingerprint(a), chiral.GetFingerprint(b)))
