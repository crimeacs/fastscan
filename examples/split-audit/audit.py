# /// script
# requires-python = ">=3.10"
# dependencies = ["fastscan[rdkit]==0.8.0"]
# ///
"""Find test molecules with a training neighbor at binary Tanimoto >= 0.8."""
import argparse
import csv
import gzip
import hashlib
import io
from pathlib import Path
import urllib.request
import zipfile

import fastscan
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

URL = "https://snap.stanford.edu/ogb/data/graphproppred/csv_mol_download/lipophilicity.zip"
SHA256 = "c58d285a55af5d383483a8c9167030e2beea94041ddbf69c39d2a193548a25d0"


def demo():
    """Load OGB's published scaffold split, without extracting files to disk."""
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("OGB archive changed. Check the dataset before using these results.")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        def lines(name):
            raw = archive.read(f"lipophilicity/{name}.csv.gz")
            return gzip.decompress(raw).decode("utf-8").splitlines()

        records = [(r["mol_id"], r["smiles"]) for r in csv.DictReader(lines("mapping/mol"))]
        splits = [list(map(int, lines(f"split/scaffold/{s}"))) for s in ("train", "test", "valid")]
    if sorted(sum(splits, [])) != list(range(len(records))):
        raise ValueError("OGB split must assign every row exactly once")
    return [[records[i] for i in split] for split in splits]


def read_csv(path, id_column, smiles_column):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        for key in (id_column, smiles_column):
            if (rows.fieldnames or []).count(key) != 1:
                raise ValueError(f"{path}: expected one column named {key!r}")
        return [(row[id_column], row[smiles_column]) for row in rows]


def molecules(records, split):
    if not records:
        raise ValueError(f"{split}: empty split")
    seen = set()
    result = []
    for row, (name, smiles) in enumerate(records, 1):
        if not name or not name.strip() or name in seen:
            raise ValueError(f"{split} record {row}: missing or repeated ID")
        seen.add(name)
        mol = Chem.MolFromSmiles(smiles.strip()) if smiles and smiles.strip() else None
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f"{split} record {row}: invalid or missing SMILES")
        result.append(mol)
    return result


def audit(train, test, verify=False, threads=0):
    """Input lists contain (original ID, SMILES). Return strongest matches first."""
    mols = molecules(train, "train") + molecules(test, "test")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [generator.GetFingerprint(mol) for mol in mols]
    boundary = len(train)
    pairs = fastscan.exact_pairs(fps, threads=threads)
    cross = pairs[(pairs[:, 0] < boundary) & (pairs[:, 1] >= boundary)]
    if verify:
        reference = fps[:boundary]
        truth = {(i, j) for j, fp in enumerate(fps[boundary:], boundary)
                 for i, score in enumerate(DataStructs.BulkTanimotoSimilarity(fp, reference))
                 if score >= 0.8}
        if len(cross) != len(truth) or set(map(tuple, cross)) != truth:
            raise ValueError("Fastscan and exhaustive RDKit pair IDs disagree")

    hits = []
    for i, j in cross.tolist():
        score = DataStructs.TanimotoSimilarity(fps[i], fps[j])
        same = Chem.MolToSmiles(mols[i]) == Chem.MolToSmiles(mols[j])
        hits.append((test[j - boundary][0], train[i][0], score, same))
    return sorted(hits, key=lambda h: (-h[2], h[0], h[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*", metavar="CSV")
    parser.add_argument("--demo", action="store_true", help="download OGB Lipophilicity and verify")
    parser.add_argument("--id", default="id", help="ID column in both files")
    parser.add_argument("--smiles", default="smiles", help="SMILES column in both files")
    parser.add_argument("--output", type=Path, default=Path("neighbors.csv"))
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--verify", action="store_true", help="also compare every train/test pair in RDKit")
    parser.add_argument("--fail-on-match", action="store_true", help="exit 1 on any cross-split hit")
    args = parser.parse_args()
    if len(args.files) != (0 if args.demo else 2) or args.threads < 0:
        parser.error("provide --demo or train.csv test.csv and a nonnegative thread count")
    try:
        if args.demo:
            train, test, _ = demo()
        else:
            train, test = (read_csv(p, args.id, args.smiles) for p in args.files)
        hits = audit(train, test, args.demo or args.verify, args.threads)
        with args.output.open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["test_id", "train_id", "tanimoto", "same_canonical_smiles"])
            writer.writerows(hits)
    except (ValueError, OSError, csv.Error, zipfile.BadZipFile) as error:
        parser.error(str(error))
    count = len({hit[0] for hit in hits})
    print(f"{count}/{len(test)} test molecules ({count/len(test):.1%}) have a training neighbor.")
    print(f"{len(hits)} pairs written to {args.output}")
    if args.verify or args.demo:
        print(f"RDKit checked all {len(train)*len(test):,} cross-split pairs. IDs agree.")
    return int(args.fail_on_match and bool(hits))


if __name__ == "__main__":
    raise SystemExit(main())
