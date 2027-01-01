import unittest

import fastscan
import numpy as np

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
except ImportError:
    Chem = None


class Exact(unittest.TestCase):
    def test_packed(self):
        rows = np.zeros((5, 256), dtype=np.uint8)
        rows[:, 0] = [31, 15, 0, 31, 0]
        expected = [[0, 1], [0, 3], [1, 3]]
        for data in (rows, rows.tobytes(), rows[:, ::-1]):
            pairs = fastscan.exact_pairs(data, threads=1)
            self.assertEqual(pairs.tolist(), expected)
            self.assertEqual(pairs.dtype, np.uint32)
            self.assertFalse(pairs.flags.writeable)
        self.assertEqual(fastscan.exact_pairs(b"").shape, (0, 2))

    def test_invalid(self):
        for bad in (b"short", np.zeros((1, 256)), np.zeros((256, 1), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                fastscan.exact_pairs(bad)
        with self.assertRaises(ValueError):
            fastscan.exact_pairs(b"", threshold=0.79)

    def test_indexed(self):
        rows = np.zeros((4097, 256), dtype=np.uint8)
        rows[[0, 500, 4096], 255] = [31, 15, 31]
        self.assertEqual(fastscan.exact_pairs(rows, threads=3).tolist(),
                         [[0, 500], [0, 4096], [500, 4096]])

    @unittest.skipIf(Chem is None, "install fastscan[rdkit]")
    def test_rdkit(self):
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        smiles = ["CCO", "CCN", "OCC", "CCCCCCC", "CCCCCCCC", "c1ccccc1"]
        fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
        expected = [[i, j] for i, a in enumerate(fps) for j, b in enumerate(fps)
                    if i < j and DataStructs.TanimotoSimilarity(a, b) >= 0.8]
        self.assertTrue(expected)
        self.assertEqual(fastscan.exact_pairs(iter(fps)).tolist(), expected)
        with self.assertRaises(ValueError):
            fastscan.exact_pairs([DataStructs.ExplicitBitVect(2047)])
