import unittest

import numpy as np

import fastscan

try:
    from rdkit import DataStructs
    from rdkit.ML.Cluster import Butina
except ImportError:
    Butina = None


class ExactButina(unittest.TestCase):
    def test_order_and_cutoff(self):
        # 0 and 2 each match 1 exactly at 0.8 but do not match each other.
        rows = np.zeros((7, 256), dtype=np.uint8)
        rows[:, 0] = [15, 31, 30, 0, 0, 128, 128]
        expected = ((1, 0, 2), (6, 5), (4,), (3,))
        for data in (rows, rows.tobytes(), rows[:, ::-1]):
            self.assertEqual(fastscan.exact_butina(data), expected)
        self.assertEqual(fastscan.exact_butina(b""), ())
        self.assertEqual(fastscan.exact_butina(bytes(256)), ((0,),))

    def test_invalid(self):
        for bad in (b"x", np.zeros((1, 256)), np.zeros((1, 128), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                fastscan.exact_butina(bad)

    def test_indexed(self):
        rows = np.zeros((4097, 256), dtype=np.uint8)
        rows[[0, 500, 4096], 255] = [31, 15, 31]
        expected = ((4096, 0, 500),) + tuple((i,) for i in range(4095, 0, -1) if i != 500)
        self.assertEqual(fastscan.exact_butina(rows, threads=3), expected)

    @unittest.skipIf(Butina is None, "install fastscan[rdkit]")
    def test_rdkit(self):
        rng = np.random.default_rng(22)
        # Overlapping neighborhoods, ties, duplicates, isolated and dense rows.
        for _ in range(10):
            rows = np.zeros((96, 256), dtype=np.uint8)
            rows[:90, :2] = rng.integers(0, 256, size=(90, 2), dtype=np.uint8)
            rows[90:92] = rows[0]
            rows[92:94] = 255
            rng.shuffle(rows)
            fps = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in rows]
            distances = []
            for i in range(1, len(fps)):
                distances.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i], True))
            expected = Butina.ClusterData(distances, len(fps), 0.2, isDistData=True)
            self.assertEqual(fastscan.exact_butina(iter(fps), threads=1), expected)
