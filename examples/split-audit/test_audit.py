import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from audit import audit


class SplitAudit(unittest.TestCase):
    def test_identical_fingerprints_can_hide_a_ring_change(self):
        train = [("train", "O=C1CCOc2nc(ccc12)C#CC3CCCCC3")]
        test = [("test", "O=C1CCOc2nc(ccc12)C#CC3CCCC3")]
        self.assertEqual(audit(train, test, verify=True), [("test", "train", 1.0, False)])

    def test_only_cross_pairs_and_original_ids(self):
        train = [("a", "CCO"), ("b", "OCC")]
        test = [("a", "OCC"), ("d", "CCN"), ("e", "CCN")]
        self.assertEqual(audit(train, test, verify=True),
                         [("a", "a", 1.0, True), ("a", "b", 1.0, True)])
        self.assertEqual(audit(train, test[1:], verify=True), [])

    def test_bad_inputs(self):
        for bad in ([], [("x", "")], [("", "CCO")], [("x", "CCO")] * 2):
            with self.assertRaises(ValueError):
                audit(bad, [("y", "CCN")])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("train", "test"):
                (folder / name).write_text(f"key,structure\n{name},CCO\n")
            cmd = [sys.executable, str(Path(__file__).with_name("audit.py").resolve()),
                   "train", "test", "--smiles", "structure", "--id", "key", "--fail-on-match"]
            result = subprocess.run(cmd, cwd=tmp, capture_output=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            path = folder / "neighbors.csv"
            with path.open() as f:
                self.assertEqual(list(csv.reader(f))[1:], [["test", "train", "1.0", "True"]])
            before = path.read_bytes()
            self.assertEqual(subprocess.run(cmd, cwd=tmp, capture_output=True).returncode, 2)
            self.assertEqual(path.read_bytes(), before)
