"""Run with `python -m unittest discover python/tests` after installing the package."""

import os
import random
import tempfile
import unittest

import fastscan
from fastscan.compat.datasketch import MinHash, MinHashLSH

try:
    import numpy
except ImportError:
    numpy = None


def words(count, seed):
    return [f"w{random.Random(seed * 1000 + i).randrange(100000)}" for i in range(count)]


def sketch(items):
    out = MinHash()
    out.update_batch(items)
    return out


class Texts(unittest.TestCase):
    def test_semhash(self):
        text = " ".join(words(60, 1))
        records = [{"text": text}, {"text": " ".join(words(60, 2))}, {"text": text + " more"}]
        first = fastscan.SemHash.from_records(iter(records), columns=["text"])
        result = first.self_deduplicate(threshold=0.85)
        self.assertEqual((result.selected, result.filtered), (records[:2], records[2:]))
        self.assertAlmostEqual(result.duplicate_pairs[0][2], 56 / 57, places=5)
        self.assertEqual(first.deduplicate([{"text": text}, {"text": "other words here"}]).selected, [{"text": "other words here"}])

    def test_bad_values(self):
        for call in [
            lambda: fastscan.dedup_texts(["a"], threshold=0),
            lambda: fastscan.alike_bytes(b"123", row_bytes=2),
            lambda: fastscan.FastIndex(0.8).insert_bytes(b"x" * 512),
        ]:
            self.assertRaises(ValueError, call)


class Datasketch(unittest.TestCase):
    def test_items_are_bytes(self):
        # Items with spaces, capitals, signs or any bytes are one item each.
        items = [b"New York", b"new york", b"C++", b"C", b"\xff\x00", b"\xfe\x00"]
        for a in items:
            for b in items:
                self.assertEqual(sketch([a]).digest_bytes() == sketch([b]).digest_bytes(), a == b)

    def test_jaccard(self):
        items = [str(i).encode() for i in range(3000)]
        self.assertAlmostEqual(sketch(items[:2000]).jaccard(sketch(items[1000:])), 1 / 3, delta=0.15)
        self.assertEqual(sketch(items).jaccard(sketch(reversed(items))), 1.0)
        both = sketch(items[:10])
        both.merge(sketch(items[10:20]))
        self.assertEqual(both.digest_bytes(), sketch(items[:20]).digest_bytes())
        self.assertRaises(ValueError, both.jaccard, MinHash(num_perm=64))

    def test_lsh(self):
        index = MinHashLSH(threshold=0.8)
        sets = {name: [f"{name} {i}".encode() for i in range(200)] for name in "abc"}
        with index.insertion_session() as session:
            for name, items in sets.items():
                session.insert(name, sketch(items))
        self.assertEqual(index.query(sketch(sets["b"][:195])), ["b"])
        self.assertIn("a", index)
        self.assertRaises(ValueError, index.insert, "a", sketch(sets["a"]))


@unittest.skipIf(numpy is None, "needs NumPy")
class Fingerprints(unittest.TestCase):
    def test_all_widths_are_exact(self):
        rng = numpy.random.default_rng(1)
        for width in [64, 128, 256, 512]:
            rows = (rng.random((300, width * 8)) < 0.05).astype(numpy.uint8)
            rows[150:] = rows[:150]
            rows[150:, :width] = 0
            packed = numpy.packbits(rows, axis=1)
            both = rows.astype(int) @ rows.T
            either = rows.sum(1)[:, None] + rows.sum(1)[None] - both
            want = {(i, j): both[i, j] / either[i, j] for i in range(300) for j in range(i + 1, 300) if both[i, j] >= 0.7 * either[i, j]}
            got = {(i, j): value for i, j, value in fastscan.alike_bytes(packed.tobytes(), row_bytes=width, similarity=0.7)}
            self.assertGreater(len(want), 100)
            self.assertEqual(got.keys(), want.keys())
            self.assertTrue(all(abs(got[pair] - want[pair]) < 1e-6 for pair in want))
            clusters = fastscan.butina_cluster(packed, cutoff=0.7)
            self.assertEqual(sorted(i for cluster in clusters for i in cluster), list(range(300)))

    def test_cross_bytes_and_alike_file_and_pmdm(self):
        rng = numpy.random.default_rng(7)
        rows = (rng.random((200, 2048)) < 0.05).astype(numpy.uint8)
        rows[100:] = rows[:100]
        packed = numpy.packbits(rows, axis=1).tobytes()

        cross_hits = fastscan.cross_bytes(packed[: 50 * 256], packed[100 * 256 : 150 * 256], similarity=0.95)
        self.assertEqual(sorted((q, c) for q, c, _ in cross_hits), [(i, i) for i in range(50)])

        with tempfile.TemporaryDirectory() as tmp:
            fp_path = os.path.join(tmp, "rows.fp")
            with open(fp_path, "wb") as f:
                f.write(packed)
            in_mem = sorted((i, j) for i, j, _ in fastscan.alike_bytes(packed, row_bytes=256, similarity=0.95))
            early = sorted((i, j) for i, j, _ in fastscan.alike_bytes(packed, similarity=0.95, early_stop=True))
            self.assertEqual(early, in_mem)
            on_disk = sorted((i, j) for i, j, _ in fastscan.alike_file(fp_path, tile_rows=64, similarity=0.95))
            self.assertEqual(on_disk, in_mem)

            xml_path = os.path.join(tmp, "jats.xml")
            shared_abs = (
                "Historical longevity clinics in nineteenth and twentieth century medicine illustrate ethical risks "
                "when unproven anti-aging interventions are marketed to older adults without clinical endpoints."
            )
            with open(xml_path, "w", encoding="utf-8") as f:
                f.write(
                    f"<article-set>"
                    f"<article><front><article-meta><article-id pub-id-type=\"doi\">10.1/a</article-id>"
                    f"<title-group><article-title>Lessons From History of Longevity</article-title></title-group>"
                    f"<contrib-group><contrib><name><surname>olanow</surname></name></contrib></contrib-group>"
                    f"<abstract><p>{shared_abs}</p></abstract></article-meta></front></article>"
                    f"<article><front><article-meta><article-id pub-id-type=\"doi\">10.1/b</article-id>"
                    f"<title-group><article-title>Great Lakes Eutrophication and Respiratory Harms</article-title></title-group>"
                    f"<contrib-group><contrib><name><surname>henderson</surname></name></contrib></contrib-group>"
                    f"<abstract><p>{shared_abs}</p></abstract></article-meta></front></article>"
                    f"</article-set>"
                )
            findings = fastscan.lint_pmdm_xml([xml_path], threshold=0.75)
            self.assertEqual(len(findings), 1)
            self.assertEqual(findings[0][0], "CRITICAL")
            self.assertEqual(findings[0][1], "ERR_ABSTRACT_CARRYOVER_OR_SWAP")


if __name__ == "__main__":
    unittest.main()
