"""Writes the first 20,000 unique Quora questions, and the labelled pairs among them.
Usage: questions.py qqp.parquet OUT   (GLUE QQP, validation split)"""
import json, sys, pathlib
import pyarrow.parquet as pq
out = pathlib.Path(sys.argv[2]); N = 20_000; ids = {}; pairs = set()
for r in pq.read_table(sys.argv[1]).to_pylist():
    q = [" ".join(r[k].split()) for k in ("question1", "question2")]
    if not all(q) or q[0].lower() == q[1].lower(): continue
    if len(ids) + sum(x.lower() not in ids for x in q) > N: continue
    i, j = (ids.setdefault(x.lower(), (len(ids), x))[0] for x in q)
    pairs.add((min(i, j), max(i, j), r["label"]))
texts = [t for _, t in sorted(ids.values())]
(out / "questions.json").write_text(json.dumps(texts))
import array
array.array("I", [v for p in sorted(pairs) for v in p]).tofile(open(out / "labels.u32", "wb"))
print(len(texts), "questions;", sum(p[2] for p in pairs), "duplicate pairs;", sum(1 - p[2] for p in pairs), "different pairs")
