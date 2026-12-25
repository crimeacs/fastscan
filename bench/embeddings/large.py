"""320,000 Quora questions for the tables, 8,000 held back, and the first half of each of those.
Usage: large.py train.parquet OUT"""
import array, json, pathlib, random, sys
import pyarrow.parquet as pq
out = pathlib.Path(sys.argv[2]); N, H = 320_000, 8_000; rnd = random.Random(1)
rows = pq.read_table(sys.argv[1]).to_pylist(); rnd.shuffle(rows); ids = {}; pairs = []
for r in rows:
    q = [" ".join((r[k] or "").split()) for k in ("question1", "question2")]
    if not all(q) or q[0].lower() == q[1].lower(): continue
    if len(ids) + sum(x.lower() not in ids for x in q) > N + H: continue
    i, j = (ids.setdefault(x.lower(), (len(ids), x))[0] for x in q); pairs.append((i, j, r["label"]))
texts = [t for _, t in ids.values()]
held = set(rnd.sample([i for i, t in enumerate(texts) if len(t.split()) >= 6], H)); new = {}
for i in range(len(texts)):
    if i not in held: new[i] = len(new)
pairs = sorted({(min(new[i], new[j]), max(new[i], new[j]), l) for i, j, l in pairs if i in new and j in new})
held = sorted(held); half = lambda t: " ".join(t.split()[: len(t.split()) // 2])
json.dump(dict(corpus=[texts[i] for i in new], held=[texts[i] for i in held], half=[half(texts[i]) for i in held]), open(out / "texts.json", "w"))
array.array("I", [v for p in pairs for v in p]).tofile(open(out / "labels.u32", "wb"))
print(len(new), len(held), sum(p[2] for p in pairs), "duplicates", sum(1 - p[2] for p in pairs), "different")
