"""Do similar questions help to predict the rest of an unseen one? The first half of each held-out question finds 8 corpus
questions; a word model then predicts the second half with and without them. Mixing weights are fitted on 2,000 of the
held-out questions and tested on the other 6,000. Usage: predict.py OUT"""
import collections, json, math, pathlib, re, sys, time, numpy as np, torch
out = pathlib.Path(sys.argv[1]); T = json.load(open(out / "texts.json")); tok = lambda t: re.findall(r"\w+|[^\w\s]", t.lower()); dev = "mps"; D = 1024; t0 = time.time()
C = [tok(t) for t in T["corpus"]]; full = [tok(t) for t in T["held"]]; half = [tok(t) for t in T["half"]]; H = len(full)
uni, bi, tri = collections.Counter(), collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
for c in C:
    s = ["<", "<"] + c + [">"]
    for k in range(2, len(s)): uni[s[k]] += 1; bi[s[k - 1]][s[k]] += 1; tri[s[k - 2], s[k - 1]][s[k]] += 1
total, kinds = sum(uni.values()), len(uni) + 1; sums = {}
def level(table, key, w, low):
    c = table.get(key)
    if not c: return low
    if (id(table), key) not in sums: sums[id(table), key] = (sum(c.values()), len(c))
    n, u = sums[id(table), key]; return (c.get(w, 0) + u * low) / (n + u)
def base(a, b, w): return level(tri, (a, b), w, level(bi, b, w, (uni.get(w, 0) + 1) / (total + kinds)))
def near(near_ids, b, w):   # words of the neighbours, and what follows the last word in them
    seqs = [C[i] + [">"] for i in near_ids]; bag = [x for s in seqs for x in s]; nxt = [s[k + 1] for s in seqs for k in range(len(s) - 1) if s[k] == b]
    return bag.count(w) / len(bag), (nxt.count(w) / len(nxt) if nxt else None)
def cells(ids, seqs, starts):
    P = []
    for q, (s, a) in enumerate(zip(seqs, starts)):
        s = ["<", "<"] + s + [">"]
        for k in range(a + 2, len(s)):
            g, n = near(ids[q], s[k - 1], s[k]) if ids is not None else (0, None); P.append((q, base(s[k - 2], s[k - 1], s[k]), g, n if n is not None else -1))
    return np.array(P)
def bits(P, u, v): n = P[:, 3]; vv = np.where(n < 0, 0, v); return -np.log2((1 - u - vv) * P[:, 1] + u * P[:, 2] + vv * np.maximum(n, 0))
grid = [(u, v) for u in (0, .02, .05, .1, .2, .3, .5) for v in (0, .05, .1, .2, .3, .45, .6) if u + v < .97]
def fit(P, dev_q): d = P[P[:, 0] < dev_q]; return min(grid, key=lambda g: bits(d, *g).mean())
def load(n, kind):
    if kind == "float": x = torch.from_numpy(np.fromfile(out / f"{n}.1024.f16", np.float16).reshape(-1, D).astype("float32")); return x
    return torch.from_numpy(np.unpackbits(np.fromfile(out / f"{n}.1024.{kind}.rows", np.uint8).reshape(-1, 256), axis=1, bitorder="little").astype("float16"))
def nearest(name, kind, k=8):
    X, Q = load("corpus", kind), load(name, kind)
    if kind == "float": m = X.mean(0); X, Q = (torch.nn.functional.normalize(v - m, dim=1) for v in (X, Q))
    best, idx = torch.full((len(Q), k), -9., device=dev), torch.zeros((len(Q), k), dtype=torch.long, device=dev); Q = Q.to(dev); oq = Q.float().sum(1)
    for a in range(0, len(X), 40000):
        x = X[a:a + 40000].to(dev); s = Q.float() @ x.float().T
        if kind != "float": s = s / (oq[:, None] + x.float().sum(1)[None] - s)
        v, i = s.topk(k, 1); v, j = torch.cat([best, v], 1).topk(k, 1); idx = torch.cat([idx, i + a], 1).gather(1, j); best = v
    return best.cpu().numpy(), idx.cpu().numpy()
top_full = nearest("held", "float"); known = top_full[0][:, 0]; starts = [len(h) for h in half]; DEV = 2000; res = {}
rng = np.random.default_rng(0); saved = {}
for kind in ("none", "random question", "onebit", "conj", "fly", "random", "sae", "float"):
    ids = None if kind == "none" else rng.integers(len(C), size=(H, 8)) if kind == "random question" else nearest("half", kind)[1]
    if ids is not None: saved[kind] = ids[:, :8].tolist()
    P = cells(ids, full, starts); g = (0, 0) if ids is None else fit(P, DEV); test = P[:, 0] >= DEV; b = bits(P, *g); q = P[:, 0].astype(int); res[kind] = b
    near_copy = known[q] >= .85; new = known[q] < .7
    if kind == "none": boot = [rng.integers(DEV, H, H - DEV) for _ in range(300)]
    per = np.bincount(q, b, H); cnt = np.bincount(q, minlength=H); ref = np.bincount(q, res["none"], H)
    ci = np.percentile([((ref - per)[s].sum() / cnt[s].sum()) for s in boot], [2.5, 97.5])
    print(json.dumps(dict(found_by=kind, bits_per_word=round(b[test].mean(), 3), saved=round((res["none"] - b)[test].mean(), 3), ci=[round(x, 3) for x in ci], with_near_copy=round(b[test & near_copy].mean(), 3), without=round(b[test & new].mean(), 3), weights=g)), flush=True)
q = np.arange(DEV, H); print("tested", len(q), "questions; with a near copy", int((known[q] >= .85).sum()), "; without", int((known[q] < .7).sum()), f"; {time.time() - t0:.0f} s")
json.dump(dict(ids=saved, known=known.tolist()), open(out / "neighbours.json", "w"))
# Sending a whole question: name the nearest corpus question (which costs bits too) and then only what differs.
one = cells(top_full[1][:, :1], full, [0] * H); g = fit(one, DEV); a = np.bincount(one[:, 0].astype(int), -np.log2(one[:, 1]), H)[DEV:]; b = np.bincount(one[:, 0].astype(int), bits(one, *g), H)[DEV:]; name = math.log2(len(C))
print(json.dumps(dict(whole_question_bits=round(a.mean(), 1), given_nearest=round(b.mean(), 1), name_costs=round(name, 1), best_of_both=round((np.minimum(a, b + name) + 1).mean(), 1), worth_naming=round(float((b + name < a).mean()), 3))))
