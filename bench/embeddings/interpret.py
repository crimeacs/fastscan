"""Can one word say when a bit is on? The word is chosen on 40,000 corpus questions and tested on 8,000 held-out ones.
This is a stand-in for asking people. Usage: interpret.py OUT"""
import collections, json, pathlib, re, sys, numpy as np
out = pathlib.Path(sys.argv[1]); T = json.load(open(out / "texts.json")); words = lambda t: set(re.findall(r"\w+", t.lower())); n = 40_000
train, test = [words(t) for t in T["corpus"][:n]], [words(t) for t in T["held"]]
vocab = [w for w, c in collections.Counter(w for t in train for w in t).items() if c >= 40]; at = {w: k for k, w in enumerate(vocab)}
def matrix(S):
    M = np.zeros((len(S), len(vocab)), "float32")
    for r, t in enumerate(S):
        for w in t:
            if w in at: M[r, at[w]] = 1
    return M
W, V = matrix(train), matrix(test)
def phi(A, B):   # correlation of two on/off columns
    a, b = A - A.mean(0), B - B.mean(0); return (a.T @ b) / (np.sqrt((a * a).sum(0))[:, None] * np.sqrt((b * b).sum(0))[None] + 1e-9)
rng = np.random.default_rng(0); print(len(vocab), "words")
for tag in ("onebit", "conj", "fly", "random", "sae", "sae shuffled"):
    get = lambda name, m: np.unpackbits(np.fromfile(out / f"{name}.1024.{tag.split()[0]}.rows", np.uint8, count=m * 256).reshape(m, 256), axis=1, bitorder="little").astype("float32")
    A, B = get("corpus", n), get("held", len(test))
    if "shuffled" in tag: A, B = A[rng.permutation(n)], B[rng.permutation(len(B))]
    if tag == "onebit": A, B = A[:, :1024], B[:, :1024]
    live = (A.sum(0) >= 20) & (B.sum(0) >= 5); A, B = A[:, live], B[:, live]
    P = phi(A, W); best = np.abs(P).argmax(1); sign = np.sign(P[np.arange(len(best)), best])
    a, b = B - B.mean(0), V[:, best] - V[:, best].mean(0); q = sign * (a * b).sum(0) / (np.sqrt((a * a).sum(0) * (b * b).sum(0)) + 1e-9)
    top = np.argsort(-q)[[0, len(q) // 20, len(q) // 4, len(q) // 2]]
    print(json.dumps(dict(code=tag, bits=int(live.sum()), median=round(float(np.median(q)), 3), over03=round(float((q > .3).mean()), 3), over05=round(float((q > .5).mean()), 3), examples=[f"{vocab[best[k]]} {q[k]:.2f}" for k in top])), flush=True)
