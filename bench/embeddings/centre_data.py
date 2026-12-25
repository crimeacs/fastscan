"""Vectors, wanted pairs and changes for the centring study. Usage: centre_data.py EMB_DIR LLM_CACHE CODE.f32 OUT"""
import pathlib, sys, numpy as np
emb, llm, code, out = map(pathlib.Path, sys.argv[1:]); rng = np.random.default_rng(0); N = 20_000
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
def near(x):  # each row's nearest other row by cosine, as sorted unique pairs
    x = unit(x); best = np.concatenate([(lambda s, a: (s.__setitem__((np.arange(len(s)), a + np.arange(len(s))), -9), s.argmax(1))[1])(x[a:a + 2000] @ x.T, a) for a in range(0, len(x), 2000)])
    i = np.arange(len(x)); return np.unique(np.stack([np.minimum(i, best), np.maximum(i, best)], 1), axis=0)
def change(name, m, s=None, u=None):
    d = len(m); np.concatenate([m, np.ones(d) if s is None else s, [] if u is None else u.ravel()]).astype("float32").tofile(out / f"{name}.f32")
def save(name, x, same=None):
    x = x.astype("float32"); d = x.shape[1]; x.tofile(out / f"{name}.{d}.vec"); m = x.mean(0, dtype="float64"); z = x - m
    near(x).astype("uint32").tofile(out / f"{name}-near.u32"); near(z).astype("uint32").tofile(out / f"{name}-nearcentred.u32")
    if same is not None: same.astype("uint32").tofile(out / f"{name}-same.u32")
    o = out / name; o.mkdir(exist_ok=True); w, u = np.linalg.eigh(np.cov(z[:, :].T)); u = u[:, ::-1].T; w = w[::-1]
    p = f"{name}/"
    change(p + "none", 0 * m); change(p + "mean", m); change(p + "level", np.full(d, m.mean()))
    big = np.argsort(-abs(m)); k = np.zeros(d); k[big[:8]] = m[big[:8]]; change(p + "mean8", k); change(p + "meanrest", m - k)
    change(p + "scale", 0 * m, 1 / z.std(0)); change(p + "meanscale", m, 1 / z.std(0))
    for r in (1, 4, 16): change(p + f"mean-top{r}", m, None, u[:r])
    for size in (10, 30, 100, 300, 1000, 3000):
        for seed in range(3): change(p + f"mean{size}_{seed}", x[rng.choice(len(x), size, replace=False)].mean(0))
    s = np.sort(abs(m))[::-1] ** 2; L = np.linalg.norm(x, axis=1); print(f"{name:10} dims {d} | mean length / typical row {np.linalg.norm(m) / np.sqrt((L**2).mean()):.3f} | uniform part of it {abs(m.mean()) * d**.5 / np.linalg.norm(m):.3f} | top 8 dims hold {s[:8].sum() / s.sum():.2f} | top direction holds {w[0] / w.sum():.3f} of the rest", flush=True)
    return m
lab = np.fromfile(emb / "labels.u32", "uint32").reshape(-1, 3); same = lab[lab[:, 2] == 1][:, :2]
q = np.fromfile(emb / "qwen.1024.f32", "float32").reshape(-1, 1024); mq = save("qwen", q, same)
save("gemma", np.fromfile(emb / "gemma.768.f32", "float32").reshape(-1, 768), same)
for n in ("emb", "resid", "gate", "out"):
    x = np.fromfile(llm / f"{n}.1024.f32", "float32").reshape(-1, 1024); save(n, x[np.sort(rng.choice(len(x), N, replace=False))])
save("mistral", np.load(llm / "emb/mistralai__Ministral-3-8B-Base-2512.20000.npy").astype("float32"))
# Wrong and mixed means: questions with C programs, by the same model.
c = np.fromfile(code, "float32").reshape(-1, 1024); mc = c.mean(0); print("cosine of the two means", float(mq @ mc / np.linalg.norm(mq) / np.linalg.norm(mc)))
change("qwen/code", mc); half = q[:N // 2]; h1, h2 = half.mean(0), q[N // 2:].mean(0); change("qwen/firsthalf", h1); change("qwen/secondhalf", h2)
k = min(len(c), N // 2); mix = np.concatenate([half[:k], c[:k]]); s = same[(same < k).all(1)]
save("mixed", mix, s); change("mixed/questions", half[:k].mean(0)); change("mixed/code", c[:k].mean(0))
