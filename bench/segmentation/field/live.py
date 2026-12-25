"""Live colours of real field recordings: every window gets its final colour when it ends, from past sound only.
live.py --tune ENCODER CONTEXT   chooses settings on Powdermill and TUT 2017 development; tuned/ENCODER CONTEXT.json
live.py --freeze                 plan.json: settings, best context per encoder, code, rule
live.py --score KIND             scores a test set, once
live.py --report"""
import ctypes, hashlib, itertools, json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H), str(H.parent)]
import seg, labels
V = Path.home() / ".cache/fastscan-field/vectors"; B = ctypes.CDLL(str(seg.CACHE / "bridge/release/libbridge.dylib")); p = lambda a: a.ctypes.data_as(ctypes.c_void_p); I, R, D = ctypes.c_size_t, ctypes.c_float, ctypes.c_double
K = 20; PART = [.5, .7, .8, .9, .95, .98, .99, .995, .999]; LINK = list(itertools.product(PART, (1, 5, 20), (0, .5, 2, 8))); MEAN = list(itertools.product(PART, (0, .05, .1, .2), (0, .05, .2))); LOOSE = [.01, .05, .15, .3]; SEG = list(itertools.product([.8, .9, .95, .98, .99, .999], (.1, .3, 1.), (0, .3, 1., 3.)))
RULE = "Main score: recognised(), the correlation of same class and same colour over pairs of single-class windows at least 30 s apart, per recording, averaged per set. It replaced AMI after tuning runs and before any test recording was scored, because a clock that ignores the sound got 0.31 of AMI on streets where the best method got 0.33. AMI is reported beside it. A difference counts if its 95% bootstrap interval over recordings leaves out 0. One setting for all sets, chosen on the mean of the two tuning sets."
unit = lambda X: X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


def prior(who):
    """Average and spread of the encoder on the tuning recordings, known before any live recording starts."""
    X = np.concatenate([np.load(f) for k in labels.SETS["tune"] for f in sorted((V / k / who).glob("*.npy"))]); return X.mean(0), X.std(0) + 1e-9


def ready(X, P, how):
    """Rows centred by the average known beforehand ("before"), or by that average blended with the recording's own past ("past")."""
    if X.shape[1] == 40: X, P = X / P[1], (P[0] / P[1], None)  # the spectrum's numbers have different units
    if how == "before": return unit(X - P[0]).astype(np.float32)
    c = np.cumsum(X, 0) - X; return unit(X - (P[0] * 60 + c) / (60 + np.arange(len(X)))[:, None]).astype(np.float32)


def codes(Y, how):
    if how == "fly": return np.ascontiguousarray(seg.fly(Y))
    out = np.zeros((len(Y), 256), np.uint8); Y = np.ascontiguousarray(Y); B.dense(p(Y), I(len(Y)), I(Y.shape[1]), ctypes.c_bool(False), p(out)); return out


def table(Z):
    """Similarity of every row to every earlier one: cosine for vectors, Jaccard for codes."""
    if Z.dtype == np.uint8: b = np.unpackbits(Z, axis=1).astype(np.float32); s = b @ b.T; return s / (320 - s)
    return Z @ Z.T


def nearest(S):
    n = len(S); S = np.where(np.tri(n, k=-1, dtype=bool), S, -9).astype(np.float32); k = min(K, n); j = np.argpartition(-S, k - 1, 1)[:, :k]; s = np.take_along_axis(S, j, 1); o = np.argsort(-s, 1, kind="stable"); j, s = np.take_along_axis(j, o, 1), np.take_along_axis(s, o, 1); j[s < -8] = -1
    pad = lambda a, v: np.ascontiguousarray(np.pad(a, ((0, 0), (0, K - k)), constant_values=v)); return pad(j.astype(np.int32), -1), pad(s, -9)


def far(S, r):
    n = len(S); a, b = r.integers(0, n, (2, 20000)); ok = abs(a - b) >= 30; return S[a[ok], b[ok]]


def links(N, least, votes, stay): j, s = N; out = np.zeros(len(j), np.int32); B.by_links(p(j), p(s), I(len(j)), I(K), I(votes), R(least), R(stay), p(out)); return out
def means(Y, least, stay, rate): Y = np.ascontiguousarray(Y); out = np.zeros(len(Y), np.int32); B.by_means(p(Y), I(len(Y)), I(Y.shape[1]), R(least), R(stay), R(rate), p(out)); return out


def tree(Y, least):
    """BIRCH with one flat level, row by row, without the true number of groups: a row joins the nearest centroid if the group's radius stays
    within sqrt((1 - least) / 2), or starts a new group. Same groups as scikit-learn's Birch with unlimited branching (checked)."""
    n, d = Y.shape; T, N, C, k, out = np.zeros((n, d)), np.zeros(n), np.zeros((n, d)), 0, np.zeros(n, np.int64); q = np.zeros(n); Y = Y.astype(np.float64)
    for i in range(n):
        if k:
            j = int(np.argmin(q[:k] - 2 * (C[:k] @ Y[i]))); t = T[j] + Y[i]; m = N[j] + 1; c = t / m; e = c @ c
            if 1 - e <= max(1e-6, (1 - least) / 2): T[j], N[j], C[j], q[j], out[i] = t, m, c, e, j; continue
        T[k], N[k], C[k], q[k], out[i] = Y[i], 1, Y[i], Y[i] @ Y[i], k; k += 1
    return out


def settle(g, k): return g if k < 2 else np.array([np.bincount(g[max(0, i - k + 1):i + 1]).argmax() for i in range(len(g))])


def offline(S, settings):
    """fastscan's grouping of the whole recording at once, for comparison: it sees the future."""
    class sim: N = len(S); pairs = staticmethod(lambda a, b: S[a, b]); block = staticmethod(lambda i, j=None: S[i].copy() if j is None else S[np.ix_(i, j)])
    t = {q: max(seg.level(sim, q, 5), 1e-3) for q in {s[0] for s in settings}}; a, b, v = seg.links(sim, min(t.values()), 5); return {s: seg.colour(sim.N, a[v >= t[s[0]]], b[v >= t[s[0]]], v[v >= t[s[0]]], t[s[0]], *s[1:]) for s in settings}


def recognised(w, g, gap=30):
    """Is a sound that returns recognised? Over all pairs of single-class windows at least `gap` seconds apart: the correlation (phi) between
    "same class" and "same colour". 0 for chance, for one colour and for ever-new colours; 1 is perfect. None if a recording has too few pairs."""
    at = np.flatnonzero(~np.isin(w, ["", "*"])); c = np.unique(w[at].astype(str), return_inverse=True)[1]; h = np.asarray(g)[at]; a, b = np.nonzero(np.triu(at[None] - at[:, None] >= gap)); x, y = c[a] == c[b], h[a] == h[b]
    if x.sum() < 100 or (~x).sum() < 100: return None
    return 0. if y.all() or not y.any() else float(np.corrcoef(x, y)[0, 1])


def ami(w, g):
    ok = ~np.isin(w, ["", "*"]); return seg.ami(w[ok].astype(str), g[ok])


def full(w, g):
    r = labels.returns(w); ok = ~np.isin(w, ["", "*"]); n = r.sum(); return dict(score=recognised(w, g), ami=ami(w, g), returns=seg.ami(w[r].astype(str), g[r]) if n >= 10 and len(set(w[r])) > 1 else None, with_background=seg.ami(w[w != "*"].astype(str), g[w != "*"]), colours=len(set(g[ok])), classes=len(set(w[ok])))


def tune(who):
    value = lambda w, g: np.nan if (x := recognised(w, g)) is None else x
    P = prior(who); r = np.random.default_rng(0); Q = {}; data = []
    for k in labels.SETS["tune"]:
        for n, w in labels.recordings(k).items():
            X = np.load(V / k / who / f"{n}.npy")
            for how in ("before", "past"):
                Y = ready(X, P, how); C, F = codes(Y, "dense"), codes(Y, "fly")
                for what, Z in (("exact", Y), ("dense", C), ("fly", F)): S = table(Z); Q.setdefault((how, what), []).append(far(S, r)); data.append((k, n, w, how, what, Y if what == "exact" else None, nearest(S), S if what == "dense" and how == "before" else None))
    T = {h: dict(zip(LOOSE + PART, np.quantile(np.concatenate(v), LOOSE + PART).round(4).tolist())) for h, v in Q.items()}; res = {}
    def add(m, how, s, k, v): res.setdefault(m, {}).setdefault((how, *s), {}).setdefault(k, []).append(v)
    for k, n, w, how, what, Y, N, S in data:
        t = T[how, what]
        for s in LINK: add({"exact": "exact links", "dense": "fastscan", "fly": "fastscan, fly_f32"}[what], how, s, k, value(w, links(N, t[s[0]], *s[1:])))
        if S is not None:
            for s, g in offline(S, SEG).items(): add("fastscan, offline", how, s, k, value(w, g))
        if what == "exact":
            for q in LOOSE + PART:  # BIRCH chose the loosest limit of PART every time, so it gets looser ones
                g = tree(Y, t[q])
                for m in (1, 3, 5, 9): add("BIRCH", how, (q, m), k, value(w, settle(g, m)))
            for s in MEAN: add("running averages", how, s, k, value(w, means(Y, t[s[0]], *s[1:])))
    out = {}
    for m, v in res.items():
        mean = {s: np.mean([np.nanmean(x) for x in a.values()]) for s, a in v.items()}; b = max(mean, key=mean.get); what = {"fastscan": "dense", "fastscan, offline": "dense", "fastscan, fly_f32": "fly"}.get(m, "exact"); out[m] = dict(how=b[0], part=b[1], least=T[b[0], what].get(b[1]), rest=b[2:], tuning=float(mean[b]), sets={k: float(np.nanmean(x)) for k, x in v[b].items()}); print(f"{who:18} {m:20} {b} {mean[b]:.3f} {out[m]['sets']}", flush=True)
    (H / "tuned").mkdir(exist_ok=True); (H / f"tuned/{who}.json").write_text(json.dumps(out, indent=1))


CODE = lambda: {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in (H / "live.py", H / "labels.py", H / "embed.py", H / "models.py", H.parent / "seg.py", H.parent / "pretrained/bridge/src/lib.rs", H.parents[2] / "src/encode.rs", H.parents[2] / "src/alike.rs")}
LIVE = ("fastscan", "exact links", "running averages", "BIRCH")


def freeze():
    assert not (H / "plan.json").exists(), "already frozen"; T = {f.stem: json.loads(f.read_text()) for f in (H / "tuned").glob("*.json")}; best = {}
    for who, t in T.items():
        n = who.rsplit(" ", 1)[0]; m = np.mean([t[x]["tuning"] for x in LIVE])
        if n not in best or m > best[n][0]: best[n] = (m, who)
    enc = {n: dict(vectors=w, settings=T[w]) for n, (m, w) in best.items()}; main = max(enc, key=lambda n: enc[n]["settings"]["fastscan"]["tuning"]); top = max(((n, m) for n in enc for m in LIVE[1:]), key=lambda x: enc[x[0]]["settings"][x[1]]["tuning"])
    (H / "plan.json").write_text(json.dumps(dict(rule=RULE, code=CODE(), encoder=main, best_rival=top, encoders=enc), indent=1)); print("encoder:", main, "| best rival on tuning:", top, "|", {n: (e["vectors"], *(round(e["settings"][m]["tuning"], 3) for m in LIVE)) for n, e in enc.items()})


def colours(X, P, s):
    """Every method's colours for one recording, with the frozen settings."""
    out = {}
    for m, a in s.items():
        Y = ready(X, P, a["how"])
        if m == "running averages": out[m] = means(Y, a["least"], *a["rest"])
        elif m == "BIRCH": out[m] = settle(tree(Y, a["least"]), *a["rest"])
        elif m == "exact links": out[m] = links(nearest(table(Y)), a["least"], *a["rest"])
        elif m == "fastscan, offline": q = (a["part"], *a["rest"]); out[m] = offline(table(codes(Y, "dense")), [q])[q]
        else:
            C = codes(Y, "fly" if "fly" in m else "dense"); out[m] = links(nearest(table(C)), a["least"], *a["rest"])
            if m == "fastscan": n = len(C); j, v = np.zeros((n, K), np.int32), np.zeros((n, K), np.float32); B.earlier(p(C), I(n), I(K), D(a["least"]), ctypes.c_bool(False), p(j), p(v)); out["fastscan, live index"] = links((j, v), a["least"], *a["rest"])
    return out


def score(kind, dry=False):
    plan = json.loads((H / "plan.json").read_text()); assert plan["code"] == CODE(), "the code changed after the freeze"; o = H / f"results/{kind}.json"; assert dry or not o.exists(), "already scored"; res = {}
    from sklearn.cluster import KMeans
    for e, v in plan["encoders"].items():
        P = prior(v["vectors"])
        for n, w in labels.recordings(kind).items():
            X = np.load(V / kind / v["vectors"] / f"{n}.npy"); G = colours(X, P, v["settings"]); G["k-means, told the number"] = KMeans(len(set(w) - {"", "*"}), n_init=3, random_state=0).fit_predict(ready(X, P, "before"))
            if e == plan["encoder"]: G["a new colour each minute"] = np.arange(len(w)) // 60
            for m, g in G.items(): res.setdefault(e, {}).setdefault(m, {})[n] = full(w, g)
    if not dry: o.parent.mkdir(exist_ok=True); o.write_text(json.dumps(res, indent=1))
    report(kind, res, plan)


def ci(x): r = np.random.default_rng(0); lo, hi = np.quantile(x[r.integers(0, len(x), (20000, len(x)))].mean(1), [.025, .975]); return f"{x.mean():+.3f} ({lo:+.3f} to {hi:+.3f})"


def report(kind, res, plan):
    a = lambda e, m, q="score": np.array([r[q] for r in res[e][m].values()], float); E = plan["encoder"]; keep = ~np.isnan(np.array([r["score"] for r in res[E]["fastscan"].values()], float)); full_a = a; a = lambda e, m, q="score": full_a(e, m, q)[keep]; ms = [m for m in res[E] if m != "a new colour each minute"]; print(f"\n== {kind}, {len(a(E, 'fastscan'))} recordings\n{'encoder':14}" + "".join(f"{m[:22]:>24}" for m in ms))
    for e in sorted(res, key=lambda e: -a(e, "fastscan").mean()): print(f"{e:14}" + "".join(f"{a(e, m).mean():24.3f}" for m in ms))
    print("a new colour each minute", round(a(E, "a new colour each minute").mean(), 3), "| colours", {m: round(a(E, m, 'colours').mean(), 1) for m in ms}, "| classes", round(a(E, "fastscan", "classes").mean(), 1), "| returns only", {m: round(float(np.nanmean(a(E, m, 'returns'))), 3) for m in ms})
    print("AMI:", {m: round(a(E, m, "ami").mean(), 3) for m in [*ms, "a new colour each minute"]})
    for m in [m for m in ms if m != "fastscan"] + ["a new colour each minute"]: print(f"  {E}: fastscan minus {m:26} {ci(a(E, 'fastscan') - a(E, m))}")
    e, m = plan["best_rival"]; print(f"  fastscan with {E} minus best rival, {m} with {e}: {ci(a(E, 'fastscan') - a(e, m))}")
    for e in res:
        if e != E: print(f"  fastscan: {E} minus {e:14} {ci(a(E, 'fastscan') - a(e, 'fastscan'))}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "--tune": tune(f"{a[1]} {float(a[2]):g}")
    elif a[0] == "--freeze": freeze()
    elif a[0] == "--score": score(a[1], "--dry" in a)
    else: [report(f.stem, json.loads(f.read_text()), json.loads((H / "plan.json").read_text())) for f in sorted((H / "results").glob("*.json"))]
