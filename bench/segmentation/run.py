"""run.py DOMAIN : tunes every method on the tuning recordings, scores the test recordings once, writes results/DOMAIN.json"""
import itertools, json, sys
import numpy as np, seg, domains
from seg import cpu

PARTS = [.7, .8, .9, .95, .98, .99, .995, .999, .9999]; RES = [.1, .3, 1.]; SWITCH = [0, .3, 1., 3.]


def make(feat, bits):
    kind, X = feat
    if kind == "bits": return seg.Bits(X)
    if bits: return seg.Bits(seg.fly(X) if kind == "vec" else seg.oph(X))
    return seg.Cosine(X) if kind == "vec" else seg.Jaccard(X)


def score(rec, g):
    n = lambda v: len(set(v)); c = rec["centres"]; tb, fb = seg.edges(rec["truth"], c, rec["breaks"]), seg.edges(g, c, rec["breaks"])
    out = dict(ami=seg.ami(rec["truth"], g), f1=seg.boundary_f1(tb, fb, rec["tol"]), groups=n(g[g > 0]), true_groups=n(rec["truth"]), changes=len(fb), true_changes=len(tb))
    if "on" in rec: out["der"] = der(rec, g)
    return out


def der(rec, g):
    """Diarization error in 10 ms frames, no collar, overlap counted, speech regions given."""
    from scipy.optimize import linear_sum_assignment
    on = rec["on"]; c = rec["centres"]; at = np.flatnonzero(on.any(0)); j = np.searchsorted((c[1:] + c[:-1]) / 2, at / 100); hyp = np.unique(g, return_inverse=True)[1][j]; K = hyp.max() + 1
    M = np.stack([np.bincount(hyp, on[s, at], K) for s in range(len(on))]); r, k = linear_sum_assignment(-M); total = on[:, at].sum(); return float(1 - M[r, k].sum() / total)


def grid(rec, sim, near, far=None):
    ts = {p: max(seg.level(sim, p, near), 1e-3) for p in PARTS}; a, b, v = seg.links(sim, min(ts.values()), near, far); out = {}
    for p, r in itertools.product(PARTS, RES):
        ok = v >= ts[p]
        for s in SWITCH: out[p, r, s] = seg.ami(rec["truth"], seg.colour(sim.N, a[ok], b[ok], v[ok], ts[p], r, s))
    return out


def standard_method(domain, rec):
    """{setting: groups} of the usual method without labels for this kind of data."""
    from sklearn.cluster import KMeans, AgglomerativeClustering
    if "voice model" in rec["feats"]:
        X = rec["feats"]["voice model"][1]; return {t: AgglomerativeClustering(None, metric="cosine", linkage="average", distance_threshold=t).fit_predict(X) + 1 for t in np.arange(.5, 1.2, .05).round(2)}
    if "DNA" in domain:
        k = 12; x = rec["view"][1]; big = domains.chr21() if domain == "human DNA" else x; km = domains.kmers(domains.CODE[big], k); count = np.bincount(km[km >= 0], minlength=4**k)
        own = domains.kmers(domains.CODE[x], k); f = np.where(own >= 0, np.log1p(count[own.clip(0)]), 0); s = np.r_[0, np.cumsum(f)]; w = int(2 * rec["centres"][0]); a = (rec["centres"] - w / 2).astype(int); m = (s[a + w - k + 1] - s[a]) / (w - k)
        return {t: (m > t) + 1 for t in np.arange(.5, 6, .25).round(2)}
    if domain == "earthquakes":
        _, x, rate = rec["view"]; from scipy.ndimage import uniform_filter1d as mean; e = np.gradient(x) ** 2; q = mean(e, 20) / (mean(e, 600) + 1e-9); q = np.array([q[int((c - 6) * 20):int((c + 6) * 20)].max() for c in rec["centres"]]); return {t: (q > t) + 1 for t in (2, 3, 4, 5, 6, 8, 10, 12, 15)}
    kind, X = next(iter(rec["feats"].values()))
    if kind == "set":
        from sklearn.decomposition import TruncatedSVD; from sklearn.feature_extraction.text import TfidfTransformer; from sklearn.preprocessing import normalize
        A = TfidfTransformer().fit_transform(seg.Jaccard(X).A); X = normalize(TruncatedSVD(min(50, min(A.shape) - 1), random_state=0).fit_transform(A))
    return {k: KMeans(min(k, len(X)), n_init=3, random_state=0).fit_predict(X) + 1 for k in (2, 3, 4, 5, 6, 8, 12, 18, 25)}


def chance(rec):
    truth = rec["truth"]; n = len(truth); r = np.random.default_rng(0); m = 1 + (truth[1:] != truth[:-1]).sum(); k = len(set(truth)); codes = np.unique(truth, return_inverse=True)[1]
    even = np.minimum(np.arange(n) * m // n, m - 1) % k + 1; sh = [score(rec, np.roll(codes, int(s)) + 1) for s in r.integers(n // 10, n - n // 10, 20)]
    return {"equal-length segments": score(rec, even), "true segments, shifted in time": {q: float(np.mean([s[q] for s in sh])) for q in sh[0]}}


STANDARD = {"meetings": "voice model + average linkage", "two voices": "voice model + average linkage", "overlapped voices": "voice model + average linkage", "earthquakes": "short over long energy (STA/LTA)", "code languages": "TF-IDF + k-means", "code projects": "TF-IDF + k-means", "server logs": "TF-IDF + k-means", "plays": "TF-IDF + k-means", "human DNA": "word counts (as WindowMasker)", "bacterial DNA": "word counts (as WindowMasker)"}


def main(domain):
    D = domains.DOMAINS[domain]; near = D["near"]; load = lambda n: domains.record(domain, n); start = cpu()
    tune = [load(n) for n in D["tune"]]; test = [load(n) for n in D["test"]]; feats = list(tune[0]["feats"]); variants = {}
    for f in feats:
        ready = tune[0]["feats"][f][0] == "bits"; variants[f"fastscan: {f}"] = (f, True, None)
        if not ready: variants[f"no fingerprints: {f}"] = (f, False, None)
    variants[f"neighbours in time only: {feats[0]}"] = (feats[0], True, near + 6)
    out = dict(domain=domain, title=D["title"], win=D["win"], hop=D["hop"], tune=D["tune"], test=D["test"], unit=test[0]["unit"], methods={}, check={})
    for name, (f, bits, far) in variants.items():
        gs = [grid(r, make(r["feats"][f], bits), near, far) for r in tune]; best = max(gs[0], key=lambda k: np.mean([g[k] for g in gs])); rows = {}; used = 0
        for r, n in zip(test, D["test"]):
            t0 = cpu(); g, t = seg.segment(make(r["feats"][f], bits), near, *best, far=far); used += cpu() - t0; rows[n] = score(r, g) | dict(threshold=float(t))
        out["methods"][name] = dict(setting=best, tuning=float(np.mean([g[best] for g in gs])), test=rows, cpu=used / sum(r["amount"] for r in test)); print(f"{domain:14} {name:42} {best} tune {out['methods'][name]['tuning']:.3f} test {np.mean([v['ami'] for v in rows.values()]):.3f}", flush=True)
    sm = [{k: seg.ami(r["truth"], g) for k, g in standard_method(domain, r).items()} for r in tune]; best = max(sm[0], key=lambda k: np.mean([s[k] for s in sm])); label = "standard: " + STANDARD.get(domain, "k-means")
    out["methods"][label] = dict(setting=[float(best)], tuning=float(np.mean([s[best] for s in sm])), test={n: score(r, standard_method(domain, r)[best]) for n, r in zip(D["test"], test)})
    ch = {n: chance(r) for n, r in zip(D["test"], test)}
    for c in ("equal-length segments", "true segments, shifted in time"): out["methods"]["chance: " + c] = dict(test={n: ch[n][c] for n in ch})
    # Do groups stay the same when another recording is added?
    f = feats[0]; best = out["methods"][f"fastscan: {f}"]["setting"]; both = test if len(test) > 1 else test + tune
    for i, r in enumerate(both[:6]):
        o = both[(i + 1) % len(both)]; A, B = r["feats"][f], o["feats"][f]; X = (A[0], np.concatenate([A[1], B[1]]) if A[0] != "set" else A[1] + B[1]); n = len(r["centres"])
        alone, _ = seg.segment(make(A, True), near, *best); joint = seg.segment(make(X, True), near, *best)[0][:n]
        out["check"][str(i)] = dict(same=seg.ami(alone, joint), alone=seg.ami(r["truth"], alone), joint=seg.ami(r["truth"], joint))
    out["cpu_all"] = cpu() - start; (seg.HERE / "results").mkdir(exist_ok=True); (seg.HERE / f"results/{domain}.json").write_text(json.dumps(out, indent=1)); return out


def table(o):
    print(f"\n{o['title']}  (test: {len(o['test'])} recordings)")
    for m, v in o["methods"].items():
        q = lambda k: np.mean([r[k] for r in v["test"].values()]); d = f"  error {q('der'):.2f}" if "der" in next(iter(v["test"].values())) else ""
        print(f"  {m:46} agreement {q('ami'):6.3f}  boundaries {q('f1'):.2f}  groups {q('groups'):6.1f} of {q('true_groups'):.1f}  changes {q('changes'):6.0f} of {q('true_changes'):.0f}{d}" + (f"  cpu {v['cpu']:.1f}s/{o['unit'][:-1] if o['unit']=='hours' else o['unit']}" if "cpu" in v else ""))
    print("  groups after adding another recording:", {k: {a: round(b, 2) for a, b in v.items()} for k, v in o["check"].items()})


if __name__ == "__main__": table(main(sys.argv[1]))
