"""Choose everything on one tuning set, score the other. study.py ENCODER CONTEXT LEARN SCORE  (LEARN, SCORE: powdermill, tutdev)"""
import ctypes, itertools, json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent / "field"), str(H.parent)]
import labels, live
from live import I, R, p
L = ctypes.CDLL(str(H / "rule/target/release/librule.dylib"))
val = lambda w, g: np.nan if (x := live.recognised(w, g)) is None else x
known = lambda w: ~np.isin(w, ["", "*"])


def evidence(Z, b, trust, fresh, stay, count):
    Z, b = np.ascontiguousarray(Z, np.float32), np.ascontiguousarray(b, np.float32); out = np.zeros(len(Z), np.int32); L.by_evidence(p(Z), I(len(Z)), I(Z.shape[1]), p(b), R(trust), R(fresh), R(stay), R(count), p(out)); return out


def basis(data, how):
    """Directions in which noise has variance 1, most telling first. Noise: from windows of one class ("labels"), or from windows two seconds apart ("time")."""
    T = np.concatenate([Y for w, Y in data]); T = T - T.mean(0); T = T.T @ T / len(T); D = []
    for w, Y in data:
        if how == "time": D.append((Y[2:] - Y[:-2]) / 2 ** .5)
        else:
            for c in set(w[known(w)]):
                q = Y[w == c]
                if len(q) > 4: D.append((q - q.mean(0)) * (len(q) / (len(q) - 1)) ** .5)
    W = np.concatenate(D); W = W.T @ W / len(W); d = len(W); W = .9 * W + .1 * np.trace(W) / d * np.eye(d)
    v, U = np.linalg.eigh(W); A = U / np.sqrt(v); l, Q = np.linalg.eigh(A.T @ T @ A); o = np.argsort(-l); return A @ Q[:, o], np.maximum(l[o] - 1, .02)


if __name__ == "__main__":
    who, learn, test = f"{sys.argv[1]} {float(sys.argv[2]):g}", sys.argv[3], sys.argv[4]; res = {}
    X = {k: [(w, np.load(live.V / k / who / f"{n}.npy")) for n, w in labels.recordings(k).items()] for k in (learn, test)}; F = np.concatenate([x for _, x in X[learn]]); P = F.mean(0), F.std(0) + 1e-9
    Y = {how: {k: [(w, live.ready(x, P, how)) for w, x in v] for k, v in X.items()} for how in ("past", "before")}; r = np.random.default_rng(0)
    def pick(name, tries):
        """tries: {setting: {set: function giving colours of a recording}}; the best on LEARN is scored on TEST."""
        S = {s: np.array([val(w, f(z)) for w, z in D[learn]]) for s, (f, D) in tries.items()}; s = max(S, key=lambda s: np.nanmean(S[s])); f, D = tries[s]; g = [f(z) for _, z in D[test]]; v = [val(w, a) for (w, _), a in zip(D[test], g)]
        res[name] = dict(setting=[str(x) for x in s], learn=float(np.nanmean(S[s])), scores=v, colours=float(np.mean([a.max() + 1 for a in g]))); print(f"{who:14} {learn[:6]}>{test[:6]} {name:32} learn {np.nanmean(S[s]):.3f} test {np.nanmean(v):.3f} colours {res[name]['colours']:5.1f} {s}", flush=True)
    def average(Dhow, tag=()):
        t = {}
        for how, D in Dhow.items():
            lim = np.quantile(np.concatenate([live.far(z @ z.T, r) for _, z in D[learn]]), live.PART[:6])
            for q, l in zip(live.PART, lim): t |= {(how, q, stay, rate): ((lambda z, l=l, a=stay, b=rate: live.means(z, l, a, b)), D) for stay in (0, .05, .1) for rate in (0, .05)}
        return t
    pick("averages", average(Y))
    t = {}
    for how, D in Y.items():
        N = {k: [(w, live.nearest(live.table(y))) for w, y in v] for k, v in D.items()}; lim = np.quantile(np.concatenate([live.far(y @ y.T, r) for _, y in D[learn]]), live.PART[:7])
        t |= {(how, q, votes, stay): ((lambda z, l=l, a=votes, b=stay: live.links(z, l, a, b)), N) for q, l in zip(live.PART, lim) for votes in (1, 5, 20) for stay in (0, .5, 2)}
    pick("exact links", t)
    for noise in ("time", "labels"):
        A, b = basis(Y["past"][learn], noise); t, u = {}, {}
        for m in (24, 96):
            D = {k: [(w, np.ascontiguousarray(y @ A[:, :m], np.float32)) for w, y in v] for k, v in Y["past"].items()}
            t |= {(m, *s): ((lambda z, m=m, s=s: evidence(z, b[:m], *s)), D) for s in itertools.product((.05, .15, .4, 1.), (-3, -1, 0, 1, 3), (0, 1, 3), (.1, 1.))}
            u[m] = {k: [(w, live.unit(z)) for w, z in v] for k, v in D.items()}
        pick(f"evidence, noise from {noise}", t); pick(f"averages, same numbers ({noise})", average(u))
    (H / "out").mkdir(exist_ok=True); (H / f"out/{who} {learn} {test}.json").write_text(json.dumps(res))
