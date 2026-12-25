"""Every rule and setting on every tuning recording. grid.py ENCODER CONTEXT > out/grid ENCODER CONTEXT.json : {rule: {setting: {set: [scores]}}}"""
import ctypes, itertools, json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent / "field"), str(H.parent)]
import labels, live
from sklearn.cluster import KMeans
from live import I, p
L = ctypes.CDLL(str(H / "rule/target/release/librule.dylib")); L.recognised.restype = ctypes.c_double


def group(G, rule, s, prior, on=True):
    s, prior = np.array(list(s) + [0.] * (4 - len(s)), float), np.array(prior, float); out = np.zeros(len(G), np.int32); L.group(p(G), I(len(G)), ctypes.c_int(rule), p(s), p(prior), ctypes.c_bool(on), p(out)); return out


def score(c, g): return L.recognised(p(c), p(np.ascontiguousarray(g, np.int32)), I(len(c)), I(30))
def classes(w): u = sorted(set(w) - {"", "*"}); return np.array([u.index(x) if x in u else -1 for x in w], np.int32)


def scale(Gs, r):
    """Prior from unlabelled tuning recordings: mean cosine two rows apart, mean and deviation 30 or more apart."""
    f = np.concatenate([live.far(G, r) for G in Gs]); return [float(np.mean([np.diagonal(G, -2).mean() for G in Gs])), float(f.mean()), float(f.std())]


RULES = {
    "averages": (0, None), "averages, own limit": (1, list(itertools.product((0, .5, 1, 1.5, 2, 2.5, 3, 4), (0, .3, 1)))),
    "own limit, doubtful out": (5, list(itertools.product((0, .25, .5, .75, 1, 1.5, 2), (0, .3), (.25, .5, 1, 2)))),
    "own limit, several each": (6, [(a, s, b) for a in (.5, 1, 1.5, 2, 3) for s in (0, .3) for b in (0, .25, .5, 1, 1.5, 2) if b < a]),
    "size-aware limit": (2, list(itertools.product((.2, .3, .4, .5, .6, .7, .8), (0, .05), (.1, .3, 1)))),
    "own scale per group": (3, list(itertools.product((0, .5, 1, 1.5, 2, 2.5, 3, 4), (0, .3, 1), (10, 50)))),
    "evidence, live": (4, list(itertools.product((-4, -2, -1, 0, 1, 2, 4), (0, 1, 3), (.03, .1, .3, 1), (.1, .25, .5, 1))))}


def main(who):
    res = {}
    def add(m, s, k, v): res.setdefault(m, {}).setdefault(json.dumps(s), {}).setdefault(k, []).append(v)
    r = np.random.default_rng(0); P = live.prior(who); D = {h: [] for h in ("past", "before")}
    for k in labels.SETS["tune"]:
        for n, w in labels.recordings(k).items():
            X = np.load(live.V / k / who / f"{n}.npy")
            for h in D: Y = live.ready(X, P, h); (h == 'past') and add('HINDSIGHT k-means, told number', 0, k, score(classes(w), KMeans(len(set(w) - {'', '*'}), n_init=3, random_state=0).fit_predict(Y))); D[h].append((k, classes(w), np.ascontiguousarray(Y @ Y.T, np.float32)))
    for h, v in D.items():
        Gs = [G for _, _, G in v]; pr = scale(Gs, r); lim = np.quantile(np.concatenate([live.far(G, r) for G in Gs]), live.PART[:7])
        for k, c, G in v:
            for q, l in zip(live.PART, lim):
                for a in (0, .05, .1): add("averages", (h, q, a), k, score(c, group(G, 0, (l, a), pr)))
            N = live.nearest(G)
            for q, l in zip(live.PART, lim):
                for votes in (1, 5, 20):
                    for stay in (0, .5, 2): add("exact links", (h, q, votes, stay), k, score(c, live.links(N, l, votes, stay)))
            if h == "before": continue
            for m, (i, S) in RULES.items():
                for s in S or (): add(m, (h, *s), k, score(c, group(G, i, s, pr)))
            for s in RULES["evidence, live"][1]: add("evidence, fixed scale", (h, *s), k, score(c, group(G, 4, s, pr, False)))
    (H / f"out/grid {who}.json").write_text(json.dumps(res))


if __name__ == "__main__": main(f"{sys.argv[1]} {float(sys.argv[2]):g}")
