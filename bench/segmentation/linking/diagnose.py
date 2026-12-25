"""Where live grouping loses its score, on the tuning recordings only (Powdermill, TUT development). diagnose.py [ENCODER CONTEXT]"""
import sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent / "field"), str(H.parent)]
import json, labels, live
who = sys.argv[1] if len(sys.argv) > 1 else "sl-BEATs 1.5"; P = live.prior(who); T = json.loads((H.parent / f"field/tuned/{who}.json").read_text())
val = lambda w, g: np.nan if (x := live.recognised(w, g)) is None else x
known = lambda w: ~np.isin(w, ["", "*"])


def auc(pos, neg):
    a = np.concatenate([pos, neg]); r = np.empty(len(a)); r[np.argsort(a, kind="stable")] = np.arange(1, len(a) + 1); return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def pairs(w, gap=30):
    at = np.flatnonzero(known(w)); a, b = np.nonzero(np.triu(at[None] - at[:, None] >= gap)); a, b = at[a], at[b]; return a, b, w[a] == w[b]


def best_pair(s, y):
    """Best correlation any single threshold on pair similarity can reach, with no grouping."""
    return max(np.corrcoef(y, s >= t)[0, 1] for t in np.quantile(s, [.3, .5, .6, .7, .8, .85, .9, .93, .95, .97, .98, .99, .995]))


def oracle(Y, w, gap=0):
    """Nearest true-class average of earlier windows; a class's first window is given. What the vectors allow with known labels."""
    S, g = {}, np.full(len(w), -1); ids = {c: i for i, c in enumerate(sorted(set(w[known(w)])))}
    for i in np.flatnonzero(known(w)):
        if w[i] in S: g[i] = ids[max(S, key=lambda c: S[c] @ Y[i] / np.linalg.norm(S[c]))]
        else: g[i] = ids[w[i]]
        S[w[i]] = S.get(w[i], 0) + Y[i]
    return g


def grown(Y, w, k, r, tries=4000):
    """AUC of same against different class for one window against the average of k windows of one class, all 30 s or more away."""
    at = np.flatnonzero(known(w)); C = {c: np.flatnonzero(w == c) for c in set(w[at])}; pos, neg = [], []
    for i in r.choice(at, min(tries, 5 * len(at))):
        c = r.choice(list(C)); q = C[c]; q = q[abs(q - i) >= 30]
        for c2, out in ((w[i], pos), (c, neg)):
            if out is neg and c2 == w[i]: continue
            q = C[c2]; q = q[abs(q - i) >= 30]
            if len(q) >= 10: m = Y[r.choice(q, k, replace=False)].sum(0); out.append(m @ Y[i] / np.linalg.norm(m))
    return auc(np.array(pos), np.array(neg)) if len(pos) > 30 and len(neg) > 30 else np.nan


def mistakes(w, g):
    """Share of single-class windows that: repeat a class in a colour new or foreign to it, and the share of colour members that are background."""
    seen, own, out = {}, {}, dict(right=0, split_new=0, wrong=0, first_ok=0, first_wrong=0)
    for i in range(len(w)):
        c, h = w[i], g[i]
        if known(w[i:i + 1])[0]:
            major = max(own[h], key=own[h].get) if own.get(h) else None
            if c not in seen: out["first_ok" if h not in own else "first_wrong"] += 1
            elif major is None: out["split_new"] += 1
            else: out["right" if major == c else "wrong"] += 1
            seen[c] = 1
        own.setdefault(h, {}); own[h][c] = own[h].get(c, 0) + 1
    n = sum(out.values()); return {k: v / n for k, v in out.items()}


for kind in labels.SETS["tune"]:
    R = {}; r = np.random.default_rng(0); add = lambda k, v: R.setdefault(k, []).append(v)
    for n, w in labels.recordings(kind).items():
        X = np.load(live.V / kind / who / f"{n}.npy"); Y = live.ready(X, P, "past"); a, b, y = pairs(w)
        if y.sum() < 100 or (~y).sum() < 100: continue
        add("share of windows: one class", known(w).mean()); add("share: none", (w == "").mean()); add("share: several", (w == "*").mean())
        s = np.einsum("ij,ij->i", Y[a], Y[b]); add("pairs: AUC", auc(s[y], s[~y])); add("pairs: best score of one threshold", best_pair(s, y))
        k = np.ones(5); Z = live.unit(np.cumsum(Y, 0) - np.vstack([np.zeros((min(3, len(Y)), Y.shape[1])), np.cumsum(Y, 0)[:-3]])); s3 = np.einsum("ij,ij->i", Z[a], Z[b]); add("pairs, 3-window average: AUC", auc(s3[y], s3[~y]))
        for m in (1, 2, 5, 10): add(f"window against average of {m}: AUC", grown(Y, w, m, r))
        add("ORACLE true-class averages", val(w, oracle(Y, w)))
        q = T["running averages"]; A = live.ready(X, P, q["how"]); g = live.means(A, q["least"], *q["rest"]); add("averages, tuned", val(w, g)); [add(f"  averages {k}", v) for k, v in mistakes(w, g).items()]; add("  averages colours", len(set(g)))
        add("averages, limit chosen with labels per recording", np.nanmax([val(w, live.means(A, t, 0, 0)) for t in np.arange(-.1, .8, .05)]))
        o = known(w); g1 = np.full(len(w), -1); g1[o] = live.means(A[o], q["least"], *q["rest"]); add("averages, only one-class windows enter", val(w, g1))
        q = T["exact links"]; A = live.ready(X, P, q["how"]); g = live.links(live.nearest(live.table(A)), q["least"], *q["rest"]); add("links, tuned", val(w, g)); [add(f"  links {k}", v) for k, v in mistakes(w, g).items()]; add("  links colours", len(set(g)))
        add("links, limit chosen with labels per recording", np.nanmax([val(w, live.links(live.nearest(live.table(A)), t, *q["rest"])) for t in np.arange(.1, .9, .05)]))
    print(f"\n== {who}, {kind}, {len(next(iter(R.values())))} recordings"); [print(f"{k:52} {np.nanmean(v):7.3f}") for k, v in R.items()]
