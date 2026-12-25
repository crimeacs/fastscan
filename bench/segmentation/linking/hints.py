"""What a few labels would add: description only, nothing is chosen here. Nearest average of the first k labelled windows of each class (k = 1, 3, 10)
or of all earlier ones ("all"); pairs with a labelled window are left out for k. The own-limit rule is scored on the same pairs."""
import json, sys
from pathlib import Path
import numpy as np
import final, grid, labels, live
from final import own, prior
val = lambda c, g: grid.score(c, g)
def hint(Y, c, k):
    S, m, g, free = {}, {}, np.full(len(c), -1), np.zeros(len(c), bool)
    for i in np.flatnonzero(c >= 0):
        if m.get(c[i], 0) < k: S[c[i]] = S.get(c[i], 0) + Y[i]; m[c[i]] = m.get(c[i], 0) + 1; g[i] = c[i]
        else: g[i] = max(S, key=lambda q: S[q] @ Y[i] / np.linalg.norm(S[q])); free[i] = True
    return g, free
def told(Y, c):
    S, g = {}, np.full(len(c), -1)
    for i in np.flatnonzero(c >= 0): g[i] = max(S, key=lambda q: S[q] @ Y[i] / np.linalg.norm(S[q])) if c[i] in S else c[i]; S[c[i]] = S.get(c[i], 0) + Y[i]
    return g
who = sys.argv[2]; P, pr = prior(who)
for kind in ("powdermill", "tutdev", "tuteval", "coffee", "sierra"):
    R = {}
    for n, w in labels.recordings(kind).items():
        X = np.load(live.V / kind / who / f"{n}.npy"); Y = live.ready(X, P, "past"); c = grid.classes(w); o = own(X, P, pr); R.setdefault("all labels", []).append(val(c, told(Y, c))); R.setdefault("own limit", []).append(val(c, o))
        for k in (1, 3, 10): g, f = hint(Y, c, k); d = np.where(f, c, -1).astype(np.int32); a, b = val(d, g), val(d, o); R.setdefault(f"{k} labels", []).append(a if a == a and b == b else np.nan); R.setdefault(f"same pairs, rule ({k})", []).append(b if a == a and b == b else np.nan)
    print(f"{who:13} {kind:11}", {k: f"{np.nanmean(v):.3f} n{np.sum(~np.isnan(v))}" for k, v in R.items()}, flush=True)
