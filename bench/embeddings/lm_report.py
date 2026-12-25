"""Usage: lm_report.py lm.*.json"""
import json, sys, numpy as np
R = [r for p in sys.argv[1:] for r in json.load(open(p))]; rng = np.random.default_rng(0)
for name, keep in (("all", lambda k: True), ("near copy", lambda k: k >= .85), ("no near copy", lambda k: k < .7)):
    Q = [r for r in R if keep(r["known"])]; A = {k: np.array([r[k] for r in Q], float) for k in ("none", "random question", "fly", "float")}; pick = rng.integers(len(Q), size=(4000, len(Q)))
    rate = lambda a: a[..., 0].sum(-1) / a[..., 1].sum(-1)
    print(name, len(Q), "questions |", *(f"{k} {rate(a):.2f}" for k, a in A.items()), "| saved over random questions:", *(f"{k} {rate(A['random question']) - rate(A[k]):.2f} [{', '.join(f'{x:.2f}' for x in np.percentile(rate(A['random question'][pick]) - rate(A[k][pick]), [2.5, 97.5]))}]" for k in ("fly", "float")))
