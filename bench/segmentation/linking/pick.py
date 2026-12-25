"""Settings chosen on one tuning set and scored on the other, for each encoder; then one setting for all encoders; then on both sets."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; D = {f.stem[5:]: json.loads(f.read_text()) for f in sorted(H.glob("out/grid *.json"))}; m = lambda v: float(np.nanmean(v)); A, B = "powdermill", "tutdev"; rules = list(next(iter(D.values())))
print("chosen on the other set, per encoder: birds / streets"); print(f"{'':24}" + "".join(f"{e:>20}" for e in D) + "      mean")
for r in rules:
    c = [(m(max(D[e][r].values(), key=lambda v: m(v[B]))[A]), m(max(D[e][r].values(), key=lambda v: m(v[A]))[B])) for e in D]; print(f"{r:24}" + "".join(f"{a:12.3f} /{b:6.3f}" for a, b in c) + f"{np.mean(c):10.3f}")
print("\none setting for all encoders, chosen on the other set")
for r in rules:
    S = list(D[next(iter(D))][r]); t = lambda s, k: np.mean([m(D[e][r][s][k]) for e in D]); a, b = max(S, key=lambda s: t(s, B)), max(S, key=lambda s: t(s, A)); print(f"{r:24} birds {t(a, A):.3f} streets {t(b, B):.3f} mean {(t(a, A) + t(b, B)) / 2:.3f}   {a} {b}")
print("\nchosen on both sets (as the frozen plan did), birds / streets")
for r in rules: c = [max(((m(v[A]), m(v[B]), s) for s, v in D[e][r].items()), key=lambda x: x[0] + x[1]) for e in D]; print(f"{r:24}" + "".join(f"{x[0]:12.3f} /{x[1]:6.3f}" for x in c) + f"{np.mean([x[:2] for x in c]):10.3f}  {c[-1][2]}")
