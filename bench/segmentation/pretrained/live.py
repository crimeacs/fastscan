"""Exploratory, after scoring: does centring work live, with an average known beforehand? Also the paired gaps between encoders.
Averages: this recording's own, that of the four tuning recordings, and that of the first 60 windows (30 s)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import score as S
import numpy as np
S.install("soundscapes"); k = "soundscapes"; near = 4; at = json.loads(S.P.read_text())["settings"][k]["new encoder, centred"]["setting"]; T = np.concatenate([S.vectors(k, n) for n in S.names(k, "development")]).mean(0)
W = {"own average": lambda X: X.mean(0), "average of the tuning recordings": lambda X: T, "average of the first 60 windows": lambda X: X[:60].mean(0), "none, same setting": lambda X: 0 * T}
ci = lambda x: "%+.3f (%+.3f to %+.3f)" % (x.mean(), *np.quantile(x[np.random.default_rng(0).integers(0, len(x), (20000, len(x)))].mean(1), [.025, .975])); out = {}
for role in ("clean", "test"):
    N = S.names(k, role); R = {w: np.array([S.run.score(S.domains.record(k, n), S.seg.segment(S.dense((X := S.vectors(k, n)) - f(X), False), near, *at)[0])["ami"] for n in N]) for w, f in W.items()}; out[role] = {w: v.tolist() for w, v in R.items()}
    for w, v in R.items(): print(f"{role:6} {w:34} {v.mean():.3f}  minus own {ci(v - R['own average'])}")
(S.H / "live.json").write_text(json.dumps(out, indent=1))
for f in sorted((S.H / "results").glob("*.json")):
    d = json.loads(f.read_text()); a = lambda w: np.array([r["ami"] for r in d[w].values()]); print(f"{f.stem:20} new minus fly, centred {ci(a('new encoder, centred') - a('fly_f32, centred'))}   not centred {ci(a('new encoder') - a('fly_f32'))}   fly centred minus fly {ci(a('fly_f32, centred') - a('fly_f32'))}")
