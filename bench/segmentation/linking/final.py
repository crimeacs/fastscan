"""The chosen rule, live, in Rust. final.py --check: tuning sets. --freeze: plan.json. --score: the three test sets, once. --report"""
import ctypes, hashlib, json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent / "field"), str(H.parent)]
import grid, labels, live
from live import I, R, p
L = grid.L; ABOVE = .5; WHO = ["sl-BEATs 1.5", "Perch 2 5", "CLAP unfused 1.5", "EAT 1.5"]
CODE = lambda: {f: hashlib.sha256((H / f).read_bytes()).hexdigest()[:16] for f in ("final.py", "grid.py", "rule/src/live.rs", "rule/src/study.rs", "../field/live.py", "../field/labels.py")}


def own(X, P, pr, above=ABOVE): X, m = np.ascontiguousarray(X, np.float32), np.ascontiguousarray(P[0], np.float32); out = np.zeros(len(X), np.int32); L.by_own_limit(p(X), I(len(X)), I(X.shape[1]), p(m), R(pr[1]), R(pr[2]), R(above), p(out)); return out


def prior(who):
    P = live.prior(who); G = []
    for k in labels.SETS["tune"]:
        for n in labels.recordings(k): Y = live.ready(np.load(live.V / k / who / f"{n}.npy"), P, "past"); G.append(Y @ Y.T)
    return P, grid.scale(G, np.random.default_rng(0))


def run(kinds, who, extra=False):
    P, pr = prior(who); out = {}
    for k in kinds:
        for n, w in labels.recordings(k).items():
            X = np.load(live.V / k / who / f"{n}.npy"); g = own(X, P, pr); r = dict(own=grid.score(grid.classes(w), g), colours=int(g.max() + 1))
            if extra: Y = live.ready(X, P, "past"); s = grid.group(np.ascontiguousarray(Y @ Y.T, np.float32), 1, (ABOVE, 0), pr); r |= dict(study=grid.score(grid.classes(w), s))
            out.setdefault(k, {})[n] = r
    return out


def ci(x): r = np.random.default_rng(0); lo, hi = np.quantile(x[r.integers(0, len(x), (20000, len(x)))].mean(1), [.025, .975]); return f"{x.mean():+.3f} ({lo:+.3f} to {hi:+.3f})"


a = sys.argv[1] if __name__ == "__main__" else ""; RES = H / "results.json"
if a == "--check":
    for who in WHO:
        for k, v in run(labels.SETS["tune"], who, True).items(): print(f"{who:18} {k:11} live Rust {np.nanmean([r['own'] for r in v.values()]):.3f}  study version {np.nanmean([r['study'] for r in v.values()]):.3f}  colours {np.mean([r['colours'] for r in v.values()]):.1f}")
elif a == "--freeze":
    assert not (H / "plan.json").exists(); (H / "plan.json").write_text(json.dumps(dict(rule="Own limit, 0.5 deviations, one setting for all sound models, chosen on tuning sets only. Main test: sl-BEATs, per test set, minus the frozen running averages of field/plan.json; a difference counts if its 95% bootstrap interval over recordings leaves out 0. Other models: description. The test sets were scored before with other rules, never with this one.", above=ABOVE, code=CODE()), indent=1))
elif a == "--score":
    assert json.loads((H / "plan.json").read_text())["code"] == CODE() and not RES.exists(); RES.write_text(json.dumps({w: run(labels.SETS["test"], w) for w in WHO}, indent=1))
if a in ("--score", "--report"):
    res = json.loads(RES.read_text()); allof = {}
    for who, v in res.items():
        for k, r in v.items():
            old = json.loads((H.parent / f"field/results/{k}.json").read_text())[who.rsplit(" ", 1)[0]]; f = lambda m: np.array([np.nan if old[m][n]["score"] is None else old[m][n]["score"] for n in r], float); x = np.array([q["own"] for q in r.values()], float); ok = ~np.isnan(x) & ~np.isnan(f("fastscan")); x = x[ok]; av, fs, km = (f(m)[ok] for m in ("running averages", "fastscan", "k-means, told the number"))
            print(f"{who:17} {k:8} n={ok.sum():2} own limit {x.mean():.3f} | averages {av.mean():.3f} | fastscan links {fs.mean():.3f} | k-means {km.mean():.3f} | minus averages {ci(x - av)} | minus links {ci(x - fs)} | colours {np.mean([q['colours'] for q in r.values()]):.1f}")
