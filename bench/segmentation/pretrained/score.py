"""fastscan's grouping on pretrained vectors, beside the leader that groups the same vectors and fastscan as it was.
score.py --tune KIND    settings from the tuning recordings, to pretrained/tuned/KIND.json
score.py --freeze KIND  adds the kind to pretrained/plan.json: the settings, the choice of code and the rule
score.py KIND [clean]   scores the test recordings (used before) or the clean ones, once
score.py --report"""
import ctypes, hashlib, json, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent), str(H.parent / "leaders"), str(H)]
import numpy as np, seg, domains, run
P = H / "plan.json"; V = seg.CACHE / "pretrained"; W = seg.CACHE / "sota/work"; B = ctypes.CDLL(str(seg.CACHE / "bridge/release/libbridge.dylib"))
KINDS = {"soundscapes": "CLAP", "code projects": "Qwen3-Embedding", "code languages": "Qwen3-Embedding", "plays": "Qwen3-Embedding"}
LEADER = {"soundscapes": "clap_audio grouped|soundscapes", **{k: f"qwen|{k}" for k in list(KINDS)[1:]}}
RULE = "better: the 95% bootstrap interval of the difference over recordings is above 0; worse: below 0; else no clear difference"


def dense(X, centred):
    X = np.ascontiguousarray(X, np.float32); out = np.zeros((len(X), 256), np.uint8); p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    B.dense(p(X), ctypes.c_size_t(len(X)), ctypes.c_size_t(X.shape[1]), ctypes.c_bool(centred), p(out)); return seg.Bits(out)


WAYS = {"new encoder": lambda X: dense(X, False), "new encoder, centred": lambda X: dense(X, True), "fly_f32": lambda X: seg.Bits(seg.fly(X)), "fly_f32, centred": lambda X: seg.Bits(seg.fly(X - X.mean(0))),
        "no fingerprints": seg.Cosine, "no fingerprints, centred": lambda X: seg.Cosine(X - X.mean(0))}
names = lambda k, role: sorted(f.stem for f in (W / k).glob("*.json") if json.loads(f.read_text())["role"] == role)
vectors = lambda k, n: np.load(V / k / f"{n}.npy")
code = lambda: {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in (Path(__file__), H.parent / "seg.py", H.parent / "run.py", H.parent / "domains.py", H.parents[2] / "src/encode.rs", H / "clean.py")}


def leader_groups(X, setting):
    sys.argv, a = ["x"], sys.argv
    import run_leader as L
    setting = setting.removeprefix("grouped ")
    sys.argv = a; return np.unique(np.array((L.kmeans(X) if setting.startswith("k") else L.ahc(X))[setting], str), return_inverse=True)[1] + 1


def install(k):
    import confirm3, export, clean
    clean.install()
    if k == "plays": confirm3.install()
    if k.startswith("code"): export.install(k)


def tune(k):
    near = domains.DOMAINS[k]["near"]; N = names(k, "development"); R = [domains.record(k, n) for n in N]; out = {}
    for w, f in WAYS.items():
        gs = [run.grid(r, f(vectors(k, n)), near) for r, n in zip(R, N)]; best = max(gs[0], key=lambda s: np.mean([g[s] for g in gs])); out[w] = dict(setting=best, tuning=float(np.mean([g[best] for g in gs]))); print(f"{k:15} {w:26} {best} {out[w]['tuning']:.3f}", flush=True)
    (H / "tuned").mkdir(exist_ok=True); (H / f"tuned/{k}.json").write_text(json.dumps(out, indent=1))


def score(k, role):
    plan = json.loads(P.read_text()); assert plan["code"] == code(), "the code changed after the freeze"
    o = H / f"results/{k}{'' if role == 'test' else ' ' + role}.json"; assert not o.exists(), "already scored"; N = names(k, role)
    install(k)
    near = domains.DOMAINS[k]["near"]; res = {w: {} for w in WAYS} | {"leader": {}}
    for n in N:
        r = domains.record(k, n); X = vectors(k, n); assert len(X) == len(r["centres"])
        for w, f in WAYS.items(): res[w][n] = run.score(r, seg.segment(f(X), near, *plan["settings"][k][w]["setting"])[0])
        res["leader"][n] = run.score(r, leader_groups(X, plan["leader"][k]))
        if role != "test":
            s = plan["before"][k]; res["fastscan before"] = res.get("fastscan before", {}) | {n: run.score(r, seg.segment(run.make(r["feats"][s["feature"]], True), near, *s["setting"])[0])}
    if role == "test":
        import server; M = server.once(k)["methods"]; f = "fastscan: " + plan["before"][k]["feature"]; res["fastscan before"] = {n: M[f]["test"][n] for n in N}
        old = json.loads((H.parent / "results-leaders.json").read_text())[LEADER[k]]["test"]; print("leader now and in results-leaders.json, largest gap:", max(abs(old[n]["ami"] - res["leader"][n]["ami"]) for n in N))
    o.parent.mkdir(exist_ok=True); o.write_text(json.dumps(res, indent=1)); report(k, role, res, plan)


def report(k, role, res, plan):
    N = list(res["leader"]); a = lambda w, q="ami": np.array([res[w][n][q] for n in N]); r = np.random.default_rng(0); ch = plan["choice"][k]; print(f"\n{k}, {role}, {len(N)} recordings; chosen before scoring: {ch}")
    for w in res: print(f"  {w:26} agreement {a(w).mean():.3f}  boundaries {a(w, 'f1').mean():.2f}  groups {a(w, 'groups').mean():.1f} of {a(w, 'true_groups').mean():.1f}")
    for b in [b for b in ("leader", "fastscan before", "new encoder", "no fingerprints, centred") if b != ch]:
        x = a(ch) - a(b); lo, hi = np.quantile(x[r.integers(0, len(x), (20000, len(x)))].mean(1), [.025, .975]); print(f"  {ch} minus {b:26} {x.mean():+.3f} ({lo:+.3f} to {hi:+.3f})  {'better' if lo > 0 else 'worse' if hi < 0 else 'no clear difference'}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "--tune": tune(a[1])
    elif a[0] == "--freeze":
        k = a[1]; plan = json.loads(P.read_text()) if P.exists() else dict(rule=RULE, code=code(), settings={}, choice={}, leader={}, before={}); assert k not in plan["settings"], "already frozen"; assert plan["code"] == code(), "the code changed after the first freeze"
        S = json.loads((H / f"tuned/{k}.json").read_text()); M = json.loads((H.parent / f"results/{k}.json").read_text())["methods"]; f = max((m for m in M if m.startswith("fastscan") and "whale" not in m), key=lambda m: M[m]["tuning"])
        plan["settings"][k] = S; plan["choice"][k] = max(("new encoder", "new encoder, centred"), key=lambda w: S[w]["tuning"]); plan["leader"][k] = json.loads((H.parent / "leaders-plan.json").read_text())[LEADER[k]]; plan["before"][k] = dict(feature=f[10:], setting=M[f]["setting"])
        P.write_text(json.dumps(plan, indent=1)); print(k, "chosen:", plan["choice"][k], S[plan["choice"][k]], "leader", plan["leader"][k], "before", plan["before"][k])
    elif a[0] == "--report": [report(f.stem.replace(" clean", ""), "clean" if "clean" in f.stem else "test", json.loads(f.read_text()), json.loads(P.read_text())) for f in sorted((H / "results").glob("*.json"))]
    else: score(a[0], a[1] if len(a) > 1 else "test")
