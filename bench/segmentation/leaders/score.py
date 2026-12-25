"""Scores the leading tools on the same windows, with the same code as fastscan.
score.py --dev      development recordings: which setting is best for each tool
score.py --freeze TOOL...   adds these tools and settings to leaders-plan.json; what is there is never changed
score.py            the once-only test recordings, next to fastscan: results-leaders.json"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent)); sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, seg, domains, run, server, confirm3, export

OUT, PLAN = seg.CACHE / "sota/out", seg.HERE / "leaders-plan.json"


def table(role):
    T = {}
    for t in sorted(OUT.glob("*/*")):
        tool, kind = t.parent.name, t.name
        for f in sorted(t.glob("*.json")):
            j = json.loads(f.read_text())
            if j["role"] == role: T.setdefault((tool, kind), {})[f.stem] = j
    return T


def scores(kind, name, labels):
    r = domains.record(kind, name); g = np.unique(np.array(labels, str), return_inverse=True)[1] + 1; return run.score(r, g)


if __name__ == "__main__":
    if sys.argv[1:2] in (["--dev"], ["--freeze"]):
        P = {}
        for (tool, kind), R in table("development").items():
            S = {k: [scores(kind, n, j["labels"][k])["ami"] for n, j in R.items()] for k in next(iter(R.values()))["labels"]}; groups = [""] if tool != "clap_audio" else ["named", "grouped"]
            for g in groups: C = {k: np.mean(v) for k, v in S.items() if k.startswith(g)}; b = max(C, key=C.get); P[f"{tool}{' ' + g if g else ''}|{kind}"] = b; print(f"{tool + ' ' + g:22} {kind:18} best {b:20} {C[b]:.3f}  on {len(R)} development recordings")
        if sys.argv[1] == "--freeze":  # adds the tools named; an entry already there never changes
            old = json.loads(PLAN.read_text()) if PLAN.exists() else {}; new = {k: v for k, v in P.items() if k.split("|")[0].split(" ")[0] in sys.argv[2:]}
            for t, ks in dict(diarizen=["meetings", "two voices", "overlapped voices"], songformer=["music"], laplacian=["music"], genome=["bacterial DNA"], red=["human DNA"], yasa=["sleep"], clap=["phone motion", "heart rhythm", "aftershocks"]).items():
                if t in sys.argv[2:]: new |= {f"{t}|{k}": "default" for k in ks}
            PLAN.write_text(json.dumps(new | old, indent=1)); print("frozen:", new | old)
    else:
        P = json.loads(PLAN.read_text()); T = table("test"); confirm3.install(); [export.install(d) for d in ("server logs", "code languages", "code projects")]; res = {}
        for key, setting in P.items():
            tool, kind = key.split("|"); R = T.get((tool.split(" ")[0], kind))
            if R: res[key] = dict(setting=setting, test={n: scores(kind, n, j["labels"][setting]) for n, j in R.items()}, wall=float(np.mean([j["wall"] for j in R.values()])))
        (seg.HERE / "results-leaders.json").write_text(json.dumps(res, indent=1))
        for key, v in res.items():
            tool, kind = key.split("|"); O = server.once(kind)["methods"]; F = max((m for m in O if m.startswith("fastscan") and "whale" not in m), key=lambda m: O[m].get("tuning", 0)); N = list(v["test"]); a = np.array([O[F]["test"][n]["ami"] for n in N]); b = np.array([v["test"][n]["ami"] for n in N]); x = b - a; r = np.random.default_rng(0); lo, hi = np.quantile(x[r.integers(0, len(x), (20000, len(x)))].mean(1), [.025, .975])
            print(f"{kind:18} {tool:20} {b.mean():.3f}  fastscan {a.mean():.3f}  difference {x.mean():+.3f} ({lo:+.3f} to {hi:+.3f})  n={len(N)}" + (f"  DER {np.mean([s['der'] for s in v['test'].values()]):.3f}" if "der" in v["test"][N[0]] else ""))
