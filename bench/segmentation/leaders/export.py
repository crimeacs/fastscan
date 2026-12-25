"""Writes the recordings for the leading tools to ~/.cache/fastscan-domains/sota/work: sound or text and the window centres, never the labels.
Development recordings (two per kind) to try a tool on, and the once-only test recordings."""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np, soundfile as sf, seg, domains, aftershocks, confirm, confirm2, confirm3

W = seg.CACHE / "sota/work"
KINDS = ["meetings", "two voices", "overlapped voices", "soundscapes", "sleep", "phone motion", "heart rhythm", "birdsong", "music", "code languages", "code projects", "plays", "server logs", "bacterial DNA", "human DNA", "aftershocks"]


def test_names(d):
    if d == "aftershocks": return domains.DOMAINS[d]["test"]
    for f in ("confirm-plan.json", "confirm2-plan.json", "confirm3-plan.json"):
        P = json.loads((seg.HERE / f).read_text())["domains"]
        if d in P: return [n for n in P[d]["recordings"] if not n.startswith("x_")]


def play_words(name):
    f = seg.CACHE / f"play/{ {'Hamlet': 1524, 'Macbeth': 1533, 'Romeo and Juliet': 1513}[name]}.txt" if name in ("Hamlet", "Macbeth", "Romeo and Juliet") else confirm3.F / f"p{confirm3.PLAYS[name]}.txt"
    t = open(f, encoding="utf-8-sig").read().split("*** START")[1].split("*** END")[0]; t = re.sub(r"\[[^\]]*\]", " ", t); p = re.split(r"\n([A-Z][A-Z .\u2019']+)\.\n", t)[1:]; out = []
    for said in p[1::2]: out += re.findall(r"[a-z\u2019']+", re.sub(r"(?m)^\s*(Enter|Exit|Exeunt|SCENE|ACT).*$", " ", said).lower())
    return out


def write(d, n, role):
    o = W / d / f"{n}.json"; r = domains.record(d, n); o.parent.mkdir(parents=True, exist_ok=True); D = domains.DOMAINS[d]; m = dict(name=n, role=role, centres=r["centres"].tolist(), win=D["win"], hop=D["hop"]); kind, x, rate = r["view"]
    if r.get("breaks") is not None: m["breaks"] = np.asarray(r["breaks"]).astype(int).tolist()
    if kind == "sound" and d != "music": sf.write(o.with_suffix(".wav"), x / max(abs(x).max(), 1e-9) * .9, int(rate)); m["wav"] = str(o.with_suffix(".wav"))
    if d == "music": m["mp3"] = str((seg.CACHE if (seg.CACHE / f"music/{n}.mp3").exists() else confirm3.F) / f"music/{n}.mp3")
    if kind == "trace": np.save(o.with_suffix(".npy"), x); m |= dict(npy=str(o.with_suffix(".npy")), rate=float(rate))
    if d == "phone motion": np.save(o.with_suffix(".npy"), domains.har()[int(n.split()[1])][0])
    if d == "sleep": m["edf"] = str(next(p for b in (seg.CACHE, confirm3.F) for p in (b / "sleep").glob(f"{n}*PSG.edf")))
    if d.startswith("code"): m["lines"] = r["lines"]
    if d == "server logs": m["lines"] = [" ".join(l.split()[6:]) for l in domains.bgl()[n]]
    if d == "plays": m["words"] = play_words(n); assert len(range(0, len(m["words"]) - D["win"] + 1, D["hop"])) == len(m["centres"])
    if kind == "dna": m |= dict(start=int(r["start"]), length=len(x)); o.with_suffix(".fa").write_bytes(b">seq\n" + b"\n".join(np.asarray(x[i:i + 80]).tobytes() for i in range(0, len(x), 80)) + b"\n")
    o.write_text(json.dumps(m)); return o


def install(d):
    if d in ("server logs", "code languages", "code projects"): confirm2.install(d, json.loads((seg.HERE / "confirm2-plan.json").read_text())["domains"][d]["made_of"])


if __name__ == "__main__":
    fresh_only = {}
    for d in sys.argv[1:] or KINDS:
        for n in domains.DOMAINS[d]["tune"][:5 if d in ("soundscapes", "server logs", "code languages", "code projects", "plays", "birdsong") else 2]: write(d, n, "development")
    confirm3.install()
    for d in sys.argv[1:] or KINDS:
        install(d); [write(d, n, "test") for n in test_names(d)]; print(d, len(list((W / d).glob("*.json"))), flush=True)
