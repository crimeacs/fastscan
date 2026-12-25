"""results-leaders.json -> LEADERS.md. The words around the table are in leaders/notes.md."""
import json, sys
from pathlib import Path
H = Path(__file__).parent; sys.path.insert(0, str(H.parent))
import numpy as np, server
NAMES = {"diarizen": ("DiariZen", "trained on labelled meetings"), "yasa": ("YASA", "trained on labelled nights"), "clap": ("CLaP", "no labels"), "umap_hdbscan": ("UMAP + HDBSCAN", "no labels"), "songformer": ("SongFormer", "trained on labelled songs"), "laplacian": ("Laplacian (McFee and Ellis)", "no labels"),
         "clap_audio named": ("CLAP, given the 50 sound names", "pretrained, told the classes"), "clap_audio grouped": ("CLAP vectors, grouped", "pretrained, no labels"), "magika": ("Magika", "trained on labelled files"), "qwen": ("Qwen3-Embedding, grouped", "pretrained, no labels"), "star": ("STAR style vectors, grouped", "pretrained, no labels"),
         "eqtransformer": ("EQTransformer", "trained on labelled quakes"), "drain": ("Drain + LogCluster", "no labels"), "genome": ("ISEScan + barrnap + tRNAscan-SE", "uses known gene families"), "red": ("Red", "no labels")}
ORDER = ["meetings", "two voices", "overlapped voices", "soundscapes", "sleep", "phone motion", "heart rhythm", "birdsong", "music", "code languages", "code projects", "plays", "server logs", "bacterial DNA", "human DNA", "aftershocks"]


def gap(x):
    x = np.asarray(x); r = np.random.default_rng(0); return x.mean(), *np.quantile(x[r.integers(0, len(x), (20000, len(x)))].mean(1), [.025, .975])


R = json.loads((H.parent / "results-leaders.json").read_text()); rows = []
for d in ORDER:
    O = server.once(d)["methods"]; F = max((m for m in O if m.startswith("fastscan") and "whale" not in m), key=lambda m: O[m].get("tuning") or 0)  # where there are two, the one that was better on tuning recordings
    for key, v in R.items():
        t, k = key.split("|")
        if k != d: continue
        N = list(v["test"]); a = [O[F]["test"][n]["ami"] for n in N]; b = [v["test"][n]["ami"] for n in N]; m, lo, hi = gap(np.subtract(a, b)); say = "too few to say" if len(N) < 5 else "fastscan ahead" if lo > 0 else "leader ahead" if hi < 0 else "no clear difference"
        n, how = NAMES[t]; rows.append(f"| {d} | {n} | {how} | {np.mean(b):.2f} | {np.mean(a):.2f} | {m:+.2f} ({lo:+.2f} to {hi:+.2f}) | {len(N)} | {say} |"); print(rows[-1])
T = "| Sequences | Leader | What it was given | Leader AMI | fastscan AMI | Difference (95% interval) | Recordings | Result |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(rows)
notes = H / "notes.md"
if notes.exists(): (H.parent / "LEADERS.md").write_text(notes.read_text().replace("TABLE", T))
