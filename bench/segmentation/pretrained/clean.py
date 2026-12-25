"""Soundscapes from ESC-50 clips that no earlier mix used: the recipe of domains.soundscapes, each clip used once.
clean.py   writes the recordings, without labels, to sota/work/soundscapes with the role "clean" """
import io, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent), str(H.parent / "leaders")]
import numpy as np, domains


def used():
    out = set()
    for fold in range(1, 6):
        for k in range(8):
            r = np.random.default_rng(1000 * fold + k); rows = [x for x in domains.esc_table() if x["fold"] == fold]; kinds = sorted({x["category"] for x in rows}); r.shuffle(kinds)
            for kind in kinds[6 * k:6 * k + 6]:
                seen, left = set(), [x for x in rows if x["category"] == kind]; r.shuffle(left)
                for x in left:
                    if x["src_file"] in seen or len(seen) == 5: continue
                    seen.add(x["src_file"]); out.add((kind, x["src_file"]))
    return out


def plan():
    """{name: rows}: in each fold, kinds with five unused sources or more, in random order, six to a mix."""
    U = used(); out = {}
    for fold in range(1, 6):
        r = np.random.default_rng(777 + fold); free = {}
        for x in domains.esc_table():
            if x["fold"] == fold and (x["category"], x["src_file"]) not in U: free.setdefault(x["category"], {}).setdefault(x["src_file"], x)
        kinds = sorted(k for k, v in free.items() if len(v) >= 5); r.shuffle(kinds)
        for m in range(len(kinds) // 6): out[f"clean fold {fold} mix {m}"] = [free[k][s] for k in kinds[6 * m:6 * m + 6] for s in r.permutation(sorted(free[k]))[:5]]
    return out


def load(name, win=1.5, hop=.5, old=domains.DOMAINS["soundscapes"]["load"]):
    if not name.startswith("clean"): return old(name, win, hop)
    import soundfile as sf; from scipy.signal import resample_poly
    parts = []; seed = sum(map(ord, name)) * 100 + int(name.split()[2]) * 10 + int(name.split()[4]); r = np.random.default_rng(seed)
    for x in plan()[name]:
        y, rate = sf.read(io.BytesIO(domains.esc_audio()[x["at"][0]][int(x["at"][1:])].as_py()["bytes"]), dtype="float32"); y = resample_poly(y if y.ndim == 1 else y.mean(1), 160, rate // 100)
        e = np.sqrt(np.convolve(y ** 2, np.ones(1600) / 1600, "same")); on = np.flatnonzero(e > e.max() * .01); y = y[on[0]:on[-1] + 1]; y = y[:len(y) // 160 * 160]
        if len(y) >= 16000: parts.append((x["category"].replace("_", " "), domains.even_out(y, hi=7000)))
    x, lab = domains.join([parts[i] for i in r.permutation(len(parts))], 16000, seed); return domains.finish(x, 16000, lab, win, hop, False)


def install(): domains.DOMAINS["soundscapes"]["load"] = load


if __name__ == "__main__":
    import export
    install(); Q = plan(); all_clips = [(x["category"], x["src_file"]) for v in Q.values() for x in v]; assert len(set(all_clips)) == len(all_clips) and not set(all_clips) & used()
    for f in (export.W / "soundscapes").glob("fold 1 mix [4-7].*"): f.unlink()  # written by this study; they share clips with the tuning mixes
    for n in Q: export.write("soundscapes", n, "clean")
    print(len(Q), "recordings,", len(all_clips), "clips, none used before")
