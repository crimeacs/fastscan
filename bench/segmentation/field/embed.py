"""Vectors of every encoder for every window, from past sound only: the last CONTEXT seconds up to the end of the window.
embed.py ENCODER CONTEXT KIND...   writes ~/.cache/fastscan-field/vectors/KIND/ENCODER CONTEXT/NAME.npy"""
import sys, time
from math import gcd
from pathlib import Path
import numpy as np, soundfile as sf, models, labels
from scipy.signal import resample_poly
C = Path.home() / ".cache/fastscan-field"


def sound(kind, name):
    """The recording as one channel, and its rate."""
    top = C / "zenodo" / kind / "audio"; most = labels.MOST.get(kind)
    if kind == "powdermill":  # part i is the five-minute pieces 4 i + 1 to 4 i + 4, and two seconds of the next
        r, i = name.split(" part "); i = int(i); P = [top / r / f"{r}_Segment_{n:02}.WAV" for n in range(4 * i + 1, 4 * i + 6)]; rate = sf.info(P[0]).samplerate; xs = [sf.read(q, dtype="float32", frames=-1 if t < 4 else 2 * rate) for t, q in enumerate(P) if q.exists()]; assert all(x[1] == rate for x in xs); return np.concatenate([x[0] if x[0].ndim == 1 else x[0].mean(1) for x in xs]), rate  # 44.1 kHz, although the README says 32
    fixed = C / "zenodo" / kind / "repaired" / f"{name}.wav"  # five coffee files that libsndfile cannot decode, decoded by macOS's afconvert; the sound's own checksum matches
    p = fixed if fixed.exists() else next(p for p in top.rglob(f"{name}.*") if p.suffix.lower() in (".wav", ".flac") and not p.name.startswith("._")); r = sf.info(p).samplerate; x, r = sf.read(p, dtype="float32", frames=int(most * r) if most else -1); return x if x.ndim == 1 else x.mean(1), r


if __name__ == "__main__":
    who, ctx = sys.argv[1], float(sys.argv[2]); rate, f = models.load(who)
    for kind in sys.argv[3:]:
        for name, w in labels.recordings(kind).items():
            o = C / "vectors" / kind / f"{who} {ctx:g}" / f"{name}.npy"
            if o.exists(): continue
            t = time.time(); x, r = sound(kind, name); g = gcd(r, rate); x = resample_poly(x, rate // g, r // g).astype(np.float32); n = int(ctx * rate); x = np.concatenate([np.zeros(n, np.float32), x, np.zeros(rate * 5, np.float32)]); E = []
            for i in range(0, len(w), 16): E.append(f(np.stack([x[e:e + n] for e in ((np.arange(i, min(i + 16, len(w))) * labels.HOP + labels.WIN) * rate).astype(int)]))); models.free()
            E = np.concatenate(E).astype(np.float32); assert len(E) == len(w) and np.isfinite(E).all(); o.parent.mkdir(parents=True, exist_ok=True); np.save(o, E); print(f"{kind} {name} {who} {ctx:g}: {E.shape}, {time.time() - t:.0f} s", flush=True)
