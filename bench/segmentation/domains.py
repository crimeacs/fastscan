"""The data. Each domain says which recordings are for tuning and which for the test, and how a window is described.

load(domain, name, win, hop) -> dict with
  centres, truth (one label per window), breaks (True where the timeline has a gap after a window), tol (boundary
  tolerance), feats {name: ("vec", array) or ("set", list of uint64 arrays)}, amount (hours or million items), view.
"""
import gzip, re, sys
from functools import lru_cache
import numpy as np
from seg import CACHE, standard, wave

VOICE = True  # the playground turns this off when the voice model is not asked for
WHALE = "/Users/artemii/Documents/poseidon-grow/waveform-fastscan"


# ---------- sound ----------
def mel_bank(rate, size, count, lo=20.0, hi=None):
    m = lambda f: 1127 * np.log1p(f / 700); hi = hi or rate / 2; p = np.linspace(m(lo), m(hi), count + 2); f = m(np.arange(size // 2 + 1) * rate / size)
    return np.maximum(0, np.minimum((f[None] - p[:-2, None]) / (p[1:-1] - p[:-2])[:, None], (p[2:, None] - f[None]) / (p[2:] - p[1:-1])[:, None])).astype(np.float32)


def log_mel(x, rate=16000, count=80):
    """25 ms frames every 10 ms, as Kaldi makes them."""
    n, h = int(rate * .025), int(rate * .01); size = 512; k = max((len(x) - n) // h + 1, 0); out = np.zeros((k, count), np.float32)
    w = (np.hanning(n) ** .85).astype(np.float32); bank = mel_bank(rate, size, count).T; v = np.lib.stride_tricks.sliding_window_view(x, n)[::h]
    for a in range(0, k, 8000):
        f = v[a:a + 8000] * 32768.; f = f - f.mean(1, keepdims=True); f = np.concatenate([f[:, :1] * .03, f[:, 1:] - .97 * f[:, :-1]], 1) * w
        out[a:a + 8000] = np.log(np.maximum(np.abs(np.fft.rfft(f, size)).astype(np.float32) ** 2 @ bank, 1.2e-7))
    return out


@lru_cache(1)
def voice_net():
    import onnxruntime as o
    s = o.SessionOptions(); s.intra_op_num_threads = 2; return o.InferenceSession(str(CACHE / "model/wespeaker.onnx"), s)


def sound_features(x, centres, win, active=None, whale=False, voice=False):
    """Mean and spread of 20 cepstra in each window; optional whale fingerprint and voice-model vectors."""
    from scipy.fft import dct
    M = log_mel(x); C = dct(M, axis=1, norm="ortho")[:, :20]; t = np.arange(len(M)) * .01 + .0125; act = np.ones(len(M), bool) if active is None else active(t); V, E = [], []
    for c in centres:
        a, b = np.searchsorted(t, [c - win / 2, c + win / 2]); k = np.flatnonzero(act[a:b]) + a
        if len(k) < 10: k = np.arange(a, max(b, a + 10)).clip(0, len(M) - 1)
        V.append(np.r_[C[k].mean(0), C[k].std(0)])
        if voice: f = M[k]; E.append(f - f.mean(0))
    out = {"spectrum": ("vec", standard(np.array(V)))}
    if voice:
        z = np.zeros((len(E), 256), np.float32); size = np.array([len(e) for e in E])
        for n in np.unique(size):
            at = np.flatnonzero(size == n)
            for k in range(0, len(at), 32): z[at[k:k + 32]] = voice_net().run(None, {"feats": np.stack([E[i] for i in at[k:k + 32]])})[0]
        out["voice model"] = ("vec", z / np.linalg.norm(z, axis=1, keepdims=True) - (z / np.linalg.norm(z, axis=1, keepdims=True)).mean(0))
    if whale: out["whale fingerprint"] = ("bits", whale_bits(x, centres, win))
    return out


def whale_bits(x, centres, win):
    sys.path.insert(0, WHALE); sys.dont_write_bytecode = True
    import coda_hunter as ch
    y, _ = ch.load_audio_48k(x, sr_in=16000); hop = .1; bits, _, _ = ch.extract_broadband_recording(y, 48000, win_sec=win, hop_sec=hop, threads=2)
    return bits[np.clip(np.round((centres - win / 2) / hop).astype(int), 0, len(bits) - 1)]


def level_loudness(x, rate, span=1.0):
    from scipy.ndimage import uniform_filter1d
    return x / np.sqrt(uniform_filter1d(x.astype(np.float64) ** 2, int(rate * span)) + 1e-9).astype(np.float32)


def meetings(name, win=1.5, hop=.5):
    import soundfile as sf
    x, rate = sf.read(CACHE / f"ami/{name}.wav", dtype="float32"); x = x if x.ndim == 1 else x.mean(1); assert rate == 16000
    turns = [(float(p[3]), float(p[3]) + float(p[4]), p[7]) for p in map(str.split, open(CACHE / f"ami/{name}.rttm"))]
    who = sorted({t[2] for t in turns}); n = int(len(x) / rate * 100); on = np.zeros((len(who), n), bool)
    for a, b, s in turns: on[who.index(s), int(a * 100):int(b * 100)] = True
    speech = on.any(0); c = np.arange(win / 2, n / 100 - win / 2, hop); h = int(hop * 50)
    keep = np.array([speech[int(v * 100) - h:int(v * 100) + h].mean() >= .5 for v in c]); c = c[keep]
    talk = np.array([on[:, int(v * 100) - h:int(v * 100) + h].sum(1) for v in c]); truth = np.array(who)[talk.argmax(1)]
    active = lambda t: speech[np.minimum((t * 100).astype(int), n - 1)]
    return dict(centres=c, truth=truth, breaks=np.diff(c) > hop * 1.5, tol=.5, feats=sound_features(x, c, win, active, True, VOICE), amount=n / 360000, unit="hours", on=on, audio=str(CACHE / f"ami/{name}.wav"), view=("sound", x[::1], rate))


# ---------- heartbeats ----------
BEATS = {1: "N", 2: "N", 3: "N", 34: "N", 11: "N", 8: "S", 4: "S", 7: "S", 9: "S", 5: "V", 10: "V", 6: "F", 12: "Q", 13: "Q"}
LONG = {"N": "normal", "S": "early, upper heart", "V": "ventricular", "F": "fused", "Q": "other"}


def ecg_read(name):
    root = next((CACHE / "ecg/x").rglob(f"{name}.dat")).parent; b = np.fromfile(root / f"{name}.dat", np.uint8).reshape(-1, 3).astype(np.int32)
    lead = b[:, 0] | (b[:, 1] & 15) << 8; lead = np.where(lead > 2047, lead - 4096, lead) / 200.
    w = np.fromfile(root / f"{name}.atr", "<u2"); i = t = 0; beats, rhythm = [], []
    while i < len(w):
        code, dt = int(w[i]) >> 10, int(w[i]) & 1023; i += 1
        if code == 0 and dt == 0: break
        if code == 59: v = (int(w[i]) << 16) | int(w[i + 1]); t += v - (1 << 32) if v >> 31 else v; i += 2
        elif code == 63:
            s = w[i:i + (dt + 1) // 2].tobytes()[:dt].decode("latin1").strip("\0"); i += (dt + 1) // 2
            if s.startswith("("): rhythm.append((t / 360, s[1:]))
        elif code < 50:
            t += dt
            if code in BEATS: beats.append((t / 360, BEATS[code]))
    return lead.astype(np.float32), beats, rhythm


def ecg_clean(x):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(2, [.7, 35], "bandpass", fs=360, output="sos"), x).astype(np.float32)


def heartbeats(name, win=1.2, hop=.4):
    raw, beats, _ = ecg_read(name); x = ecg_clean(raw); slope = np.abs(np.gradient(x)); n = len(x); h = int(180 * win)
    c = (np.arange(win, n / 360 - win - .5, hop) * 360).astype(int); r = int(180 * max(hop, .8))
    peak = np.array([a - r + slope[a - r:a + r].argmax() for a in c]); peak = np.array([p - 18 + np.abs(x[p - 18:p + 18]).argmax() for p in peak.clip(18)]).clip(h, n - h - 1)
    W = np.stack([x[p - h:p + h:4] for p in peak]); bt = np.array([b[0] for b in beats]); at = peak / 360
    j = np.searchsorted(bt, at).clip(1, len(bt) - 1); j = np.where(abs(bt[j - 1] - at) < abs(bt[j] - at), j - 1, j); truth = np.array([LONG[beats[k][1]] for k in j])
    return dict(centres=c / 360, truth=truth, breaks=None, tol=.5, feats={"waveform": ("vec", standard(W))}, amount=n / 360 / 3600, unit="hours", view=("trace", x, 360))


# ---------- genome ----------
CODE = np.full(256, 4, np.uint8)
for i, ch in enumerate("ACGT"): CODE[ord(ch)] = CODE[ord(ch.lower())] = i


def kmers(code, k):
    """Each k-mer and its reverse complement count as one item. -1 at unknown letters."""
    c = code.astype(np.int64); n = len(c) - k + 1; f = np.zeros(n, np.int64); r = np.zeros(n, np.int64); bad = np.zeros(n, bool)
    for i in range(k): p = c[i:i + n]; f = f * 4 + p; r += (3 - p) << (2 * i); bad |= p > 3
    return np.where(bad, -1, np.minimum(f, r))


def fasta(path): return np.frombuffer(b"".join(l for l in gzip.open(path, "rb").read().split(b"\n") if not l.startswith(b">")), np.uint8)


def dna_windows(letters, win, hop, k):
    km = kmers(CODE[letters], k); a = np.arange(0, len(letters) - win + 1, hop); sets = []
    for s in a: v = np.unique(km[s:s + win - k + 1]); v = v[v >= 0]; sets.append(v.astype(np.uint64) if len(v) else np.array([2**62 + s], np.uint64))
    return a, sets


@lru_cache(1)
def chr21(): return fasta(CACHE / "dna/chr21.fa.gz")


def human(name, win=300, hop=150):
    start = int(name[:-1]) * 1_000_000; x = chr21()[start:start + 1_000_000]; a, sets = dna_windows(x, win, hop, 8); low = np.r_[0, np.cumsum(x >= 97)]
    truth = np.where((low[a + win] - low[a]) * 2 > win, "repeat", "unique")
    return dict(centres=a + win / 2, truth=truth, breaks=None, tol=150, feats={"DNA words": ("set", sets)}, amount=1.0, unit="million letters", start=start, view=("dna", x, 1))


def bacteria(name, win=600, hop=300):
    key = {"E. coli": "ecoli", "Salmonella": "salm"}[name]; raw = gzip.open(CACHE / f"dna/{key}.fna.gz", "rb").read().split(b">")[1].split(b"\n"); acc = raw[0].split()[0].decode(); x = np.frombuffer(b"".join(raw[1:]), np.uint8)
    lab = np.zeros(len(x), np.uint8); names = np.array(["protein genes and the rest", "ribosomal RNA", "transfer RNA", "mobile elements"])
    for l in gzip.open(CACHE / f"dna/{key}.gff.gz", "rt"):
        p = l.split("\t")
        if len(p) < 9 or p[0] != acc: continue
        kind = 1 if p[2] == "rRNA" else 2 if p[2] == "tRNA" else 3 if p[2] == "mobile_genetic_element" or p[2] == "CDS" and re.search("transposase|insertion element|IS[0-9]+ family", p[8]) else 0
        if kind: s = slice(int(p[3]) - 1, int(p[4])); lab[s] = kind
    a, sets = dna_windows(x, win, hop, 9); cnt = np.stack([np.r_[0, np.cumsum(lab == i)] for i in range(4)]); inside = cnt[:, a + win] - cnt[:, a]; inside[0] = np.where(inside[1:].max(0) * 2 > win, 0, win); truth = names[inside.argmax(0)]
    return dict(centres=a + win / 2, truth=truth, breaks=None, tol=300, feats={"DNA words": ("set", sets)}, amount=len(x) / 1e6, unit="million letters", start=0, view=("dna", x, 1))


# ---------- made sound: joined clips with the same loudness, bandwidth and background ----------
def even_out(x, rate=16000, lo=150, hi=3800):
    """The same band and loudness for every clip, so that they are not told apart by the recorder."""
    from scipy.signal import butter, sosfiltfilt
    x = sosfiltfilt(butter(6, [lo, hi], "bandpass", fs=rate, output="sos"), x); return (x / (np.sqrt(np.mean(x ** 2)) + 1e-9)).astype(np.float32)


def join(parts, rate, seed, noise=.05):
    """parts: (label, sound). Adds one steady noise under everything. Returns the sound and a label for each 10 ms."""
    x = np.concatenate([p[1] for p in parts]); lab = np.concatenate([np.full(len(p[1]) // (rate // 100), p[0], object) for p in parts]); w = np.random.default_rng(seed).normal(size=len(x)); return (.05 * (x + noise * even_out(w))).astype(np.float32), lab


def finish(x, rate, lab, win, hop, voice, whale=True):
    import soundfile as sf
    c = np.arange(win / 2, len(x) / rate - win / 2, hop); truth = np.array([lab[min(int(v * 100), len(lab) - 1)] for v in c], str); return dict(centres=c, truth=truth, breaks=None, tol=.5, feats=sound_features(x, c, win, None, whale, voice), amount=len(x) / rate / 3600, unit="hours", view=("sound", x, rate))


LIBRI = CACHE / "speech/x/LibriSpeech/test-clean"


def two_voices(name, win=1.5, hop=.5, overlap=False):
    """Two readers take turns of 3 to 9 seconds for five minutes. Turns come from different chapters where there are any."""
    import soundfile as sf
    who = sorted(p.name for p in LIBRI.iterdir()); k = int(name.split()[1]); pair = who[2 * k:2 * k + 2]; r = np.random.default_rng(100 + k); pool = []
    for w in pair:
        chapters = [sorted(c.glob("*.flac")) for c in sorted((LIBRI / w).iterdir())]; [r.shuffle(c) for c in chapters]; pool.append([f for i in range(max(map(len, chapters))) for c in chapters if i < len(c) for f in [c[i]]])
    def turn(w):
        while True:
            x, _ = sf.read(pool[w].pop(0), dtype="float32"); n = int(16000 * r.uniform(3, 9)) // 160 * 160
            if len(x) >= 48000: return even_out(x[:n][:len(x[:n]) // 160 * 160])
    parts, w, t = [], 0, 0
    while t < 300 * 16000:
        try: a = turn(w); b = turn(1 - w) if overlap and r.random() < .4 else None
        except IndexError: break  # a reader has no more recordings, and none is used twice
        if b is not None: n = min(len(a), len(b)); parts.append(("both", (a[:n] + b[:n]) / np.sqrt(2)))
        else: parts.append((f"reader {pair[w]}", a))
        t += len(parts[-1][1]); w = 1 - w
    x, lab = join(parts, 16000, k); return finish(x, 16000, lab, win, hop, VOICE)


def two_overlapped(name, win=1.5, hop=.5): return two_voices(name, win, hop, True)


@lru_cache(1)
def esc_table():
    import pyarrow.parquet as q
    return [r for f in "ab" for r in q.read_table(CACHE / f"esc/{f}.parquet", columns=["fold", "category", "src_file"]).add_column(0, "at", [[(f, i) for i in range(1000)]] if False else [[f"{f}{i}" for i in range(1000)]]).to_pylist()]


@lru_cache(1)
def esc_audio():
    import pyarrow.parquet as q
    return {f: q.read_table(CACHE / f"esc/{f}.parquet", columns=["audio"])["audio"] for f in "ab"}


def soundscapes(name, win=1.5, hop=.5):
    """Six kinds of sound, five different sources of each, in random order. Silence at the end of clips is cut."""
    import io, soundfile as sf
    from scipy.signal import resample_poly
    fold, k = map(int, re.findall(r"\d+", name)); r = np.random.default_rng(1000 * fold + k); rows = [x for x in esc_table() if x["fold"] == fold]; kinds = sorted({x["category"] for x in rows}); r.shuffle(kinds); parts = []
    for kind in kinds[6 * k:6 * k + 6]:
        seen, left = set(), [x for x in rows if x["category"] == kind]; r.shuffle(left)
        for x in left:
            if x["src_file"] in seen or len(seen) == 5: continue
            seen.add(x["src_file"]); y, rate = sf.read(io.BytesIO(esc_audio()[x["at"][0]][int(x["at"][1:])].as_py()["bytes"]), dtype="float32"); y = resample_poly(y if y.ndim == 1 else y.mean(1), 160, rate // 100)
            e = np.sqrt(np.convolve(y ** 2, np.ones(1600) / 1600, "same")); on = np.flatnonzero(e > e.max() * .01); y = y[on[0]:on[-1] + 1]; y = y[:len(y) // 160 * 160]
            if len(y) >= 16000: parts.append((kind.replace("_", " "), even_out(y, hi=7000)))
    order = r.permutation(len(parts)); x, lab = join([parts[i] for i in order], 16000, k); return finish(x, 16000, lab, win, hop, False)


# ---------- earthquakes ----------
def earthquakes(name, win=12.0, hop=3.0):
    """Quiet against quakes of the catalogue within 60 km. The recordings end at the mainshock, so there are no aftershocks."""
    import struct, datetime as dt
    b = (CACHE / f"quake/{name}.sac").read_bytes(); h = struct.unpack("<70f", b[:280]); i = struct.unpack("<40i", b[280:440]); x = np.frombuffer(b[632:632 + 4 * i[9]], "<f4").astype(np.float32); x = x - np.median(x)
    start = dt.datetime(i[0], 1, 1) + dt.timedelta(days=i[1] - 1, hours=i[2], minutes=i[3], seconds=i[4], milliseconds=i[5]); c = np.arange(win / 2 + 6, len(x) / 20 - win / 2 - 12, hop); truth = np.full(len(c), "quiet", object)
    for l in open(CACHE / "quake/events.txt"):
        p = [v.strip() for v in l.split("|")]
        if len(p) < 11 or l[0] == "#": continue
        t = (dt.datetime.strptime(p[1][:19], "%Y/%m/%d %H:%M:%S") - start).total_seconds() + float("0." + p[1].split(".")[1]); la, lo = float(p[2]), float(p[3]); km = np.hypot((la - h[31]) * 111, (lo - h[32]) * 111 * np.cos(np.radians(la)))
        if km <= 60: truth[(c > t + km / 6.5 - 1) & (c < t + km / 3.4 + 6 + 6 * float(p[10] or 1))] = "quake"
    lag = .2; step = max(1, round(hop / lag / 1)); F = wave(x, 20, 1, 8, 6, lag, 32, step); at = np.clip(np.round((c - 6.1) / (lag * step)).astype(int), 0, len(F) - 1)
    n = 40; f = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, n)[::10] * np.hanning(n), axis=1))[:, 2:17]; L = np.log(f + 1e-3); L = L - np.median(L, 0); k = int(win * 2); V = np.stack([L[int(v * 2) - k // 2:][:k].reshape(k // 2, 2, 15).mean(1).ravel() for v in c])
    return dict(centres=c, truth=truth.astype(str), breaks=None, tol=6., feats={"spectrum": ("vec", standard(V)), "earthquake fingerprint (FAST)": ("bits", F[at])}, amount=len(x) / 72000, unit="hours", view=("trace", x, 20))


# ---------- heart rhythm ----------
RHYTHM = {"N": "normal", "AFIB": "atrial fibrillation", "AFL": "atrial flutter", "B": "every second beat early", "T": "every third beat early", "VT": "ventricular run", "P": "paced", "BII": "heart block", "SVTA": "fast, upper heart", "NOD": "nodal", "IVR": "slow ventricular", "VFL": "ventricular flutter", "PREX": "pre-excited", "AB": "atrial bigeminy"}


def heart_rhythm(name, win=10., hop=2.):
    from scipy.signal import find_peaks
    raw, _, rh = ecg_read(name); x = ecg_clean(raw); s = np.convolve(np.abs(np.gradient(x)), np.ones(36) / 36, "same")[::9]; pk, _ = find_peaks(s, distance=9, height=np.percentile(s, 98) * .3); t = pk / 40; c = np.arange(win / 2, len(x) / 360 - win / 2, hop); V = []
    for v in c:
        e = s[int((v - win / 2) * 40):int((v + win / 2) * 40)]; e = e - e.mean(); f = np.fft.rfft(e, 2048); a = np.fft.irfft(f * f.conj())[:81]; a = a / (a[0] + 1e-9); d = np.diff(t[(t >= v - win / 2) & (t <= v + win / 2)]); hist = np.exp(-(d[:, None] - np.linspace(.3, 1.6, 27)) ** 2 / .005).sum(0) / max(len(d), 1); V.append(np.r_[a[8:], hist])
    at = np.array([r[0] for r in rh]); truth = np.array([RHYTHM.get(rh[max(np.searchsorted(at, v, "right") - 1, 0)][1], "other") for v in c]); return dict(centres=c, truth=truth, breaks=None, tol=4., feats={"beat spacing": ("vec", standard(np.array(V)))}, amount=len(x) / 360 / 3600, unit="hours", view=("trace", x, 360))


# ---------- phone motion ----------
@lru_cache(1)
def har():
    root = CACHE / "har/y/UCI HAR Dataset"; out = {}
    for part in ("train", "test"):
        X = np.stack([np.loadtxt(root / part / "Inertial Signals" / f"{k}_{a}_{part}.txt", dtype=np.float32)[:, :64] for k in ("total_acc", "body_gyro") for a in "xyz"], 2); y = np.loadtxt(root / part / f"y_{part}.txt", dtype=int); s = np.loadtxt(root / part / f"subject_{part}.txt", dtype=int)
        for p in np.unique(s): out[int(p)] = (X[s == p].reshape(-1, 6), np.repeat(y[s == p], 64))
    return out


def motion(name, win=2.56, hop=1.28):
    x, y = har()[int(name.split()[1])]; n = int(win * 50); a = np.arange(0, len(x) - n, max(1, int(hop * 50))); W = np.stack([x[i:i + n] for i in a]); f = np.log(np.abs(np.fft.rfft((W - W.mean(1, keepdims=True)) * np.hanning(n)[None, :, None], axis=1))[:, 1:25] + .05); names = np.array(["", "walking", "upstairs", "downstairs", "sitting", "standing", "lying"])
    V = np.concatenate([W.mean(1), W.std(1), f.reshape(len(a), -1, 6).transpose(0, 2, 1).reshape(len(a), 6, 8, -1).mean(3).reshape(len(a), -1)], 1); return dict(centres=(a + n / 2) / 50, truth=names[y[a + n // 2]], breaks=None, tol=2.56, feats={"motion": ("vec", standard(V))}, amount=len(x) / 50 / 3600, unit="hours", view=("trace", x[:, 0] - x[:, 0].mean(), 50))


# ---------- code ----------
def code_files(kind):
    """{class: files}, with leading comments cut later. Even files are for tuning and odd files for the test."""
    from pathlib import Path
    home = Path.home(); site = CACHE / "venv/lib/python3.11/site-packages"; reg = next((home / ".cargo/registry/src").iterdir()); std = sorted((home / ".local/share/uv/python").glob("cpython-3.11*/lib/python3.11"))[0]
    if kind == "projects": src = {p: site / p for p in ("numpy", "scipy", "sklearn", "Bio", "rdkit", "pyarrow")} | {"standard library": std}; get = lambda d: [f for f in d.rglob("*.py") if "site-packages" not in str(f.relative_to(d)) and not re.search("/tests?/|/idlelib/|/lib2to3/", str(f)[len(str(d)):])]
    else: src = {"Python": (std, "py"), "Rust": (reg, "rs"), "JavaScript": (Path("/opt/homebrew"), "js"), "Perl": (Path("/System/Library/Perl"), "pm"), "Ruby": (Path("/opt/homebrew"), "rb"), "C": (Path("/opt/homebrew"), "h")}; get = lambda d: d[0].rglob("*." + d[1])
    return {k: sorted(f for f in get(d) if 5000 < f.stat().st_size < 60000) for k, d in src.items()}


def code(name, win=30, hop=6, kind="languages"):
    """Five pieces of 80 to 200 lines from each class, in random order. Comments are cut, since licences give a project away."""
    r = np.random.default_rng(sum(map(ord, name))); part = 0 if "tuning" in name else 1; parts = []
    for k, files in code_files(kind).items():
        files = files[part::2]; r.shuffle(files); got = 0
        for f in files:
            t = f.read_text(errors="replace"); t = re.sub(r'(?s)/\*.*?\*/|""".*?"""|\'\'\'.*?\'\'\'|^=\w+.*?^=cut', "", t, flags=re.M); L = [l for l in (re.sub(r"^\s*(#(?!include|define|if|end|else)|//).*", "", l) for l in t.split("\n")) if l.strip() and len(l) < 300]
            if len(L) < 90: continue
            n = int(r.integers(80, min(200, len(L)) + 1)) if len(L) > 80 else 80; s = int(r.integers(0, len(L) - n + 1)); parts.append((k, L[s:s + n])); got += 1
            if got == 5: break
    parts = [parts[i] for i in r.permutation(len(parts))]; lines = [l for p in parts for l in p[1]]; lab = np.array([p[0] for p in parts for _ in p[1]]); h = lambda s: hash_text(s); T = [re.findall(r"[A-Za-z_]\w*|\d+|[^\s\w]", l) for l in lines]; T = [["0" if t[0].isdigit() else t for t in l] + ["\n"] for l in T]; a = np.arange(0, len(lines) - win + 1, hop); sets = []
    for s in a: w = [t for l in T[s:s + win] for t in l]; sets.append(np.array(sorted({h(t) for t in w} | {h(p + " " + q) for p, q in zip(w, w[1:])}), np.uint64))
    return dict(centres=a + win / 2, truth=lab[(a + win // 2)], breaks=None, tol=win / 2, feats={"code words": ("set", sets)}, amount=len(lines) / 1e6, unit="million lines", view=("text", None, 1), lines=lines)


def projects(name, win=30, hop=6): return code(name, win, hop, "projects")


@lru_cache(None)
def hash_text(s):
    import hashlib
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


# ---------- sleep ----------
def sleep(name, win=30., hop=15.):
    """One night: two EEG channels and eye movements. From half an hour before sleep to half an hour after."""
    f = next((CACHE / "sleep").glob(f"{name}*PSG.edf")); b = f.read_bytes(); ns = int(b[252:256]); head = int(b[184:192]); rec = int(b[236:244]); dur = float(b[244:252]); g = lambda o, w: [b[256 + o * ns + i * w:256 + o * ns + (i + 1) * w].decode("latin1").strip() for i in range(ns)]
    lab, lo, hi, dl, dh, per = g(0, 16), g(104, 8), g(112, 8), g(120, 8), g(128, 8), list(map(int, g(216, 8))); D = np.frombuffer(b[head:head + rec * sum(per) * 2], "<i2").reshape(rec, -1); at = np.r_[0, np.cumsum(per)]; X = []
    for ch in ("EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"): i = lab.index(ch); a = (float(hi[i]) - float(lo[i])) / (float(dh[i]) - float(dl[i])); X.append(D[:, at[i]:at[i + 1]].ravel() * a)
    X = np.stack(X); rate = per[0] / dur; stage = np.full(int(rec * dur) + 60, "?", object); h = next((CACHE / "sleep").glob(f"{name[:6]}*Hypnogram.edf")).read_bytes().decode("latin1")
    names = {"W": "awake", "1": "light sleep 1", "2": "light sleep 2", "3": "deep sleep", "4": "deep sleep", "R": "dreaming (REM)"}
    for a, d, s in re.findall(r"\+(\d+)\x15(\d+)\x14Sleep stage (.)", h): stage[int(a):int(a) + int(d)] = names.get(s, "?")
    on = np.flatnonzero([s not in ("awake", "?") for s in stage]); t0, t1 = max(on[0] - 1800, 0), min(on[-1] + 1800, int(rec * dur)); c = np.arange(t0 + win / 2, t1 - win / 2, hop); n = int(win * rate); m = int(4 * rate); V = []
    e = np.unique(np.geomspace(2, 160, 21).astype(int))
    for v in c:
        w = X[:, int((v - win / 2) * rate):][:, :n]; p = np.log(np.mean(np.abs(np.fft.rfft(w[:, :n // m * m].reshape(3, -1, m) * np.hanning(m), axis=2)) ** 2, 1) + 1e-2); V.append(np.concatenate([p[:, a:b].mean(1) for a, b in zip(e, e[1:])]))
    truth = np.array([stage[int(v)] for v in c]); ok = truth != "?"; return dict(centres=(c - t0)[ok], truth=truth[ok].astype(str), breaks=np.diff(c[ok]) > hop * 1.5, tol=30., feats={"brain rhythm": ("vec", standard(np.array(V)[ok]))}, amount=(t1 - t0) / 3600, unit="hours", view=("trace", X[0, int(t0 * rate):int(t1 * rate)].astype(np.float32), rate))


# ---------- server logs ----------
@lru_cache(1)
def bgl():
    """Stretches of 30,000 lines in which 5 to 60 percent of the lines are faults: four from the first half, eight from the second."""
    lines = open(CACHE / "logs2/x/BGL.log", errors="replace").read().split("\n"); bad = np.array([not l.startswith("- ") for l in lines]); n = 30000; part = bad[:len(bad) // n * n].reshape(-1, n).mean(1); good = [i for i in range(len(part)) if .05 < part[i] < .6]; half = len(part) // 2; r = np.random.default_rng(3); a, b = [i for i in good if i < half], [i for i in good if i >= half]; r.shuffle(a); r.shuffle(b)
    return {f"early {k}": lines[i * n:(i + 1) * n] for k, i in enumerate(a[:4])} | {f"late {k}": lines[i * n:(i + 1) * n] for k, i in enumerate(b[:8])}


def logs(name, win=30, hop=10):
    import collections
    L = bgl()[name]; kind = np.array([l.split(" ", 1)[0] for l in L]); words = [["#" if re.search(r"\d", t) else t for t in l.split()[6:]] for l in L]; a = np.arange(0, len(L) - win + 1, hop); sets, truth = [], []
    for s in a: sets.append(np.array(sorted({hash_text(p + " " + q) for w in words[s:s + win] for p, q in zip(w, w[1:])} or {s}), np.uint64)); k = collections.Counter(kind[s:s + win]).most_common(1)[0][0]; truth.append("normal" if k == "-" else "fault " + k)
    return dict(centres=a + win / 2, truth=np.array(truth), breaks=None, tol=win / 2, feats={"message words": ("set", sets)}, amount=len(L) / 1e6, unit="million lines", view=("text", None, 1))


# ---------- plays ----------
def plays(name, win=60, hop=15):
    """Who is speaking? Names and stage directions are cut. The eight largest parts have a name, the rest are `others`."""
    import collections
    t = open(CACHE / f"play/{ {'Hamlet': 1524, 'Macbeth': 1533, 'Romeo and Juliet': 1513}[name]}.txt", encoding="utf-8-sig").read().split("*** START")[1].split("*** END")[0]; t = re.sub(r"\[[^\]]*\]", " ", t); p = re.split(r"\n([A-Z][A-Z .\u2019']+)\.\n", t)[1:]; W, S = [], []
    for who, said in zip(p[::2], p[1::2]): w = re.findall(r"[a-z\u2019']+", re.sub(r"(?m)^\s*(Enter|Exit|Exeunt|SCENE|ACT).*$", " ", said).lower()); W += w; S += [who.title()] * len(w)
    big = {k for k, _ in collections.Counter(S).most_common(8)}; S = np.array([s if s in big else "others" for s in S]); a = np.arange(0, len(W) - win + 1, hop); sets = [np.array(sorted({hash_text(w) for w in W[s:s + win]}), np.uint64) for s in a]
    return dict(centres=a + win / 2, truth=S[a + win // 2], breaks=None, tol=15, feats={"words": ("set", sets)}, amount=len(W) / 1e6, unit="million words", view=("text", None, 1))


# ---------- birdsong ----------
def birdsong(name, win=.05, hop=.01):
    """Two minutes of songs of one bird. Only the time inside syllables counts, as for the meetings."""
    import csv, soundfile as sf
    x, lab, n = [], [], 0; files = sorted((CACHE / "bird" / name).rglob("*.wav")); np.random.default_rng(5).shuffle(files)
    for f in files:
        y, rate = sf.read(f, dtype="float32"); m = len(y) // (rate // 1000); l = np.full(m, "", object)
        for r in csv.DictReader(open(str(f) + ".csv")): l[int(float(r["onset_s"]) * 1000):int(float(r["offset_s"]) * 1000)] = "syllable " + r["label"]
        x.append(y[:m * (rate // 1000)]); lab.append(l); n += m
        if n > 120000: break
    x = np.concatenate(x); x = x / abs(x).max(); lab = np.concatenate(lab); h = rate // 1000; F = np.log(np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(np.pad(x, 128), 256)[::2 * h] * np.hanning(256).astype(np.float32), axis=1))[:, 5:85].reshape(-1, 40, 2).mean(2) + 1e-3)
    c = np.arange(win, len(lab) / 1000 - win, hop); truth = np.array([lab[int(v * 1000)] for v in c], str); ok = truth != ""; c, truth = c[ok], truth[ok]; k = int(win * 500); V = np.stack([F[int((v - win / 2) * 500):][:k // 5 * 5].reshape(5, -1, 40).mean(1).ravel() for v in c]); V = V - V.mean(1, keepdims=True)
    return dict(centres=c, truth=truth, breaks=np.diff(c) > hop * 1.5, tol=.01, feats={"spectrum": ("vec", standard(V))}, amount=len(x) / rate / 3600, unit="hours", view=("sound", x, rate))


# ---------- music ----------
SONGS = [p.stem for p in sorted((CACHE / "music").glob("*.mp3"))]


def music(name, win=6., hop=1.5):
    import soundfile as sf
    from scipy.fft import dct
    from scipy.signal import resample_poly
    x, rate = sf.read(CACHE / f"music/{name}.mp3", dtype="float32"); x = x if x.ndim == 1 else x.mean(1); g = np.gcd(rate, 16000); x = resample_poly(x, 16000 // g, rate // g).astype(np.float32); C = dct(log_mel(x), axis=1, norm="ortho")[:, :14]
    f = np.fft.rfftfreq(4096, 1 / 16000); P = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, 4096)[::1600] * np.hanning(4096).astype(np.float32), axis=1)); ok = (f > 80) & (f < 2000); pc = np.round(12 * np.log2(f[ok] / 440)).astype(int) % 12; H = np.stack([P[:, ok][:, pc == i].sum(1) for i in range(12)], 1); H /= H.max(1, keepdims=True) + 1e-6
    rows = [l.rstrip("\n").split("\t") for l in open(CACHE / f"music/{name}.txt") if "\t" in l]; at = np.array([float(r[0]) for r in rows]); names = [r[1].lower() for r in rows]; end = min(at[-1], len(x) / 16000); c = np.arange(win / 2, end - win / 2, hop); truth = np.array([names[max(np.searchsorted(at, v, "right") - 1, 0)] for v in c]); ok = np.array([t not in ("silence", "end", "no_function") for t in truth]); c, truth = c[ok], truth[ok]; V = []
    for v in c: a, b = v - win / 2, v + win / 2; h = H[int(a * 10):int(b * 10)]; m = C[int(a * 100):int(b * 100)]; q = len(h) // 4; V.append(np.r_[np.concatenate([h[i * q:(i + 1) * q].mean(0) for i in range(4)]), m.mean(0), m.std(0)])
    return dict(centres=c, truth=truth, breaks=np.diff(c) > hop * 1.5, tol=3., feats={"chords and timbre": ("vec", standard(np.array(V)))}, amount=len(x) / 16000 / 3600, unit="hours", view=("sound", x, 16000))


def audio_path(domain, name):
    """A sound file of the recording, made when it is first asked for."""
    if domain == "meetings": return CACHE / f"ami/{name}.wav"
    import soundfile as sf
    f = CACHE / "seg" / f"{domain}-{name}.wav"
    if not f.exists(): _, x, rate = record(domain, name)["view"]; sf.write(f, x / abs(x).max() * .8, rate)
    return f


# near: windows closer than this many places share data, so their similarity means nothing.
DOMAINS = {
    "meetings": dict(load=meetings, unit="hours", feats=["spectrum", "voice model", "whale fingerprint"], win=1.5, hop=.5, near=4, tune=["IS1009a", "ES2004a"], test=["TS3003a", "EN2002a"], title="Meetings: who speaks when"),
    "heartbeats": dict(load=heartbeats, unit="hours", feats=["waveform"], win=1.2, hop=.4, near=5, title="Heartbeats: normal and abnormal beats",
        tune=["106", "119", "201", "208", "209", "223"], test=["100", "105", "200", "202", "203", "205", "207", "210", "213", "214", "215", "219", "221", "222", "228", "231", "232", "233", "234"]),
    "human DNA": dict(load=human, unit="million letters", feats=["DNA words"], win=300, hop=150, near=2, tune=["15M", "20M", "25M"], test=["29M", "32M", "35M", "38M", "41M", "44M"], title="Human DNA: repeats against unique sequence"),
    "bacterial DNA": dict(load=bacteria, unit="million letters", feats=["DNA words"], win=600, hop=300, near=2, tune=["Salmonella"], test=["E. coli"], title="Bacterial DNA: RNA genes and mobile elements"),
    "two voices": dict(load=two_voices, unit="hours", feats=["spectrum", "voice model", "whale fingerprint"], win=1.5, hop=.5, near=4, tune=[f"pair {i}" for i in range(5)], test=[f"pair {i}" for i in range(5, 17)], title="Two voices taking turns"),
    "overlapped voices": dict(load=two_overlapped, unit="hours", feats=["spectrum", "voice model", "whale fingerprint"], win=1.5, hop=.5, near=4, tune=[f"pair {i}" for i in range(5)], test=[f"pair {i}" for i in range(5, 17)], title="Two voices, often at once"),
    "soundscapes": dict(load=soundscapes, unit="hours", feats=["spectrum", "whale fingerprint"], win=1.5, hop=.5, near=4, tune=[f"fold 1 mix {i}" for i in range(4)], test=[f"fold {f} mix {i}" for f in (2, 3, 4, 5) for i in range(3)], title="Soundscapes: kinds of sound that return"),
    "earthquakes": dict(load=earthquakes, unit="hours", feats=["spectrum", "earthquake fingerprint (FAST)"], win=12.0, hop=3.0, near=6, tune=["CDY.EHZ", "GTM.EHZ", "RMR.EHZ"], test=["CPM.EHZ", "RMM.EHZ", "TPC.EHZ", "HEC.BHZ"], title="Earthquakes: quiet against quakes"),
    "heart rhythm": dict(load=heart_rhythm, unit="hours", feats=["beat spacing"], win=10., hop=2., near=6, tune=["106", "119", "201", "208", "209", "223"], test=["200", "202", "203", "207", "210", "213", "214", "219", "221", "222", "228", "231", "233"], title="Heart rhythm: normal, fibrillation and others"),
    "phone motion": dict(load=motion, unit="hours", feats=["motion"], win=2.56, hop=1.28, near=3, tune=[f"person {i}" for i in range(1, 7)], test=[f"person {i}" for i in range(7, 31, 2)], title="Phone motion: walking, stairs, sitting, lying"),
    "sleep": dict(load=sleep, unit="hours", feats=["brain rhythm"], win=30., hop=15., near=3, tune=["SC4001", "SC4011"], test=["SC4021", "SC4031"], title="Sleep: stages of one night"),
    "server logs": dict(load=logs, unit="million lines", feats=["message words"], win=30, hop=10, near=4, tune=[f"early {i}" for i in range(4)], test=[f"late {i}" for i in range(8)], title="Server logs: normal running and faults"),
    "plays": dict(load=plays, unit="million words", feats=["words"], win=60, hop=15, near=5, tune=["Romeo and Juliet"], test=["Hamlet", "Macbeth"], title="Plays: who is speaking"),
    "birdsong": dict(load=birdsong, unit="hours", feats=["spectrum"], win=.05, hop=.01, near=6, tune=["or60yw70", "gy6or6"], test=["bl26lb16", "gr41rd51"], title="Birdsong: syllables"),
    "music": dict(load=music, unit="hours", feats=["chords and timbre"], win=6., hop=1.5, near=5, tune=SONGS[::3], test=[s for i, s in enumerate(SONGS) if i % 3], title="Music: verse, chorus and others"),
    "code languages": dict(load=code, unit="million lines", feats=["code words"], win=30, hop=6, near=6, tune=[f"tuning mix {i}" for i in range(4)], test=[f"mix {i}" for i in range(8)], title="Code: languages"),
    "code projects": dict(load=projects, unit="million lines", feats=["code words"], win=30, hop=6, near=6, tune=[f"tuning mix {i}" for i in range(4)], test=[f"mix {i}" for i in range(8)], title="Code: Python projects"),
}


def record(domain, name, win=None, hop=None, voice=True):
    """load, with the results kept on disk until the domain's `version` changes."""
    global VOICE
    import pickle
    D = DOMAINS[domain]; win, hop = win or D["win"], hop or D["hop"]; folder = CACHE / "seg"; folder.mkdir(exist_ok=True); file = lambda v: folder / f"{domain}-{name}-{win}-{hop}-{v}{D.get('version', '')}.pkl"
    f = file(True) if file(True).exists() else file(voice)
    if f.exists(): return pickle.loads(f.read_bytes())
    VOICE = voice; r = D["load"](name, win, hop); VOICE = True; part = f.with_suffix(".part"); part.write_bytes(pickle.dumps(r)); part.replace(f); return r
