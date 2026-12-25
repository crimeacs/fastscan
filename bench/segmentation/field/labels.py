"""True labels of the real field recordings, as events and per window. labels.py prints how usable each set is, before any audio is read."""
import csv, re, sys
from pathlib import Path
import numpy as np
F = Path.home() / ".cache/fastscan-field/zenodo"; WIN, HOP = 1.5, 1.
UNKNOWN = {"????", "unknown", "UNKN", "?"}


def events(kind):
    """{recording: [(start, end, class)]}. Powdermill's five-minute pieces are joined into their four recordings."""
    R = {}
    if kind in ("coffee", "sierra"):
        for r in csv.DictReader(open(F / kind / "annotations.csv")): R.setdefault(r["Filename"].removesuffix(".flac"), []).append((float(r["Start Time (s)"]), float(r["End Time (s)"]), r["Species eBird Code"].strip()))
    elif kind == "powdermill":
        for f in sorted((F / kind / "labels").rglob("*.txt")):
            m = re.match(r"Recording_(\d+)_Segment_(\d+)", f.name)
            if not m: continue
            for r in csv.DictReader(open(f), delimiter="\t"): R.setdefault(f"Recording_{m[1]}", []).append((300 * (int(m[2]) - 1) + float(r["Begin Time (s)"]), 300 * (int(m[2]) - 1) + float(r["End Time (s)"]), r["Species"].strip()))
    else:
        for f in sorted((F / kind / "labels").rglob("*.ann")):
            if "non_verified" in f.parts: continue
            for l in open(f):
                c = l.rstrip("\n").split("\t"); n = [i for i, x in enumerate(c) if re.fullmatch(r"\d+(\.\d+)?", x)][:2]; R.setdefault(f.stem, []).append((float(c[n[0]]), float(c[n[1]]), c[n[1] + 1]))
    return {k: sorted(v) for k, v in R.items()}


def windows(E, length):
    """Per window: a class if exactly one is present for at least 0.2 s or half of its event, '' for none, '*' for several or an unknown one."""
    n = max(0, int((length - WIN) / HOP) + 1); a = np.arange(n) * HOP; C = sorted({e[2] for e in E}); M = np.zeros((len(C), n), bool)
    for s, e, c in E: over = np.minimum(e, a + WIN) - np.maximum(s, a); M[C.index(c)] |= over >= min(.2, .5 * (e - s)) - 1e-9 if e > s else False
    k = M.sum(0); out = np.full(n, "", object); one = k == 1; out[one] = np.array(C, object)[M.argmax(0)[one]]; out[k > 1] = "*"
    for u in UNKNOWN & set(C): out[M[C.index(u)]] = "*"
    return out


def returns(lab, gap=30):
    """Windows whose class was last present at least `gap` windows (30 s) earlier: the start of a return, up to the next pause."""
    last, start, out = {}, {}, np.zeros(len(lab), bool)
    for i, c in enumerate(lab):
        if c in ("", "*"): continue
        if c in last and i - last[c] >= gap: start[c] = True
        elif c in last and i - last[c] > 4: start[c] = False
        out[i] = start.get(c, False); last[c] = i
    return out


MOST = {"coffee": 1200, "sierra": 600}  # seconds used of each recording; the others are used whole
SETS = {"tune": ("powdermill", "tutdev"), "test": ("tuteval", "coffee", "sierra")}


def parts(kind, name, w):
    """Powdermill's long recordings are cut into parts of 20 minutes, as long as the coffee farm recordings."""
    return [(f"{name} part {i // 1200}", w[i:i + 1200]) for i in range(0, len(w), 1200)] if kind == "powdermill" else [(name, w)]


def recordings(kind):
    """{recording: labels per window} of the recordings with at least two classes of 5+ windows each and 30+ windows of a single class. Decided from the labels alone."""
    out = {}
    for n, w in ((n, w) for n, E in events(kind).items() for n, w in parts(kind, n, windows(E, MOST.get(kind, max(e[1] for e in E))))):
        one = w[(w != "") & (w != "*")].astype(str)
        if (np.unique(one, return_counts=True)[1] >= 5).sum() >= 2 and len(one) >= 30: out[n] = w
    if kind == "sierra":  # 16 recordings end 3 to 4 s before the ten minutes their labels run to: windows past the end of the sound do not count
        import soundfile; from pathlib import Path; top = Path.home() / ".cache/fastscan-field/zenodo/sierra/audio"
        for n, w in out.items(): d = soundfile.info(next(q for q in top.rglob(f"{n}.flac") if not q.name.startswith("._"))).duration; w[np.arange(len(w)) * HOP + WIN > d] = "*"
    return out


if __name__ == "__main__":
    for role, kinds in SETS.items():
        for k in kinds:
            A = np.array([(len(w), (~np.isin(w, ["", "*"])).mean(), len(set(w) - {"", "*"}), returns(w).sum()) for w in recordings(k).values()]); print(f"{role} {k:11} {len(A):3} of {len(events(k)):3} recordings, {A[:, 0].sum() / 3600:4.1f} h | one class in {A[:, 1].mean():.0%} of windows | classes: median {np.median(A[:, 2]):.0f} | windows of returns: {A[:, 3].sum():.0f} in {(A[:, 3] >= 10).sum()} recordings with 10+")
