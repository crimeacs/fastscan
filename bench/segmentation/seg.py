"""Similarity segmentation: windows -> fingerprints -> all pairs -> groups -> a coloured timeline.

Everything here is the same for all kinds of data. A domain (domains.py) only says how a window becomes numbers
or a set of items. No labels are used, except by the scores at the end.
"""
import ctypes, os, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache/fastscan-domains"
sys.path.insert(0, str(CACHE / "mod"))
_so = CACHE / "liblouvain.dylib"
if not _so.exists() or _so.stat().st_mtime < (HERE / "louvain.c").stat().st_mtime:
    subprocess.run(["/usr/bin/clang", "-O3", "-shared", "-fPIC", str(HERE / "louvain.c"), "-o", str(_so)], check=True)
_L = ctypes.CDLL(str(_so))
_E = ctypes.CDLL(str(CACHE / "enc/target/release/libenc.dylib"))
_p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
_E.wave.restype = ctypes.c_size_t


# ---------- fingerprints (fastscan's Rust encoders) ----------
def fly(X):
    """Vectors -> 2,048 bits, 160 set (encode::fly_f32)."""
    X = np.ascontiguousarray(X, np.float32); out = np.zeros((len(X), 256), np.uint8)
    _E.fly(_p(X), ctypes.c_size_t(len(X)), ctypes.c_size_t(X.shape[1]), _p(out)); return out


def oph(sets):
    """Sets of 64-bit items -> 2,048 bits, 128 set (encode::oph_shingles)."""
    flat = np.concatenate(sets).astype(np.uint64) if sets else np.zeros(0, np.uint64)
    ends = np.cumsum([len(s) for s in sets]).astype(np.uint64); out = np.zeros((len(sets), 256), np.uint8)
    _E.oph(_p(flat), _p(ends), ctypes.c_size_t(len(sets)), _p(out)); return out


def wave(x, rate, lo, hi, window, lag, length, step, keep=200, rows=32):
    """A trace -> FAST-style Haar fingerprints (fingerprint::fingerprints)."""
    x = np.ascontiguousarray(x, np.float32); out = np.zeros((int(len(x) / rate / lag / step) + 8, 256), np.uint8)
    d, z = ctypes.c_double, ctypes.c_size_t
    n = _E.wave(_p(x), z(len(x)), d(rate), d(lo), d(hi), d(window), d(lag), z(length), z(step), z(keep), z(rows), _p(out), z(out.size))
    return out[:n]


def standard(X):
    X = np.asarray(X, np.float32); X = (X - X.mean(0)) / (X.std(0) + 1e-6); return np.clip(X, -5, 5)


# ---------- similarity ----------
class Bits:
    """Tanimoto similarity of fingerprints."""
    def __init__(s, rows): s.rows = rows; s.A = np.unpackbits(rows, axis=1).astype(np.float32); s.n = s.A.sum(1); s.N = len(rows)
    def block(s, i, j=slice(None)): x = s.A[i] @ s.A[j].T; return x / np.maximum(s.n[i][:, None] + s.n[j][None] - x, 1)
    def pairs(s, a, b): x = np.einsum("ij,ij->i", s.A[a], s.A[b]); return x / np.maximum(s.n[a] + s.n[b] - x, 1)


class Cosine:
    """The same features without fingerprints."""
    def __init__(s, X): s.A = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9); s.N = len(X)
    def block(s, i, j=slice(None)): return s.A[i] @ s.A[j].T
    def pairs(s, a, b): return np.einsum("ij,ij->i", s.A[a], s.A[b])


class Jaccard:
    """The same sets without fingerprints."""
    def __init__(s, sets):
        from scipy.sparse import csr_matrix
        _, col = np.unique(np.concatenate(sets), return_inverse=True); s.n = np.array([len(x) for x in sets], np.float32); s.N = len(sets)
        s.A = csr_matrix((np.ones(len(col), np.float32), col, np.r_[0, np.cumsum(s.n)].astype(np.int64)), shape=(s.N, col.max() + 1))
    def block(s, i, j=slice(None)): x = (s.A[i] @ s.A[j].T).toarray(); return x / np.maximum(s.n[i][:, None] + s.n[j][None] - x, 1)
    def pairs(s, a, b): x = np.asarray(s.A[a].multiply(s.A[b]).sum(1)).ravel(); return x / np.maximum(s.n[a] + s.n[b] - x, 1)


def level(sim, part, near, seed=0):
    """The similarity that a share `part` of random pairs, not close in time, stays below."""
    if not hasattr(sim, "sample"):
        r = np.random.default_rng(seed); a, b = r.integers(0, sim.N, (2, 400_000)); ok = abs(a - b) >= near
        a, b = a[ok], b[ok]; sim.sample = np.sort(np.concatenate([sim.pairs(a[k:k + 20000], b[k:k + 20000]) for k in range(0, len(a), 20000)]))
    return float(np.quantile(sim.sample, part))


LINKS = 60  # each window keeps its strongest links


def links(sim, t, near, far=None):
    """Pairs of windows at least `near` apart (and at most `far`) with similarity of at least t."""
    I, J, V = [], [], []; at = np.arange(sim.N)
    for k in range(0, sim.N, 1000):
        i = at[k:k + 1000]; S = sim.block(slice(k, k + 1000)); gap = abs(i[:, None] - at[None])
        S[gap < near] = -9
        if far: S[gap > far] = -9
        if sim.N > LINKS: top = np.argpartition(-S, LINKS, axis=1)[:, :LINKS]
        else: top = np.tile(at, (len(i), 1))
        v = np.take_along_axis(S, top, 1); r, c = np.nonzero(v >= t); I.append(i[r]); J.append(top[r, c]); V.append(v[r, c])
    I, J, V = map(np.concatenate, (I, J, V)); a, b = np.minimum(I, J), np.maximum(I, J)
    _, first = np.unique(a.astype(np.int64) * sim.N + b, return_index=True); return a[first], b[first], V[first]


# ---------- groups ----------
def communities(n, a, b, v, t, resolution):
    w = np.ascontiguousarray((v - t) / max(1 - t, 1e-3) + 0.02, np.float64); out = np.zeros(n, np.int32)
    a, b = np.ascontiguousarray(a, np.int32), np.ascontiguousarray(b, np.int32)
    _L.louvain(ctypes.c_int(n), ctypes.c_long(len(a)), _p(a), _p(b), _p(w), ctypes.c_double(resolution), _p(out)); return out


def colour(n, a, b, v, t, resolution, switch, least=4):
    """Groups of windows, 0 for windows like no other, and the timeline smoothed by the cost of a switch."""
    if len(a) == 0: return np.zeros(n, int)
    raw = communities(n, a, b, v, t, resolution); size = np.bincount(raw, minlength=n); keep = np.flatnonzero(size >= least)
    keep = keep[np.argsort(-size[keep])][:60]; K = len(keep) + 1; new = np.zeros(n, int); new[keep] = np.arange(1, K); g = new[raw]
    # How well each window fits each group: the mean of its five strongest links into it.
    x = (v - t) / max(1 - t, 1e-3) + 0.02; I, J, V = np.r_[a, b], np.r_[b, a], np.r_[x, x]; G = g[J]; ok = G > 0; I, V, G = I[ok], V[ok], G[ok]
    fit = np.zeros((n, K)); key = I.astype(np.int64) * K + G; o = np.lexsort((-V, key)); key, V = key[o], V[o]
    start = np.r_[True, key[1:] != key[:-1]] if len(key) else np.zeros(0, bool); rank = np.arange(len(key)) - np.maximum.accumulate(np.where(start, np.arange(len(key)), 0))
    top = rank < 5; np.add.at(fit.ravel(), key[top], V[top] / 5); unit = np.median(fit.max(1)[fit.max(1) > 0]) if fit.any() else 1; fit /= unit; fit[:, 0] = 0.05
    path = np.zeros(n, np.int32); _L.smooth(ctypes.c_int(n), ctypes.c_int(K), _p(fit), ctypes.c_double(switch), _p(path))
    return path


def segment(sim, near, part, resolution, switch, far=None):
    t = max(level(sim, part, near), 1e-3); a, b, v = links(sim, t, near, far); return colour(sim.N, a, b, v, t, resolution, switch), t


# ---------- scores ----------
def ami(truth, found):
    from sklearn.metrics import adjusted_mutual_info_score as f
    return float(f(np.unique(truth, return_inverse=True)[1], found))


def edges(labels, centres, breaks=None):
    """Times at which the label changes. Changes across a gap in the timeline do not count."""
    c = np.flatnonzero(labels[1:] != labels[:-1])
    if breaks is not None: c = c[~breaks[c]]
    return (centres[c] + centres[c + 1]) / 2


def boundary_f1(true, found, tol):
    """One-to-one: every true boundary can be used once."""
    i = j = hit = 0; true, found = np.sort(true), np.sort(found)
    while i < len(true) and j < len(found):
        if abs(true[i] - found[j]) <= tol: hit += 1; i += 1; j += 1
        elif true[i] < found[j]: i += 1
        else: j += 1
    return 2 * hit / max(len(true) + len(found), 1)


def cpu(): return time.process_time()
