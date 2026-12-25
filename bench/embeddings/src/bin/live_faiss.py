"""The rivals of live_index.rs on the same codes, archive and queries: FAISS binary scan, IVF and HNSW, one thread.
live_faiss.py VECTORS.f32 DIMS ROWS ivf|hnsw      Cycles are read from the system, as eval/src/counters.rs does."""
import ctypes, os, sys
from pathlib import Path
import numpy as np, faiss
faiss.omp_set_num_threads(1); d, n, which = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; Q = 1000
lib = ctypes.CDLL("/usr/lib/libproc.dylib")
def count(): b = (ctypes.c_uint64 * 66)(); assert lib.proc_pid_rusage(os.getpid(), 6, b) == 0; return np.array([b[32], b[31]], float) / 1e6
def cost(f): a = count(); r = f(); return r, count() - a
x = np.fromfile(sys.argv[1], np.float32).reshape(-1, d); codes = np.zeros((len(x), 256), np.uint8); p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
ctypes.CDLL(str(Path.home() / ".cache/fastscan-domains/bridge/release/libbridge.dylib")).dense(p(x), ctypes.c_size_t(len(x)), ctypes.c_size_t(d), ctypes.c_bool(True), p(codes)); del x
o = list(range(len(codes))); s = 7
for i in range(len(o) - 1, 0, -1): s = (s * 6364136223846793005 + 1442695040888963407) & (2**64 - 1); j = (s >> 33) % (i + 1); o[i], o[j] = o[j], o[i]
q, base = codes[o[:Q]], codes[o[Q:Q + n]]; far = {t: 320 - 2 * int(np.ceil(320 * t / (1 + t) - 1e-9)) for t in (.26, .41, .5)}
flat = faiss.IndexBinaryFlat(2048); flat.add(base); (L, D, I), c = cost(lambda: flat.range_search(q, far[.26] + 1)); who = np.repeat(np.arange(Q), np.diff(L.astype(np.int64))); T = {t: set(zip(who[D <= h], I[D <= h])) for t, h in far.items()}
print(f"faiss {faiss.__version__}, {n} rows; true pairs", {t: len(v) for t, v in T.items()}, f"| full scan {c[0] / Q:.4f} M cycles a query", flush=True)
def show(name, t, found, c): print(f"  {name:28} limit {t}: query {c[0] / Q:.4f} M cycles {c[1] / Q:.4f} M instr, {100 * len(found & T[t]) / len(T[t]):.1f}% found", flush=True)
if which == "ivf":
    for lists in (512, 2048):
        ix = faiss.IndexBinaryIVF(faiss.IndexBinaryFlat(2048), 2048, lists); ix.own_fields = False; _, a = cost(lambda: ix.train(base[:min(n, lists * 40)])); _, b = cost(lambda: ix.add(base)); print(f" IVF {lists}: train {a[0] / 1e3:.1f} G cycles, insert {b[0] / n:.4f} M cycles a row", flush=True)
        for probe in (1, 2, 4, 8, 16, 32, 64, 128):
            ix.nprobe = probe
            for t, h in far.items(): (L, D, I), c = cost(lambda: ix.range_search(q, h + 1)); show(f"IVF {lists}, probe {probe}", t, set(zip(np.repeat(np.arange(Q), np.diff(L.astype(np.int64))), I)), c)
else:
    M = int(sys.argv[5]); ix = faiss.IndexBinaryHNSW(2048, M); ix.hnsw.efConstruction = 100; _, b = cost(lambda: ix.add(base)); print(f" HNSW {M}: insert {b[0] / n:.4f} M cycles {b[1] / n:.4f} M instr a row", flush=True)
    for ef in (8, 16, 32, 64, 128, 256, 512):
        ix.hnsw.efSearch = ef; k = ef; (D, I), c = cost(lambda: ix.search(q, k)); w = np.repeat(np.arange(Q), k).reshape(Q, k)
        for t, h in far.items(): ok = (D <= h) & (I >= 0); show(f"HNSW {M}, ef {ef}", t, set(zip(w[ok], I[ok])), c)
