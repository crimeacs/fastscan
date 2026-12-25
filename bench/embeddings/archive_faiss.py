"""FAISS on the original vectors, same archive and queries as archive.rs, one thread. archive_faiss.py STEM DIMS ROWS COSINES(,) ivf|sq8|hnsw
Distances use FAISS's own vector code, not the matrix unit, whose work a cycle count would hide. Found = share of the pairs at or above the cosine."""
import ctypes, os, sys
import numpy as np, faiss
faiss.omp_set_num_threads(1); faiss.cvar.distance_compute_blas_threshold = 10**9
stem, d, n, cos, which = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [float(c) for c in sys.argv[4].split(",")], sys.argv[5]
lib = ctypes.CDLL("/usr/lib/libproc.dylib")
def count(): b = (ctypes.c_uint64 * 66)(); assert lib.proc_pid_rusage(os.getpid(), 6, b) == 0; return np.array([b[32], b[31]], float) / 1e6
def cost(f): a = count(); r = f(); return r, count() - a
x = np.fromfile(f"{stem}.a.f32", np.float32).reshape(-1, d)[:n]; q = np.fromfile(f"{stem}.q.f32", np.float32).reshape(-1, d); Q = len(q); IP = faiss.METRIC_INNER_PRODUCT
S = q @ x.T; T = [int((S >= c).sum()) for c in cos]
def pairs(L, I): w = np.repeat(np.arange(Q), np.diff(L.astype(np.int64))); return S[w, I]
print(f"faiss {faiss.__version__}, {n} rows, pairs {T}", flush=True)
if which != "hnsw":
    for lists in (256, 1024):
        z = faiss.IndexFlatIP(d); ix = faiss.IndexIVFFlat(z, d, lists, IP) if which == "ivf" else faiss.IndexIVFScalarQuantizer(z, d, lists, faiss.ScalarQuantizer.QT_8bit, IP)
        _, a = cost(lambda: ix.train(x[:lists * 40])); _, b = cost(lambda: ix.add(x)); print(f"{which} {lists}: train {a[0] / n:.4f}, insert {b[0] / n:.4f} M cycles {b[1] / n:.4f} M instr a row", flush=True)
        for p in (1, 2, 4, 8, 16, 32, 64, 128):
            ix.nprobe = p; out = []
            for c, t in zip(cos, T): (L, D, I), k = cost(lambda: ix.range_search(q, c - (.01 if which == "sq8" else 0))); s = pairs(L, I); out.append(f"{k[0] / Q:.4f}/{k[1] / Q:.4f}/{100 * (s >= c).sum() / t:.1f}")
            print(f"{which} {lists} probe {p}: M cycles / M instr / found % at each cosine  " + "  ".join(out), flush=True)
else:
    ix = faiss.IndexHNSWFlat(d, 16, IP); ix.hnsw.efConstruction = 100; _, b = cost(lambda: ix.add(x)); print(f"hnsw 16: insert {b[0] / n:.4f} M cycles {b[1] / n:.4f} M instr a row", flush=True)
    for ef in (16, 32, 64, 128, 256, 512, 1024, 2048):
        ix.hnsw.efSearch = ef; (D, I), k = cost(lambda: ix.search(q, ef)); g = I >= 0; s = np.take_along_axis(S, np.maximum(I, 0), 1)
        print(f"hnsw 16 ef {ef}: M cycles / M instr / found % at each cosine  {k[0] / Q:.4f}/{k[1] / Q:.4f}  " + " ".join(f"{100 * ((s >= c) & g).sum() / t:.1f}" for c, t in zip(cos, T)), flush=True)
