"""FAISS on the same task: all pairs within a limit that keeps 90% of the duplicates among the first 20,000 rows.
Usage: faiss_scale.py CORPUS.1024.f16 LABELS.u32 THREADS SIZE.."""
import ctypes, json, os, sys, time, faiss, numpy as np
D = 1024; faiss.omp_set_num_threads(int(sys.argv[3])); sizes = [int(x) for x in sys.argv[4:]]
X = np.fromfile(sys.argv[1], np.float16, count=max(sizes) * D).reshape(-1, D).astype("float32"); X -= np.fromfile(sys.argv[1], np.float16).reshape(-1, D).mean(0, dtype="float64").astype("float32"); faiss.normalize_L2(X)
L = np.fromfile(sys.argv[2], np.uint32).reshape(-1, 3).astype(np.int64); L = L[L[:, 2] == 1][:, :2]
B = np.packbits(X > 0, axis=1, bitorder="little"); C = L[L[:, 1] < 20_000]
KEEP = float(os.environ.get('KEEP', .9))  # part of the calibration duplicates that the limit keeps
cos = float(np.quantile((X[C[:, 0]] * X[C[:, 1]]).sum(1), 1 - KEEP)); ham = int(np.quantile(np.bitwise_count(B[C[:, 0]] ^ B[C[:, 1]]).sum(1), KEEP)) + 1
class Usage(ctypes.Structure): _fields_ = [("uuid", ctypes.c_uint8 * 16), ("words", ctypes.c_uint64 * 64)]
def used():  # instructions, cycles, cycles on fast cores; the fields of eval/src/offsets.rs
    u = Usage(); assert ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 6, ctypes.byref(u)) == 0
    return np.array([u.words[29], u.words[30], u.words[39]], dtype=np.float64)
def run(name, n, make):
  for _ in range(int(os.environ.get("REPEAT", 1))):
    t, c = time.time(), used(); lims, _, J = make(); w, c = time.time() - t, used() - c
    I = np.repeat(np.arange(n), np.diff(lims.astype(np.int64))); keep = I < J; keys = np.unique(I[keep] * n + J[keep]); S = L[(L[:, 1] < n) & ((L[:, 1] >= 20_000) | (n <= 20_000))]
    print(json.dumps(dict(kind="scale", keep=KEEP, code=name.split(":")[0], how=name.split(":")[1], rows=n, gcycles=round(c[1] / 1e9, 3), ginstructions=round(c[0] / 1e9, 3), on_fast_cores=round(c[2] / c[1], 3), wall=round(w, 3), pairs=len(keys), same=round(float(np.isin(S[:, 0] * n + S[:, 1], keys).mean()), 4), scored=len(S))), flush=True)
if os.environ.get("ONLY8"): PROBES, FLOAT = (8,), ()
else: PROBES, FLOAT = (8, 32), (4, 16)
for n in sizes:
    x, b, lists = X[:n], B[:n], int(4 * n ** .5)
    def flat(): i = faiss.IndexBinaryFlat(D); i.add(b); return i.range_search(b, ham)
    if n <= 80_000 and KEEP == .9: run("1-bit:FAISS every pair", n, flat)
    for probe in PROBES:
        def bivf():
            q = faiss.IndexBinaryFlat(D); i = faiss.IndexBinaryIVF(q, D, lists); i.cp.niter = 5
            i.train(b[: 40 * lists].copy()); i.add(b); i.nprobe = probe; return i.range_search(b, ham)
        run(f"1-bit:FAISS IVF {probe}", n, bivf)
    for probe in FLOAT:
        def ivf():
            q = faiss.IndexFlatIP(D); i = faiss.IndexIVFFlat(q, D, lists, faiss.METRIC_INNER_PRODUCT); i.cp.niter = 5
            i.train(x[: 40 * lists]); i.add(x); i.nprobe = probe; return i.range_search(x, cos)
        run(f"float:FAISS IVF {probe}", n, ivf)
