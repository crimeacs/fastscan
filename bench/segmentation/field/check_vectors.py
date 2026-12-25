"""Vectors made on a busy graphics chip, made again on the processor; and the cut Powdermill parts against the lengths expected."""
import embed, labels, models, numpy as np, torch
from scipy.signal import resample_poly
V = embed.C / "vectors"
for n, w in labels.recordings("powdermill").items():
    if n in ("Recording_1 part 0", "Recording_1 part 8", "Recording_2 part 3", "Recording_4 part 6"): x, r = embed.sound("powdermill", n); print(n, len(w), "windows,", len(x) / r, "s at", r)
def again(who, ctx, kind, n, at):
    rate, f = models.load(who); x, r = embed.sound(kind, n); g = np.gcd(r, rate); x = resample_poly(x, rate // g, r // g).astype(np.float32); k = int(ctx * rate); x = np.concatenate([np.zeros(k, np.float32), x, np.zeros(rate * 2, np.float32)]); e = f(np.stack([x[a:a + k] for a in ((np.array(at) + 1.5) * rate).astype(int)])); old = np.load(V / kind / f"{who} {ctx:g}" / f"{n}.npy")[at]; print(f"{who} {ctx:g}, {kind} {n}: lowest cosine with the saved vectors", ((e * old).sum(1) / np.linalg.norm(e, axis=1) / np.linalg.norm(old, axis=1)).min().round(5), flush=True)
again("spectrum", 1.5, "powdermill", "Recording_1 part 1", [0, 600, 1190])
models.DEV = "cpu"; torch.set_num_threads(3)
for who, ctx in (("EAT", 1.5), ("sl-BEATs", 5), ("CLAP larger", 1.5), ("CLAP unfused", 5)): again(who, ctx, "tutdev", "b003", [10, 60, 120, 200])
