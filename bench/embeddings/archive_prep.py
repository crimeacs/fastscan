"""Real sound vectors for the archive test: a new recording asked against older ones. archive_prep.py "ENC CTX" OUT
One recording in twenty of each set is held out for the 1,000 queries. Rows are centred by the archive's mean and scaled to length 1, so every method sees the same numbers.
The cosine limits are those that give 1, 10, 100 and 1,000 matches a query on average, from the exact scan."""
import json, sys
from pathlib import Path
import numpy as np
V = Path.home() / ".cache/fastscan-field/vectors"; r = np.random.default_rng(7); A, B = [], []
for kind in sorted(p.name for p in V.iterdir()):
    f = sorted((V / kind / sys.argv[1]).glob("*.npy")); held = set(r.permutation(len(f))[:max(1, len(f) // 20)])
    for i, p in enumerate(f): (B if i in held else A).append(np.load(p).astype(np.float32))
a, b = np.concatenate(A), np.concatenate(B); a = a[r.permutation(len(a))]; b = b[r.permutation(len(b))[:1000]]; m = a.mean(0)
a, b = ((x - m) / np.maximum(np.linalg.norm(x - m, axis=1, keepdims=True), 1e-9) for x in (a, b)); out = Path(sys.argv[2])
s = np.sort((b @ a.T).ravel())[::-1]; t = {k: round(float(s[k * len(b)]), 4) for k in (1, 10, 100, 1000)}
a.tofile(f"{out}.a.f32"); b.tofile(f"{out}.q.f32"); json.dump({"encoder": sys.argv[1], "dims": a.shape[1], "archive": len(a), "queries": len(b), "held recordings": len(B), "cosine for matches per query": t}, open(f"{out}.json", "w")); print(open(f"{out}.json").read())
