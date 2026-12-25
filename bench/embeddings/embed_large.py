"""Usage: embed_large.py MODEL_DIR OUT   (writes corpus, held and half .1024.f16; continues where it stopped)"""
import json, pathlib, sys, time, numpy as np, torch
from sentence_transformers import SentenceTransformer
out = pathlib.Path(sys.argv[2]); T = json.load(open(out / "texts.json"))
s = SentenceTransformer(sys.argv[1], device="mps", model_kwargs={"torch_dtype": torch.float16}); s.max_seq_length = 64; t = time.time()
for name in ("held", "half", "corpus"):
    part = out / f"{name}.1024.f16"; done = part.stat().st_size // 2048 if part.exists() else 0
    with open(part, "ab") as f:
        for a in range(done, len(T[name]), 8000):
            s.encode(T[name][a:a + 8000], batch_size=256, normalize_embeddings=True).astype("float16").tofile(f); f.flush(); print(name, a, round(time.time() - t), flush=True)
print("done")
