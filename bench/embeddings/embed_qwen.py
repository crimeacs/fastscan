"""Usage: embed_qwen.py MODEL_DIR OUT"""
import json, sys, pathlib, torch
from sentence_transformers import SentenceTransformer
out = pathlib.Path(sys.argv[2]); s = SentenceTransformer(sys.argv[1], device="mps", model_kwargs={"torch_dtype": torch.float16}); s.max_seq_length = 64
v = s.encode(json.loads((out / "questions.json").read_text()), batch_size=128, normalize_embeddings=True).astype("float32")
v.tofile(out / f"qwen.{v.shape[1]}.f32"); print(v.shape, "nan", int((v != v).sum()))
