"""Vectors of pretrained models for the windows of each recording, as leaders/run_leader.py made them (it kept only the groups).
embed.py qwen|clap KIND...   writes ~/.cache/fastscan-domains/pretrained/KIND/NAME.npy"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
S = Path.home() / ".cache/fastscan-domains"; tool, kinds = sys.argv[1], sys.argv[2:]
def todo():
    for k in kinds:
        for f in sorted((S / "sota/work" / k).glob("*.json")):
            o = S / "pretrained" / k / f"{f.stem}.npy"
            if not o.exists(): o.parent.mkdir(parents=True, exist_ok=True); yield json.loads(f.read_text()), o
def save(o, E, t): E = np.asarray(E, np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True); np.save(o, E); print(o.parent.name, o.stem, E.shape, f"{time.time() - t:.0f} s", flush=True)
if tool == "qwen":
    from sentence_transformers import SentenceTransformer
    net = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="mps", model_kwargs={"dtype": torch.float32}); net.max_seq_length = 512
    for m, o in todo():
        t = time.time(); a = [int(c - m["win"] / 2) for c in m["centres"]]; T = ["\n".join(m["lines"][i:i + m["win"]]) for i in a] if "lines" in m else [" ".join(m["words"][i:i + m["win"]]) for i in a]; save(o, net.encode(T, batch_size=32, normalize_embeddings=True), t)
else:
    import soundfile as sf; from scipy.signal import resample_poly; from transformers import ClapModel, ClapProcessor
    k = "laion/larger_clap_general"; net, pr = ClapModel.from_pretrained(k).eval(), ClapProcessor.from_pretrained(k); torch.set_num_threads(6)
    for m, o in todo():
        t = time.time(); x, r = sf.read(m["wav"], dtype="float32"); x = resample_poly(x, 3, 1).astype(np.float32); n = int(m["win"] * 48000); W = [x[max(0, int(c * 48000) - n // 2):][:n] for c in m["centres"]]; E = []
        with torch.no_grad():
            for i in range(0, len(W), 32):
                try: p = pr(audio=W[i:i + 32], sampling_rate=48000, return_tensors="pt")
                except (TypeError, ValueError): p = pr(audios=W[i:i + 32], sampling_rate=48000, return_tensors="pt")
                v = net.get_audio_features(**p); E.append((v if torch.is_tensor(v) else v.pooler_output).numpy())
        save(o, np.concatenate(E), t)
