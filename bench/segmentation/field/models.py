"""Sound encoders behind one call: load(name) gives (rate, f) with f(batch of equally long windows at that rate) -> vectors.
EAT and BEATs are written out here from their published architectures; the weights are the authors'. models.py --check tries them on ESC-50."""
import json, math, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
M = Path.home() / ".cache/fastscan-field/models"; DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def fbank(x, window):
    """torchaudio.compliance.kaldi.fbank with 128 bands at 16 kHz, no dither, for a batch."""
    f = x.unfold(1, 400, 160); f = f - f.mean(2, keepdim=True); f = f - .97 * torch.cat([f[..., :1], f[..., :-1]], 2); w = torch.hann_window(400, periodic=False, device=x.device); w = w ** .85 if window == "povey" else w
    p = torch.fft.rfft(f * w, 512).abs() ** 2; mel = lambda h: 1127 * np.log(1 + h / 700); e = np.linspace(mel(20), mel(8000), 130); m = mel(np.arange(257) * 16000 / 512)[None]; lo, mid, hi = e[:-2, None], e[1:-1, None], e[2:, None]
    B = np.maximum(0, np.minimum((m - lo) / (mid - lo), (hi - m) / (hi - mid))); B[:, 256] = 0; return torch.log((p @ torch.tensor(B.T, dtype=torch.float32, device=x.device)).clamp(min=1.1920929e-07))


def weights(folder):
    from safetensors.torch import load_file
    return {k: v.to(DEV) for k, v in load_file(next((M / folder).glob("*.safetensors"))).items()}


class EAT:
    def __init__(s): s.w = {k.removeprefix("model."): v for k, v in weights("eat").items()}
    def lin(s, n, x): return F.linear(x, s.w[n + ".weight"], s.w[n + ".bias"])
    def norm(s, n, x, eps=1e-6): return F.layer_norm(x, (768,), s.w[n + ".weight"], s.w[n + ".bias"], eps)
    def __call__(s, x, head=False):
        m = (fbank(x - x.mean(1, keepdim=True), "hann") + 4.268) / (4.569 * 2); m = F.pad(m, (0, 0, 0, -m.shape[1] % 16)); h = F.conv2d(m[:, None], s.w["local_encoder.proj.weight"], s.w["local_encoder.proj.bias"], stride=16).flatten(2).transpose(1, 2)
        T = h.shape[1] // 8; om = 1 / 10000 ** (np.arange(192) / 192); part = lambda p: np.concatenate([np.sin(np.outer(p, om)), np.cos(np.outer(p, om))], 1); t, b = np.divmod(np.arange(T * 8), 8); h = h + torch.tensor(np.c_[part(b), part(t)], dtype=torch.float32, device=h.device)
        h = s.norm("pre_norm", torch.cat([s.w["extra_tokens"].expand(len(h), -1, -1), h], 1))
        for i in range(12):
            n = f"blocks.{i}."; q, k, v = s.lin(n + "attn.qkv", h).view(len(h), -1, 3, 12, 64).permute(2, 0, 3, 1, 4); h = s.norm(n + "norm1", h + s.lin(n + "attn.proj", F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))); h = s.norm(n + "norm2", h + s.lin(n + "mlp.fc2", F.gelu(s.lin(n + "mlp.fc1", h))))
        return s.lin("head", s.norm("fc_norm", h[:, 0], 1e-5)) if head else h[:, 0]


class BEATs:
    def __init__(s):
        s.w = {k.removeprefix("backbone."): v for k, v in weights("slbeats").items()}; v = s.w["encoder.pos_conv.0.weight_v"]; s.conv = v / v.pow(2).sum((0, 1), keepdim=True).sqrt() * s.w["encoder.pos_conv.0.weight_g"]
    def lin(s, n, x): return F.linear(x, s.w[n + ".weight"], s.w[n + ".bias"])
    def norm(s, n, x): return F.layer_norm(x, x.shape[-1:], s.w[n + ".weight"], s.w[n + ".bias"])
    def __call__(s, x, head=False):
        m = (fbank(x * 2 ** 15, "povey") - 15.41663) / (2 * 6.55582); m = F.pad(m, (0, 0, 0, -m.shape[1] % 16)); h = s.lin("post_extract_proj", s.norm("layer_norm", F.conv2d(m[:, None], s.w["patch_embedding.weight"], stride=16).flatten(2).transpose(1, 2)))
        h = s.norm("encoder.layer_norm", h + F.gelu(F.conv1d(h.transpose(1, 2), s.conv, s.w["encoder.pos_conv.0.bias"], padding=64, groups=16)[..., :-1]).transpose(1, 2)); L = h.shape[1]; d = np.arange(L)[None] - np.arange(L)[:, None]; a = abs(d)
        far = 80 + np.log(np.maximum(a, 1) / 80) / math.log(800 / 80) * 80; b = (d > 0) * 160 + np.where(a < 80, a, np.minimum(far.astype(int), 159)); up = 24 ** .25
        bias = F.embedding(torch.tensor(b, device=h.device), s.w["encoder.layers.0.self_attn.relative_attention_bias.weight"]).permute(2, 0, 1)[None]
        for i in range(12):
            n = f"encoder.layers.{i}."; q, k, v = (s.lin(n + f"self_attn.{c}_proj", h).view(len(h), L, 12, 64).transpose(1, 2) for c in "qkv"); ga, gb = torch.sigmoid(s.lin(n + "self_attn.grep_linear", q).view(len(h), 12, L, 2, 4).sum(-1)).chunk(2, -1)
            gate = ga * (gb * s.w[n + "self_attn.grep_a"] - 1) + 2; o = F.scaled_dot_product_attention(q, k, v, attn_mask=gate * bias).transpose(1, 2).flatten(2); h = s.norm(n + "self_attn_layer_norm", h * up + s.lin(n + "self_attn.out_proj", o)); h = s.norm(n + "final_layer_norm", h * up + s.lin(n + "fc2", F.gelu(s.lin(n + "fc1", h))))
        return s.lin("classifier", h.mean(1)) if head else h.mean(1)


def clap(path):
    from transformers import ClapModel, ClapProcessor
    net, pr = ClapModel.from_pretrained(path).eval().to(DEV), ClapProcessor.from_pretrained(path)
    def f(x):
        W = list(x); 
        try: p = pr(audio=W, sampling_rate=48000, return_tensors="pt")
        except (TypeError, ValueError): p = pr(audios=W, sampling_rate=48000, return_tensors="pt")
        v = net.get_audio_features(**{k: a.to(DEV) for k, a in p.items() if k in ("input_features", "is_longer")}); return (v if torch.is_tensor(v) else v.pooler_output).cpu().numpy()
    return 48000, f


def perch():
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = 6; s = ort.InferenceSession(str(M / "perch/perch_v2_no_dft.onnx"), o, providers=["CPUExecutionProvider"])
    def f(x):
        y = np.zeros((len(x), 160000), np.float32); n = min(160000, x.shape[1]); a = (160000 - n) // 2; y[:, a:a + n] = x[:, -n:]; y *= .25 / np.maximum(abs(y).max(1, keepdims=True), 1e-6); return s.run(["embedding"], {"inputs": y})[0]
    return 32000, f


def spectrum(x):
    """The control: mean and spread of 20 cepstral coefficients, as fastscan's own sound feature."""
    from scipy.fft import dct
    C = dct(fbank(torch.tensor(np.ascontiguousarray(x)), "hann").numpy(), axis=2, norm="ortho")[:, :, :20]; return np.concatenate([C.mean(1), C.std(1)], 1)


def free():
    """Gives the graphics chip's spare memory back: kept, it grew to 8 GB on 5-second windows."""
    if DEV == "mps": torch.mps.empty_cache()


def load(name):
    torch.set_grad_enabled(False); wrap = lambda net: (16000, lambda x: net(torch.tensor(np.ascontiguousarray(x), device=DEV)).cpu().numpy())
    return {"CLAP larger": lambda: clap("laion/larger_clap_general"), "CLAP unfused": lambda: clap(str(M / "clap")), "EAT": lambda: wrap(EAT()), "sl-BEATs": lambda: wrap(BEATs()), "Perch 2": perch, "spectrum": lambda: (16000, spectrum)}[name]()


NAMES = ["CLAP larger", "CLAP unfused", "EAT", "sl-BEATs", "Perch 2", "spectrum"]
if __name__ == "__main__":
    import time; from collections import Counter; from scipy.signal import resample_poly
    D = np.load(M.parent / "esc-check.npz"); X, y, sr = D["x"], D["y"], 44100; kinds = list(dict.fromkeys(y.tolist()))  # written by esc_check.py
    at = lambda rate: np.stack([resample_poly(a, rate // 100, sr // 100)[:rate * 5] for a in X]).astype(np.float32); torch.set_grad_enabled(False); X16 = torch.tensor(at(16000), device=DEV)
    top = EAT()(X16, True).cpu().numpy().argmax(1); print("EAT, most common AudioSet class per kind:", {k: Counter(top[y == k].tolist()).most_common(2) for k in kinds})
    names = {v: k for k, v in json.loads((M / "slbeats/label_map.json").read_text()).items()}; top = BEATs()(X16, True).cpu().numpy().argmax(1); print("sl-BEATs:", {k: [(names[i], n) for i, n in Counter(top[y == k].tolist()).most_common(2)] for k in kinds})
    for n in NAMES:
        rate, f = load(n); x = at(rate); t = time.time(); E = f(x); t = time.time() - t; E = E - E.mean(0) if n != "spectrum" else (E - E.mean(0)) / E.std(0); E /= np.linalg.norm(E, axis=1, keepdims=True); S = E @ E.T; np.fill_diagonal(S, -9); print(f"{n:13} width {E.shape[1]:5}  nearest clip of the same kind {(y[S.argmax(1)] == y).mean():.0%}  {t:.1f} s for 100 clips of 5 s", flush=True)
