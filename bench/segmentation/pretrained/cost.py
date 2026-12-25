"""Cycles and instructions of the CLAP model for 64 windows, after loading and one warm-up."""
import ctypes, os, json
from pathlib import Path
import numpy as np, torch, soundfile as sf; from scipy.signal import resample_poly; from transformers import ClapModel, ClapProcessor
lib = ctypes.CDLL("/usr/lib/libproc.dylib")
def count(): b = (ctypes.c_uint64 * 66)(); assert lib.proc_pid_rusage(os.getpid(), 6, b) == 0; return np.array([b[32], b[31]], float)
k = "laion/larger_clap_general"; net, pr = ClapModel.from_pretrained(k).eval(), ClapProcessor.from_pretrained(k); torch.set_num_threads(4)
m = json.loads((Path.home() / ".cache/fastscan-domains/sota/work/soundscapes/fold 1 mix 0.json").read_text()); x, r = sf.read(m["wav"], dtype="float32"); x = resample_poly(x, 3, 1).astype(np.float32); W = [x[max(0, int(c * 48000) - 36000):][:72000] for c in m["centres"][:64]]
def go():
    try: p = pr(audio=W, sampling_rate=48000, return_tensors="pt")
    except (TypeError, ValueError): p = pr(audios=W, sampling_rate=48000, return_tensors="pt")
    with torch.no_grad(): net.get_audio_features(**p)
go()
for _ in range(2): a = count(); go(); c = count() - a; print(f"a window: {c[0] / 64 / 1e6:.0f} million cycles, {c[1] / 64 / 1e6:.0f} million instructions")
