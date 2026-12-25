"""Ten ESC-50 clips of each of ten kinds, for models.py --check."""
import io, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); import numpy as np, soundfile as sf, domains
X, y = [], []
for k in ["dog", "rooster", "rain", "crow", "church_bells", "chainsaw", "crying_baby", "cat", "helicopter", "clock_tick"]:
    for r in [r for r in domains.esc_table() if r["category"] == k][:10]: a, sr = sf.read(io.BytesIO(domains.esc_audio()[r["at"][0]][int(r["at"][1:])].as_py()["bytes"]), dtype="float32"); a = a if a.ndim == 1 else a.mean(1); assert sr == 44100; X.append(np.resize(a, 220500)); y.append(k)
np.savez(Path.home() / ".cache/fastscan-field/esc-check.npz", x=np.stack(X), y=np.array(y)); print(len(X))
