"""Runs one leading tool on the exported recordings: run_leader.py TOOL KIND [development|test]. Each tool has its own environment.
Writes a label per window centre to sota/out/TOOL/KIND/NAME.json, for every setting that is to be chosen on development recordings."""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

S = Path.home() / ".cache/fastscan-domains/sota"; os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"; DEV = os.environ.get("LEADER_DEVICE", "cpu")


def at_centres(turns, c, hop, fill=True):
    """turns: (start, end, label). The label with the most time within half a hop of the centre; where there is none, that of the nearest turn."""
    out = []
    for v in c:
        w = {}; [w.__setitem__(l, w.get(l, 0) + min(b, v + hop / 2) - max(a, v - hop / 2)) for a, b, l in turns if a < v + hop / 2 and b > v - hop / 2]
        if w: out.append(max(w, key=w.get))
        else: out.append(min(turns, key=lambda t: max(t[0] - v, v - t[1]))[2] if turns and fill else "none")
    return [str(x) for x in out]


def smooth(lab, k):
    if k < 2: return list(lab)
    u, y = np.unique(lab, return_inverse=True); H = np.stack([np.convolve(y == i, np.ones(k), "same") for i in range(len(u))]); H[y, np.arange(len(y))] += .5; return u[H.argmax(0)].tolist()


def ahc(X):
    """Average linkage on cosine distance, cut at many heights. The height is chosen on development recordings."""
    from scipy.cluster.hierarchy import linkage, fcluster; from scipy.spatial.distance import pdist
    Z = linkage(pdist(np.asarray(X, np.float64), "cosine").clip(0), "average"); q = {f"{t:.2f}": fcluster(Z, t, "distance").tolist() for t in np.arange(.05, 1.0, .05)}; return q


def kmeans(X):
    from sklearn.cluster import KMeans; return {f"k{k}": KMeans(min(k, len(X)), n_init=3, random_state=0).fit_predict(X).tolist() for k in (2, 3, 4, 5, 6, 8, 12, 18, 25)}


def diarizen(M):
    import torch; from diarizen.pipelines.inference import DiariZenPipeline
    torch.set_num_threads(4); p = DiariZenPipeline.from_pretrained("BUT-FIT/diarizen-wavlm-large-s80-md"); p.to(torch.device(DEV)); p.segmentation_batch_size = p.embedding_batch_size = 4  # the default, 32, needs 11 GB
    if DEV == "mps": torch.mps.set_per_process_memory_fraction(.38); [q.register_forward_hook(lambda *_: torch.mps.empty_cache()) for q in (p._segmentation.model, getattr(p._embedding, "model_", None)) if hasattr(q, "register_forward_hook")]
    for m in M: r = p(m["wav"]); T = [(t.start, t.end, s) for t, _, s in r.itertracks(yield_label=True)]; yield m, {"default": at_centres(T, m["centres"], m["hop"])}, dict(turns=[[float(a), float(b), str(s)] for a, b, s in T])


def yasa(M):
    import mne, yasa
    for m in M:
        raw = mne.io.read_raw_edf(m["edf"], preload=False, verbose="error", include=["EEG Fpz-Cz", "EOG horizontal"]); raw.load_data(verbose="error"); x = np.load(m["npy"]); full = raw.get_data(["EEG Fpz-Cz"])[0] * 1e6; r = int(m["rate"]); probe = x[:3000]
        t0 = next(t for t in range(len(full) // r - 30) if (full[t * r:t * r + 3000] - probe).std() < .05); h = yasa.SleepStaging(raw, eeg_name="EEG Fpz-Cz", eog_name="EOG horizontal").predict(); h = np.asarray(getattr(h, "hypno", h)).astype(str); yield m, {"default": [str(h[min(int((c + t0) // 30), len(h) - 1)]) for c in m["centres"]]}, {}


def clap(M):
    from claspy.state_detection import AgglomerativeCLaPDetection
    from scipy.signal import resample_poly
    for m in M:
        x = np.load(m["npy"]).astype(np.float64); r = m.get("rate", 50.)
        if m["kind"] == "heart rhythm": x = resample_poly(x, 1, 9); r /= 9
        if m["kind"] == "aftershocks": n = 20; x = np.log(np.sqrt((x[:len(x) // n * n].reshape(-1, n) ** 2).mean(1)) + 1); r = 1.
        try: s = AgglomerativeCLaPDetection(n_jobs=4).fit_predict(x)
        except ValueError as e:
            if "at least 2 unique labels" not in str(e): raise
            s = np.zeros(len(x), int)  # it found no change point: one state for the whole recording
        yield m, {"default": [str(s[min(int(c * r), len(s) - 1)]) for c in m["centres"]]}, {}


def umap_hdbscan(M):
    """As Sainburg, Thielk and Gentner (2020): one spectrogram for each sound between two pauses, UMAP, then HDBSCAN."""
    import soundfile as sf, umap, hdbscan; from scipy.ndimage import zoom
    for m in M:
        x, rate = sf.read(m["wav"], dtype="float32"); c = np.array(m["centres"]); part = np.r_[0, np.cumsum(m["breaks"])].astype(int); I = []
        for k in range(part[-1] + 1):
            v = c[part == k]; a, b = v[0] - .005, v[-1] + .005; w = x[max(0, int(a * rate) - 128):int(b * rate) + 128]; w = np.pad(w, (0, max(0, 512 - len(w)))); F = np.log(np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(w, 256)[::32] * np.hanning(256), axis=1))[:, 4:90] + 1e-3); F = F - F.max(); I.append((F.clip(-6) + 6) / 6)
        t = [max(1, round(24 * np.log1p(len(f)) / np.log1p(max(map(len, I))))) for f in I]; V = np.zeros((len(I), 24, 43), np.float32)
        for i, f in enumerate(I): g = zoom(f, (t[i] / len(f), .5), order=1)[:24, :43]; V[i, :g.shape[0], :g.shape[1]] = g
        E = umap.UMAP(random_state=0, min_dist=.1).fit_transform(V.reshape(len(V), -1)); out = {}
        for q in (.005, .01, .02, .04): l = hdbscan.HDBSCAN(min_cluster_size=max(3, int(len(V) * q)), min_samples=1).fit_predict(E); out[str(q)] = [int(l[k]) for k in part]
        yield m, out, {}


def sliced(self, hidden_states, attention_mask=None, relative_position_embeddings=None, output_attentions=False):
    """The conformer's own attention, 1,000 rows at a time: the same sums, without holding the whole table in memory."""
    import torch
    b, t, _ = hidden_states.shape; assert self.position_embeddings_type != "relative" and attention_mask is None and not output_attentions
    x = self._apply_rotary_embedding(hidden_states, relative_position_embeddings) if self.position_embeddings_type == "rotary" else hidden_states
    q, k, v = (f(y).view(b, -1, self.num_heads, self.head_size).transpose(1, 2) for f, y in ((self.linear_q, x), (self.linear_k, x), (self.linear_v, hidden_states)))
    out = torch.cat([torch.softmax(q[:, :, i:i + 1000] @ k.transpose(-2, -1) / self.head_size ** .5, -1) @ v for i in range(0, t, 1000)], 2); return self.linear_out(out.transpose(1, 2).reshape(b, t, -1)), None


def sliced_front(seq, n=4000, edge=64):
    """The two small convolutions at the front, 4,000 time steps at a time with an overlap that is cut off again."""
    import torch; whole = seq.forward; step = seq[0].conv1.stride[1] * seq[1].conv1.stride[1]
    def forward(x):
        t = x.shape[-1]; out = []
        if t <= n + edge: return whole(x)
        for i in range(0, t, n):
            a = max(0, i - edge); y = whole(x[..., a:min(t, i + n + edge)]); out.append(y[..., (i - a) // step:][..., :n // step].clone())
        return torch.cat(out, -1)
    seq.forward = forward


def songformer(M):
    from transformers.models.wav2vec2_conformer import modeling_wav2vec2_conformer as wc; wc.Wav2Vec2ConformerSelfAttention.forward = sliced
    import torch, sys; from transformers import AutoModel
    d = str(S / "sfmodel"); sys.path.append(d); os.environ["SONGFORMER_LOCAL_DIR"] = d; torch.set_num_threads(6); net = AutoModel.from_pretrained(d, trust_remote_code=True, low_cpu_mem_usage=False).eval().to(DEV); [sliced_front(q.conv) for q in net.modules() if type(q).__name__ == "Conv2dSubsampling"]
    if DEV == "mps": torch.mps.set_per_process_memory_fraction(float(os.environ.get("LEADER_GPU", .45)))
    for m in M:
        with torch.no_grad(): r = net(m["mp3"])
        if DEV == "mps": torch.mps.empty_cache()
        T = [(float(s["start"]), float(s["end"]), s["label"]) for s in r]; yield m, {"default": at_centres(T, m["centres"], m["hop"])}, dict(turns=T)


def laplacian(M):
    """McFee and Ellis (2014), as in MSAF."""
    import scipy, numpy
    for k, v in (("float", float), ("int", int), ("bool", bool), ("complex", complex)): hasattr(numpy, k) or setattr(numpy, k, v)
    if not hasattr(scipy, "inf"): scipy.inf = np.inf
    import msaf
    for m in M: b, l = msaf.process(m["mp3"], boundaries_id="scluster", labels_id="scluster", feature="cqt"); T = [(float(p), float(q), str(int(k))) for p, q, k in zip(b, b[1:], l)]; yield m, {"default": at_centres(T, m["centres"], m["hop"])}, dict(turns=T)


ESC = "dog,rooster,pig,cow,frog,cat,hen,insects,sheep,crow,rain,sea waves,crackling fire,crickets,chirping birds,water drops,wind,pouring water,toilet flush,thunderstorm,crying baby,sneezing,clapping,breathing,coughing,footsteps,laughing,brushing teeth,snoring,drinking or sipping,door knock,mouse click,keyboard typing,door with creaking wood,can opening,washing machine,vacuum cleaner,clock alarm,clock tick,glass breaking,helicopter,chainsaw,siren,car horn,engine,train,church bells,airplane,fireworks,hand saw".split(",")


def clap_audio(M):
    import torch, soundfile as sf; from scipy.signal import resample_poly; from transformers import ClapModel, ClapProcessor
    k = "laion/larger_clap_general"; net, pr = ClapModel.from_pretrained(k).eval(), ClapProcessor.from_pretrained(k); torch.set_num_threads(6); vec = lambda o: (o if torch.is_tensor(o) else o.pooler_output)
    with torch.no_grad(): T = vec(net.get_text_features(**pr(text=[f"This is a sound of {e}" for e in ESC], return_tensors="pt", padding=True))); T = (T / T.norm(dim=1, keepdim=True)).numpy()
    for m in M:
        x, r = sf.read(m["wav"], dtype="float32"); x = resample_poly(x, 3, 1).astype(np.float32); n = int(m["win"] * 48000); W = [x[max(0, int(c * 48000) - n // 2):][:n] for c in m["centres"]]; E = []
        with torch.no_grad():
            for i in range(0, len(W), 32):
                try: p = pr(audio=W[i:i + 32], sampling_rate=48000, return_tensors="pt")
                except (TypeError, ValueError): p = pr(audios=W[i:i + 32], sampling_rate=48000, return_tensors="pt")
                E.append(vec(net.get_audio_features(**p)).numpy())
        E = np.concatenate(E); E /= np.linalg.norm(E, axis=1, keepdims=True); z = [ESC[i] for i in (E @ T.T).argmax(1)]; yield m, {f"named, smooth {q}": smooth(z, q) for q in (1, 3, 5, 7, 9)} | {f"grouped {t}": g for t, g in (ahc(E) | kmeans(E)).items()}, {}


def magika(M):
    from magika import Magika; k = Magika()
    for m in M:
        z = []
        for c in m["centres"]: a = int(c - m["win"] / 2); r = k.identify_bytes("\n".join(m["lines"][a:a + m["win"]]).encode()); z.append(str(r.dl.label if hasattr(r, "dl") else r.output.label))
        yield m, {f"smooth {q}": smooth(z, q) for q in (1, 3, 5, 9)}, {}


def qwen(M):
    import torch; from sentence_transformers import SentenceTransformer
    net = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=DEV, model_kwargs={"dtype": torch.float32}); net.max_seq_length = 512; DEV == "mps" and torch.mps.set_per_process_memory_fraction(.2)
    for m in M: a = [int(c - m["win"] / 2) for c in m["centres"]]; T = ["\n".join(m["lines"][i:i + m["win"]]) for i in a] if "lines" in m else [" ".join(m["words"][i:i + m["win"]]) for i in a]; E = net.encode(T, batch_size=16, normalize_embeddings=True); yield m, ahc(E) | kmeans(E), {}


def star(M):
    """Authorship style vectors (Huertas-Tato and others, 2022), trained to tell writers apart."""
    import torch; from transformers import AutoModel, AutoTokenizer; net, tok = AutoModel.from_pretrained("AIDA-UPM/star").eval(), AutoTokenizer.from_pretrained("roberta-large"); torch.set_num_threads(4)
    for m in M:
        T = [" ".join(m["words"][int(c - m["win"] / 2):][:m["win"]]) for c in m["centres"]]; E = []
        with torch.no_grad(): [E.append(net(**tok(T[i:i + 16], return_tensors="pt", padding=True, truncation=True, max_length=512)).pooler_output.numpy()) for i in range(0, len(T), 16)]
        E = np.concatenate(E); yield m, ahc(E) | kmeans(E), {}


def eqtransformer(M):
    import seisbench; seisbench.use_backup_repository(); import seisbench.models as sm, obspy
    net = sm.EQTransformer.from_pretrained("original")
    for m in M:
        x = np.load(m["npy"]).astype(np.float32); st = obspy.Stream([obspy.Trace(x if q == "Z" else np.zeros_like(x), dict(network="CI", station="X", channel="BH" + q, sampling_rate=20.)) for q in "ZNE"]); st.resample(100.); t0 = st[0].stats.starttime; out = {}
        for th in (.02, .05, .1, .3): D = net.classify(st, detection_threshold=th, P_threshold=th, S_threshold=th).detections; I = [(d.start_time - t0, d.end_time - t0) for d in D]; c = np.array(m["centres"]); hit = np.zeros(len(c), bool); [hit.__ior__((c > a) & (c < b)) for a, b in I]; out[str(th)] = np.where(hit, "quake", "quiet").tolist()
        yield m, out, {}


def drain(M):
    """LogCluster (Lin and others, 2016): Drain templates, counted per window and weighted by rarity, then average linkage."""
    from drain3 import TemplateMiner; from drain3.template_miner_config import TemplateMinerConfig
    for m in M:
        t = TemplateMiner(config=TemplateMinerConfig()); ids = np.array([t.add_log_message(l or "-")["cluster_id"] for l in m["lines"]]); u, y = np.unique(ids, return_inverse=True); a = [int(c - m["win"] / 2) for c in m["centres"]]; X = np.stack([np.bincount(y[i:i + m["win"]], minlength=len(u)) for i in a]).astype(np.float64); X = np.log1p(X) * np.log(len(X) / (1 + (X > 0).sum(0)) + 1); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9; yield m, ahc(X) | kmeans(X), {}


def genome(M):
    """ISEScan for mobile elements, barrnap for ribosomal RNA, tRNAscan-SE for transfer RNA."""
    B = S / "mm/envs/bio/bin"; env = os.environ | dict(PYTHONDONTWRITEBYTECODE="1", PATH=f"{S / 'FGS'}:{B}:{os.environ['PATH']}")
    for m in M:
        fa = str(Path(m["json"]).with_suffix(".fa")); o = S / "bio" / m["name"].replace(" ", "_").replace(".", ""); o.mkdir(parents=True, exist_ok=True); lab = np.zeros(m["length"], np.uint8); (o / "seq.fa").write_bytes(open(fa, "rb").read()); fa = str(o / "seq.fa")
        r = subprocess.run([B / "barrnap", "--quiet", "--threads", "3", fa], capture_output=True, text=True, env=env, check=True).stdout; [lab.__setitem__(slice(int(p[3]) - 1, int(p[4])), 1) for p in (l.split("\t") for l in r.split("\n") if l and l[0] != "#")]
        r = subprocess.run([B / "tRNAscan-SE", "-B", "--thread", "3", "-q", "--forceow", "-o", o / "trna.txt", fa], env=env, check=True, capture_output=True); [lab.__setitem__(slice(min(int(p[2]), int(p[3])) - 1, max(int(p[2]), int(p[3]))), 2) for p in (l.split() for l in open(o / "trna.txt").read().split("\n")[3:] if l)]
        subprocess.run([sys.executable, S / "ISEScan/isescan.py", "--seqfile", fa, "--output", o, "--nthread", "3"], env=env, check=True, capture_output=True); genes = sum(x.startswith(">") for x in open(next((o / "proteome").rglob("*.faa")))); assert genes > m["length"] / 3000, f"only {genes} genes found"; f = next(p for p in o.rglob("*.gff") if "proteome" not in p.parts)
        for l in open(f):
            p = l.split("\t")
            if len(p) > 5 and p[2] == "insertion_sequence": lab[int(p[3]) - 1:int(p[4])] = 3
        yield m, {"default": over_half(lab, m, 4)}, {}


def over_half(lab, m, k):
    w = m["win"]; a = (np.array(m["centres"]) - w / 2).astype(int); cnt = np.stack([np.r_[0, np.cumsum(lab == i)] for i in range(k)]); n = cnt[:, a + w] - cnt[:, a]; n[0] = np.where(n[1:].max(0) * 2 > w, 0, w); return [str(v) for v in n.argmax(0)]


def red(M):
    """Red (Girgis 2015) finds repeats with no library. Learns from all of chromosome 21."""
    import gzip; g, o = S / "red/g", S / "red/o"; g.mkdir(parents=True, exist_ok=True); o.mkdir(exist_ok=True)
    if not list(o.glob("*.bed")): (g / "chr21.fa").write_bytes(gzip.open(S.parent / "dna/chr21.fa.gz").read().upper().replace(b">CHR21", b">chr21")); subprocess.run([S / "RedSrc/bin/Red", "-gnm", g, "-rpt", o, "-frm", "2"], check=True, capture_output=True)
    R = np.loadtxt(next(o.glob("*.bed")), dtype=str, ndmin=2)[:, 1:3].astype(int)
    for m in M:
        lab = np.zeros(m["length"], np.uint8)
        for a, b in R[(R[:, 1] > m["start"]) & (R[:, 0] < m["start"] + m["length"])] - m["start"]: lab[max(a, 0):max(b, 0)] = 1
        yield m, {"default": over_half(lab, m, 2)}, {}


if __name__ == "__main__":
    tool, kind, role = sys.argv[1], sys.argv[2], sys.argv[3]; M = []
    for f in sorted((S / "work" / kind).glob("*.json")):
        m = json.loads(f.read_text()) | dict(json=str(f), kind=kind)
        if m["role"] == role: M.append(m)
    o = S / os.environ.get("LEADER_OUT", "out") / tool / kind; o.mkdir(parents=True, exist_ok=True)
    if role == "test": assert any(k.split("|")[0].split(" ")[0] == tool and k.endswith("|" + kind) for k in json.loads((Path(__file__).parent.parent / "leaders-plan.json").read_text())), "freeze the plan first"; M = [m for m in M if not (o / f"{m['name']}.json").exists()]  # each recording is run once; a run that was cut short goes on with the rest
    if "LEADER_MAX" in os.environ: M = sorted(M, key=lambda m: len(m["centres"]))[:int(os.environ["LEADER_MAX"])]  # shortest first
    t = time.time(); c = time.process_time()
    for m, labels, extra in globals()[tool](M):
        assert all(len(v) == len(m["centres"]) for v in labels.values()); (o / f"{m['name']}.json").write_text(json.dumps(dict(role=role, labels=labels, wall=time.time() - t, cpu=time.process_time() - c, **extra), default=str)); print(tool, kind, m["name"], f"{time.time() - t:.0f} s", {k: len(set(v)) for k, v in list(labels.items())[:6]}, flush=True); t = time.time(); c = time.process_time()
