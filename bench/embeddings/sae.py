"""A learned sparse code: a TopK autoencoder with 2,048 features of which 64 are on. Also its control, 2,048 random
directions of which the 64 strongest are on. Trained on the corpus only. Usage: sae.py OUT"""
import pathlib, sys, time, numpy as np, torch
out = pathlib.Path(sys.argv[1]); D, F, K, dev = 1024, 2048, 64, "mps"; torch.manual_seed(0); t = time.time()
load = lambda n: torch.from_numpy(np.fromfile(out / f"{n}.1024.f16", np.float16).reshape(-1, D).astype("float32"))
X = load("corpus"); mean = X.mean(0); norm = lambda v: torch.nn.functional.normalize(v - mean, dim=1)
X = norm(X).to(dev); held = norm(load("held")).to(dev); half = norm(load("half")).to(dev)
dec = torch.nn.functional.normalize(torch.randn(F, D, device=dev), dim=1).requires_grad_(); enc = dec.detach().clone().requires_grad_(); bias = torch.zeros(F, device=dev, requires_grad=True)
opt = torch.optim.Adam([dec, enc, bias], lr=1e-3); last = torch.zeros(F, device=dev); steps = 5000
def code(x):
    a = x @ enc.T + bias; v, i = a.topk(K, 1); return a, torch.zeros_like(a).scatter(1, i, v.relu())
for step in range(steps):
    for g in opt.param_groups: g["lr"] = 1e-3 * min(1, (steps - step) / 1000)
    x = X[torch.randint(len(X), (4096,), device=dev)]; a, z = code(x); err = x - z @ dec; loss = err.pow(2).sum(1).mean()
    last = torch.where((z > 0).any(0), 0, last + 1); dead = last > 100
    if dead.any():   # features that are never on learn what the others leave out
        v, i = a.masked_fill(~dead, -1e9).topk(min(K, int(dead.sum())), 1); loss = loss + (err.detach() - torch.zeros_like(a).scatter(1, i, v.relu()) @ dec).pow(2).sum(1).mean() / 32
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): dec /= dec.norm(dim=1, keepdim=True)
R = torch.nn.functional.normalize(torch.randn(F, D, device=dev), dim=1)
with torch.no_grad():
    h = held - code(held)[1] @ dec; print(f"held-out variance explained {1 - h.pow(2).sum().item() / (held - held.mean(0)).pow(2).sum().item():.3f}, features never on {int((last > 100).sum())}, {time.time() - t:.0f} s")
    for name, V in (("corpus", X), ("held", held), ("half", half)):
        for tag in ("sae", "random"):
            rows = []
            for a in range(0, len(V), 8192):
                s = V[a:a + 8192] @ enc.T + bias if tag == "sae" else V[a:a + 8192] @ R.T
                rows.append(np.packbits(torch.zeros_like(s, dtype=torch.uint8).scatter_(1, s.topk(K, 1).indices, 1).cpu().numpy(), axis=1, bitorder="little"))
            np.concatenate(rows).tofile(out / f"{name}.1024.{tag}.rows")
