"""Cycles and instructions of a leading tool: count_leader.py TOOL KIND [how many development recordings]. Runs run_leader.py's own code.
Counts this process and all processes it starts (read every 10 ms, so up to the last 10 ms of each is missed). Loading the model is kept apart.
Development recordings only: the scored ones are not run again. Appends to results-cycles.jsonl."""
import ctypes, json, os, sys, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.dont_write_bytecode = True
import run_leader as R
C = ctypes.CDLL(None)


class Usage(ctypes.Structure): _fields_ = [("uuid", ctypes.c_uint8 * 16), ("words", ctypes.c_uint64 * 64)]


def read(pid):
    u = Usage(); return (u.words[29], u.words[30], u.words[32]) if C.proc_pid_rusage(pid, 6, ctypes.byref(u)) == 0 else None  # instructions, cycles, cycles on fast cores


kids, stop = {}, False


def below(pid, depth=0):
    b = (ctypes.c_int * 512)(); n = C.proc_listchildpids(pid, b, ctypes.sizeof(b))
    for p in list(b)[:max(n, 0)]:
        if p > 0 and depth < 8: yield p; yield from below(p, depth + 1)


def watch():
    me = os.getpid()
    while not stop:
        for p in set(below(me)):
            u = read(p)
            if u and u[1] >= kids.get(p, (0, 0))[1]: kids[p] = u
        time.sleep(.01)


def total(): a = read(os.getpid()); k = list(kids.values()); return dict(own=a, kids=tuple(sum(x[i] for x in k) for i in range(3)), wall=time.time())


if __name__ == "__main__":
    tool, kind = sys.argv[1:3]; many = int(sys.argv[3]) if len(sys.argv) > 3 else 2; M = [json.loads(f.read_text()) | dict(json=str(f), kind=kind) for f in sorted((R.S / "work" / kind).glob("*.json"))]
    M = sorted((m for m in M if m["role"] == "development"), key=lambda m: len(m["centres"]))[:many]; at = []; t0 = total()
    if tool == "red":  # it keeps its result on disk: give it an empty folder
        import tempfile; d = Path(tempfile.mkdtemp()); [(d / p.name).symlink_to(p) for p in R.S.iterdir() if p.name != "red"]; real = R.S.parent; (d.parent / "dna").exists() or os.symlink(real / "dna", d.parent / "dna"); R.S = d
    if tool in ("genome", "red", "clap"): threading.Thread(target=watch, daemon=True).start()
    def feed():
        for m in M: at.append(total()); yield m
    out = Path(__file__).parent.parent / "results-cycles.jsonl"
    for m, labels, extra in getattr(R, tool)(feed()):
        a, b = at[-1], total(); d = [b["own"][i] - a["own"][i] + b["kids"][i] - a["kids"][i] for i in range(3)]; load = [at[0]["own"][i] - t0["own"][i] + at[0]["kids"][i] for i in range(3)]  # Red reads the whole chromosome here
        row = dict(tool=tool, kind=kind, name=m["name"], windows=len(m["centres"]), instructions=d[0], cycles=d[1], fast=d[2], load_instructions=load[0], load_cycles=load[1], wall=b["wall"] - a["wall"], device=R.DEV, letters=m.get("length"))
        open(out, "a").write(json.dumps(row) + "\n"); print(tool, kind, m["name"], f"{d[1] / 1e9:.2f} G cycles, {d[0] / 1e9:.2f} G instructions, {d[1] / len(m['centres']) / 1e6:.2f} M cycles a window, load {load[1] / 1e9:.1f} G", flush=True)
