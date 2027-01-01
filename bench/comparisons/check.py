"""Recompute in-memory medians from the archived randomized trials."""
import csv
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
internal = {"cost-reuse", "cost-restored-index", "cost-gpart"}
peers = {"ppjoin", "allpairs", "groupjoin", "mpjoin"}
for name, methods, size, pairs in [
    ("small", internal | {"cost-witcache"} | peers, 100000, 44826),
    ("full", internal | {"cost-witcache"}, 2897819, 4499495),
    ("rolling", internal | {"cost-rolling"}, 2897819, 4499495),
]:
    with (here / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    keys = {(int(r["block"]), r["program"]) for r in rows}
    assert keys == {(b, m) for b in range(8) for m in methods}
    assert len(rows) == len(keys)
    assert all(int(r["rows"]) == size and int(r["pairs"]) == pairs for r in rows)
    print(name, "seconds, billion cycles, billion instructions")
    scores = {}
    for method in sorted(methods):
        sample = [r for r in rows if r["program"] == method and int(r["block"]) > 0]
        scores[method] = [median(float(r[k]) for r in sample) / scale
                          for k, scale in [("seconds", 1), ("cycles", 1e9), ("instructions", 1e9)]]
        print(method, *[round(x, 6) for x in scores[method]])
    if name == "small":
        fastest = min(peers, key=lambda m: scores[m][0])
        print(fastest, "relative to reuse", *[round(a / b, 3) for a, b in
                                             zip(scores[fastest], scores["cost-reuse"])])
source, result = (here / "full.log").read_text().split()[1:]
assert (here / "rolling.log").read_text().split()[1:] == [source, result]
for path in here.glob("*-full.txt"):
    log = path.read_text()
    assert "source " + source in log and "output " + result in log
for line in (here / "timed-independent.txt").read_text().splitlines():
    assert line.split()[0] == result

with (here / "history.csv").open() as f:
    history = list(csv.DictReader(f))
sessions = sorted({r["session"] for r in history})
assert len(sessions) == 10
for session in sessions:
    rows = [r for r in history if r["session"] == session]
    assert all(int(r["rows"]) == 100000 and int(r["pairs"]) == 44826 for r in rows)
    times = {}
    for method in sorted({r["program"] for r in rows}):
        sample = [r for r in rows if r["program"] == method]
        assert sorted(int(r["block"]) for r in sample) == list(range(8))
        times[method] = median(float(r["seconds"]) for r in sample if int(r["block"]))
    external = peers | {"fpsim2", "rsbench", "sisap0", "sisap1"}
    assert min(times.keys() & external, key=times.get) == "ppjoin"
    print(session, "median ms", {k: round(v * 1000, 2) for k, v in times.items()})
    if session == "rolling-keys":
        print("PPJoin / rolling", times["ppjoin"] / times["cost-rolling"])
