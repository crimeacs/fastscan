"""Randomized paired benchmark for the pinned ChEMBL 37 byte stream."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import tempfile

INPUT = "f8774f6c333e1d9944b9f9466504cde257a823092df6b140875266ab43791707"
OUTPUT = "607c4d6f23e3a0f0688eba4b34809d96f3fdcdc838eb0c9492f0eb63a93bff37"
BIN = Path("target/exact80")


def check(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path} has SHA-256 {digest.hexdigest()}, expected {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("--serial", action="store_true")
    args = parser.parse_args()
    if "EXHAUSTIVE" in os.environ:
        parser.error("unset EXHAUSTIVE before benchmarking")
    check(args.rows, INPUT)
    rng = random.Random(170530)
    times = {"released": [], "ordered": [], "baseline": []}
    timer = ["/usr/bin/time", "-l"] if sys.platform == "darwin" else ["/usr/bin/time", "-f", "rss_kb %M"]
    if not args.serial:
        times["partition"] = []
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["block", "method", "threads", "rows", "seconds", "pairs",
                     "cycles", "instructions", "performance_cycles", "peak_bytes", "load1"])
    with tempfile.TemporaryDirectory() as directory:
        pairs = Path(directory) / "pairs.bin"
        for block in range(8):
            for method in rng.sample(list(times), len(times)):
                executable = BIN / (method + ("1" if args.serial else ""))
                load = os.getloadavg()[0]
                run = subprocess.run([*timer, executable, args.rows, pairs], text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if run.returncode:
                    raise RuntimeError(run.stderr)
                check(pairs, OUTPUT)
                _, rows, seconds, count = run.stdout.strip().split(",")
                counters = next(line for line in run.stderr.splitlines() if line.startswith("cpu "))
                if sys.platform == "darwin":
                    rss = int(re.search(r"(\d+)\s+maximum resident set size", run.stderr)[1])
                else:
                    rss = int(re.search(r"rss_kb (\d+)", run.stderr)[1]) * 1024
                writer.writerow([block, method, 1 if args.serial else 6, rows, seconds,
                                 count, *counters.split()[1:], rss, load])
                sys.stdout.flush()
                if block:
                    times[method].append(float(seconds))
                pairs.unlink()
    for name, trials in times.items():
        if len(trials) != 7:
            raise RuntimeError(f"expected seven timed runs for {name}, got {len(trials)}")
        print(f"{name} median {statistics.median(trials):.6f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
