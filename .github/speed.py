"""Fails if this version does more work than another one, or finds fewer pairs.

    python3 .github/speed.py OLD_FASTSCAN NEW_FASTSCAN SOURCE_DIR

Valgrind counts the instructions and simulates the caches, which gives an estimate of the cycles. Unlike
time, both hardly change from run to run, however busy the machine is. One thread is measured, so a loss in
how well the work is shared between threads does not show.
"""

import json
import os
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

# A case may need this much more than before. The counts themselves vary by far less.
LIMIT = 1.02
# Both versions get the same caches, those of a common server, whatever the runner has.
CACHES = ["--I1=32768,8,64", "--D1=32768,8,64", "--LL=33554432,16,64"]


def texts(count, seed):
    """Records of 20 to 120 words; every tenth is a copy of an earlier one with some words changed."""
    rng = random.Random(seed)
    words = [f"w{k}" for k in range(20_000)]
    made = []
    for k in range(count):
        if k % 10 == 9:
            text = [rng.choice(words) if rng.random() < 0.04 else word for word in made[rng.randrange(len(made))]]
        else:
            text = [words[int(len(words) * rng.random() ** 3)] for _ in range(rng.randint(20, 120))]
        made.append(text)
    return [" ".join(text) for text in made]


def write(path, records):
    with open(path, "w") as file:
        file.writelines(json.dumps({"text": text}) + "\n" for text in records)
    return path


def measure(binary, args, name):
    with tempfile.TemporaryDirectory() as folder:
        out = os.path.join(folder, "out")
        run = subprocess.run(
            ["valgrind", "--tool=cachegrind", "--cache-sim=yes", *CACHES, f"--cachegrind-out-file={out}", binary, *args],
            capture_output=True, text=True, errors="replace",
        )
        if run.returncode:
            sys.exit(f"{name}: {binary} failed\n{run.stderr[-3000:]}")
        with open(out) as file:
            lines = file.read().splitlines()
    events = next(line for line in lines if line.startswith("events:")).split()[1:]
    totals = next(line for line in lines if line.startswith("summary:")).split()[1:]
    count = dict(zip(events, map(int, totals)))
    first = sum(count[key] for key in ("I1mr", "D1mr", "D1mw"))
    last = sum(count[key] for key in ("ILmr", "DLmr", "DLmw"))
    pairs = re.search(r"pairs=(\d+)", run.stdout + run.stderr)
    # The usual estimate, as in KCachegrind: 10 cycles for a miss of the first cache, 100 for the last.
    return count["Ir"], count["Ir"] + 10 * first + 100 * last, int(pairs[1]) if pairs else None


def main():
    old, new, source = sys.argv[1:]
    with tempfile.TemporaryDirectory() as folder:
        big = texts(20_000, 1)
        # Shares some texts with the big file, as a benchmark does with training data.
        small = texts(3_900, 2) + big[:100]
        big, small = write(os.path.join(folder, "big.jsonl"), big), write(os.path.join(folder, "small.jsonl"), small)
        cases = {}
        for threshold in ("0.5", "0.8"):
            common = ["-t", threshold, "-j", "1"]
            cases[f"dedup {threshold}"] = ["dedup", big, os.devnull, *common]
            cases[f"dedup --against small {threshold}"] = ["dedup", big, os.devnull, "--against", small, *common]
            cases[f"dedup --against big {threshold}"] = ["dedup", small, os.devnull, "--against", big, *common]
        cases["clones"] = ["clones", source]
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            jobs = {name: [pool.submit(measure, binary, args, name) for binary in (old, new)] for name, args in cases.items()}
            results = {name: [job.result() for job in pair] for name, pair in jobs.items()}

    failed = []
    print(f"{'case':<28}{'M cycles':>10}{'before':>10}{'ratio':>8}{'instr.':>8}{'pairs':>8}{'before':>8}")
    for name, (before, after) in results.items():
        work, cycles = after[0] / before[0], after[1] / before[1]
        print(f"{name:<28}{after[1] / 1e6:>10.0f}{before[1] / 1e6:>10.0f}{cycles:>8.3f}{work:>8.3f}{str(after[2]):>8}{str(before[2]):>8}")
        if max(work, cycles) > LIMIT:
            failed.append(f"{name}: {max(work, cycles):.2f} times the work, and at most {LIMIT} is allowed")
        if before[2] and (after[2] or 0) < 0.99 * before[2]:
            failed.append(f"{name}: finds {after[2]} pairs, and found {before[2]}")
    if failed:
        sys.exit("\nSlower or worse than before:\n  " + "\n  ".join(failed))


main()
