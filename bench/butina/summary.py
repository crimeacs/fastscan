"""Summarize measured blocks only. Columns follow the table in README.md."""
import csv
from collections import defaultdict
from statistics import median
import sys

groups = defaultdict(list)
with open(sys.argv[1]) as source:
    for row in csv.DictReader(source):
        if int(row["block"]):
            groups[row["method"], row["threads"]].append(row)
for (method, threads), rows in sorted(groups.items()):
    if sorted(int(r["block"]) for r in rows) != list(range(1, 8)):
        raise ValueError("Expected seven measured blocks")
    secs = [float(r["seconds"]) for r in rows]
    cycles, instructions, peak = (median(float(r[k]) for r in rows)
                                  for k in ["cycles", "instructions", "peak_bytes"])
    print(f"| {method} | {threads} | {median(secs):.3f} | {min(secs):.3f}–{max(secs):.3f} "
          f"| {cycles/1e9:.2f} | {instructions/1e9:.2f} | {peak/2**30:.3f} |")
