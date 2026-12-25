"""Prints the tables of RESULTS.md. Usage: report.py qwen.jsonl gemma.jsonl"""
import json, math, sys
def need(rows, key, recall):
    """Candidates (pairs) and tables to reach a recall, between measured table counts."""
    last = (0, 0, 0)
    for r in rows:
        now = (r[key], r["pairs"], r["tables"])
        if now[0] >= recall:
            if not last[1]: return now[1:]
            f = (recall - last[0]) / (now[0] - last[0])
            return tuple(math.exp(math.log(a) + f * (math.log(b) - math.log(a))) for a, b in zip(last[1:], now[1:]))
        last = now
for path in sys.argv[1:]:
    R = [json.loads(l) for l in open(path)]; N = R[0]["rows"]; per = lambda p: 2 * p / N
    print("\n##", path, R[0])
    for r in R:
        if r["kind"] == "rank" and "ones" not in r: print({k: r[k] for k in ("code", "cos_all", "cos_same", "auc")}, {k: round(per(r[k]), 1) for k in ("same50", "same90", "near50", "near90")})
    print("\ncode | ones | J all | J shuffled | J same | J near | hit5 same | hit5 all | hit5 shuffled | ratio | ratio shuffled | auc | per question at best: same50 same90 near50 near90")
    for r in R:
        if r["kind"] == "rank" and "ones" in r: print(r["code"], r["ones"], r["j_all"], r["j_mix"], r["j_same"], r["j_near"], r["hit5_same"], r["hit5_all"], r["hit5_mix"], f'{r["hit5_same"]/r["hit5_all"]:.0f} {r["hit5_same"]/r["hit5_mix"]:.0f}', r["auc"], *(round(per(r[k]), 1) for k in ("same50", "same90", "near50", "near90")), sep=" | ")
    print("\nfold rejects:")
    codes = list(dict.fromkeys(r["code"] for r in R if r["kind"] == "fold"))
    for c in codes: print(c, *(f'{r["least"]:.2f}{"*" if r["which"] != "fixed" else ""}: {100*r["fold"]:.1f}/{100*r["full"]:.1f}' for r in R if r["kind"] == "fold" and r["code"] == c), sep=" | ")
    print("\ncandidates per question (tables) | same 50 | same 80 | same 90 | near 50 | near 80 | near 90")
    groups = {}
    for r in R:
        if r["kind"] == "tables": groups.setdefault((r["code"], r["lanes"]), []).append(r)
    for g, rows in groups.items():
        cell = [need(rows, k, x) for k in ("same", "near") for x in (.5, .8, .9)]
        print(*g, *(f"{per(c[0]):.1f} ({c[1]:.0f})" if c else "-" for c in cell), f'end {rows[-1]["same"]:.2f}/{rows[-1]["near"]:.2f} at {per(rows[-1]["pairs"]):.0f}', sep=" | ")
    for r in R:
        if r["kind"] == "alike": print(r, "per question", round(per(r["pairs"]), 1))
