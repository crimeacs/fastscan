"""Measures how many planted copies `fastscan clones` finds in real code.

    python3 eval/clones.py target/release/fastscan [options of `fastscan clones`]

Takes 900 functions of 10 to 60 lines from Python's standard library, and puts a copy of each into another file
between other functions. A third are exact copies, a third have other variable names, and a third have other
names and two new lines in the middle. A copy counts as found if a reported pair covers more than half of the
lines in both places. Functions below --min-tokens are listed apart, because no block that short is reported.
"""

import ast
import glob
import json
import random
import re
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

KINDS = ["exact copy", "other names", "other names and new lines"]
COUNT = 900
rng = random.Random(7)


def functions():
    out = []
    library = sysconfig.get_paths()["stdlib"]
    for path in sorted(glob.glob(f"{library}/*.py") + glob.glob(f"{library}/*/*.py")):
        if re.search("/(test|tests|idlelib|lib2to3|site-packages)/", path):
            continue
        try:
            text = Path(path).read_text(encoding="utf-8")
            tree = ast.parse(text)
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and 10 <= node.end_lineno - node.lineno + 1 <= 60:
                out.append((node, text.split("\n")[node.lineno - 1 : node.end_lineno]))
    rng.shuffle(out)
    return out


def rename(node, lines):
    names = {part.arg for part in ast.walk(node) if isinstance(part, ast.arg)}
    names |= {part.id for part in ast.walk(node) if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)}
    text = "\n".join(lines)
    for name in names - {"self", "cls"}:
        text = re.sub(rf"(?<![.\w]){re.escape(name)}\b", f"q_{name}", text)
    return text.split("\n")


def change(kind, node, lines):
    if kind == 0:
        return lines
    lines = rename(node, lines)
    if kind == 2:
        at = rng.randrange(len(lines) // 3, 2 * len(lines) // 3 + 1)
        lines = lines[:at] + ["        if check_guard(value):", "            return None"] + lines[at:]
    return lines


def scan(program, folder, paths, options):
    done = subprocess.run([program, "clones", *paths, *options, "--reporters", "json"], cwd=folder, capture_output=True, text=True)
    if done.returncode:
        sys.exit(done.stderr)
    return json.loads(done.stdout)


def covers(first, last, start, end):
    return min(last, end) - max(first, start) + 1 > (end - start + 1) / 2


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    program, options = str(Path(sys.argv[1]).resolve()), sys.argv[2:]
    least = next((int(options[i + 1]) for i, option in enumerate(options) if option in ("-k", "--min-tokens")), 50)
    all_functions = functions()
    planted, others = all_functions[:COUNT], all_functions[COUNT:]
    before = lambda: [line for _, lines in rng.sample(others, rng.randrange(3)) for line in lines]
    with tempfile.TemporaryDirectory() as folder:
        for name in "abc":
            Path(folder, name).mkdir()
        places = []
        for i, (node, lines) in enumerate(planted):
            copy, first, second = change(i % 3, node, lines), before(), before()
            Path(folder, f"a/{i}.py").write_text("\n".join(first + lines) + "\n", encoding="utf-8")
            Path(folder, f"b/{i}.py").write_text("\n".join(second + copy) + "\n", encoding="utf-8")
            Path(folder, f"c/{i}.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
            places.append((len(first) + 1, len(first) + len(lines), len(second) + 1, len(second) + len(copy)))
        found = {}
        for pair in scan(program, folder, ["a", "b"], options)["duplicates"]:
            found.setdefault((pair["fileA"], pair["fileB"]), []).append(pair)
        results = {}
        for i, (a, b, c, d) in enumerate(places):
            tokens = scan(program, folder, [f"c/{i}.py"], [])["statistics"]["totalTokens"]
            hit = any(
                covers(pair["startLineA"], pair["endLineA"], a, b) and covers(pair["startLineB"], pair["endLineB"], c, d)
                for pair in found.get((f"a/{i}.py", f"b/{i}.py"), [])
            )
            size = "too short" if tokens < least else f"{least} to 99 tokens" if tokens < 100 else "100 tokens or more"
            counts = results.setdefault((KINDS[i % 3], size), [0, 0])
            counts[0] += hit
            counts[1] += 1
    for (kind, size), (hits, count) in sorted(results.items()):
        print(f"{kind:26} {size:20} {hits:4} of {count:4}  {100 * hits / count:5.1f}%")


main()
