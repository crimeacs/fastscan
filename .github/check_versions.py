"""Checks that all packages have the same version, and that a release tag names it."""

import json
import re
import sys
from pathlib import Path

root = Path(__file__).parent.parent
versions = {"npm/package.json": json.loads((root / "npm/package.json").read_text(encoding="utf-8"))["version"]}
for name in ["Cargo.toml", "python/Cargo.toml", "python/pyproject.toml"]:
    versions[name] = re.search(r'^version = "(.+)"', (root / name).read_text(encoding="utf-8"), re.M)[1]
tag = sys.argv[1] if len(sys.argv) > 1 else ""
if re.fullmatch(r"v\d.*", tag):
    versions["tag"] = tag[1:]
print(versions)
if len(set(versions.values())) != 1:
    sys.exit("the versions differ")
