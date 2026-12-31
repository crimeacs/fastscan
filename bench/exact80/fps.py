"""Convert 2,048-bit FPS to raw rows in input order. IDs are zero-based record numbers."""
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("fps", type=Path)
parser.add_argument("rows", type=Path)
args = parser.parse_args()
with args.fps.open("rb") as fps, args.rows.open("xb") as rows:
    for number, line in enumerate(fps, 1):
        if line.startswith(b"#") or not line.strip():
            continue
        encoded, tab, _ = line.partition(b"\t")
        if not tab or len(encoded) != 512:
            raise ValueError(f"expected 512 hex digits and a tab on line {number}")
        row = bytes.fromhex(encoded.decode("ascii"))
        if len(row) != 256:
            raise ValueError(f"invalid fingerprint on line {number}")
        rows.write(row)
