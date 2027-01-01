"""Compare the README output with the kept lines, accepting LF and CRLF checkouts."""
import sys
from pathlib import Path

records = Path("examples/records.jsonl").read_text(encoding="utf-8").splitlines()
expected = [records[0], records[2]]
actual = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
if actual != expected:
    sys.exit(f"Expected {expected!r}, got {actual!r}")
