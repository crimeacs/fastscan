"""Fetch the published ChEMBL 37 Morgan fingerprints in their original order."""
import gzip
from pathlib import Path
import shutil
import tempfile
import urllib.request

from compare import BIN, INPUT, check

URL = "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/chembl_37.fps.gz"
ARCHIVE = "c33bfac42abfea96840279ec35eeb3364c1063aa3e35c02369618beaf6389529"


def main():
    BIN.mkdir(parents=True, exist_ok=True)
    archive = BIN / "chembl_37.fps.gz"
    rows = BIN / "chembl.rows"
    with tempfile.TemporaryDirectory(dir=BIN) as directory:
        temp = Path(directory) / "download"
        if not archive.exists():
            with urllib.request.urlopen(URL, timeout=120) as response, temp.open("wb") as f:
                shutil.copyfileobj(response, f)
            check(temp, ARCHIVE)
            temp.replace(archive)
        check(archive, ARCHIVE)
        with gzip.open(archive) as source, temp.open("wb") as out:
            for line in source:
                if line.startswith(b"#"):
                    continue
                hex_fp, _, _ = line.partition(b"\t")
                out.write(bytes.fromhex(hex_fp.decode("ascii")))
        check(temp, INPUT)
        temp.replace(rows)
    print(rows, INPUT)


if __name__ == "__main__":
    main()
