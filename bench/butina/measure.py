"""Benchmark public Python calls from in-memory packed ChEMBL 37 rows."""
import hashlib
from pathlib import Path
import numpy as np

PAIRS = "607c4d6f23e3a0f0688eba4b34809d96f3fdcdc838eb0c9492f0eb63a93bff37"


def load_rows():
    data = Path("target/exact80/chembl.rows").read_bytes()
    if hashlib.sha256(data).hexdigest() != "f8774f6c333e1d9944b9f9466504cde257a823092df6b140875266ab43791707":
        raise ValueError("ChEMBL input hash mismatch")
    return data


def digest(clusters):
    # Length-prefixed original IDs, all little-endian uint32.
    import itertools
    words = (x for c in clusters for x in itertools.chain((len(c),), c))
    return hashlib.sha256(np.fromiter(words, dtype="<u4")).hexdigest()


def counters():
    import ctypes
    import os
    import sys
    if sys.platform != "darwin":
        return float("nan"), float("nan")
    # Darwin rusage_info_v4 includes a 16-byte UUID before the uint64 fields.
    buf = (ctypes.c_uint64 * 64)()
    if ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 4, buf):
        raise OSError("proc_pid_rusage failed")
    return buf[31], buf[32]


def run(method, threads):
    import fastscan
    import os
    import resource
    import sys
    import time

    data = load_rows()
    function = {"pairs": fastscan.exact_pairs, "butina": fastscan.exact_butina}[method]
    load = os.getloadavg()[0]
    instructions, cycles = counters()
    start = time.perf_counter()
    result = function(data, threads=threads)
    seconds = time.perf_counter() - start
    end_i, end_c = counters()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024
    if method == "pairs":
        checksum = hashlib.sha256(result.astype("<u4", copy=False)).hexdigest()
        expected = PAIRS
    else:
        checksum = digest(result)
        expected = "9614cc7e7a14933875813f2b738037de58aba3e889d35d2fd34fb854dc57d866"
    if checksum != expected:
        raise ValueError(f"{method} checksum mismatch: {checksum}")
    print(method, threads, seconds, len(result), end_c - cycles, end_i - instructions,
          peak, load, checksum, sep=",")


if __name__ == "__main__":
    import random
    import subprocess
    import sys

    if len(sys.argv) > 1:
        run(sys.argv[1], int(sys.argv[2]))
    else:
        rng = random.Random(91735423)
        print("block,method,threads,seconds,count,cycles,instructions,peak_bytes,load1,sha256")
        for block in range(8):
            cases = [("pairs", 6), ("butina", 6), ("butina", 1)]
            rng.shuffle(cases)
            for method, threads in cases:
                line = subprocess.check_output(
                    [sys.executable, __file__, method, str(threads)], text=True)
                print(block, line.strip(), sep=",", flush=True)
