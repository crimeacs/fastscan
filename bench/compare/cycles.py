"""CPU cycles this process has used, in billions, over all threads. macOS on Apple silicon."""
import ctypes, os

class Usage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("words", ctypes.c_uint64 * 64)]

def cycles():
    usage = Usage()
    assert ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 6, ctypes.byref(usage)) == 0
    return usage.words[30] / 1e9
