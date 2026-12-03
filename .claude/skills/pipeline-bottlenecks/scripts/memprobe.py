"""Per-step peak-memory probe without psutil (Windows + Linux).

    from memprobe import step, mem_gb
    with step("load"):
        docs = load(...)
    with step("fit"):
        model.fit(docs)

Each step prints wall time, current private memory and the process peak so far.
The peak is monotone: the step where it jumps holds the culprit allocation.
Run `python memprobe.py` for a self-test.
"""
import ctypes
import gc
import os
import time


def mem_gb():
    """(current, peak) private memory of this process in GB."""
    if os.name == "nt":
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage")]
        c = PMC()
        c.cb = ctypes.sizeof(c)
        k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        # Without restype/argtypes the pseudo-handle is truncated and the call silently
        # reports 0 bytes.
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise OSError(ctypes.get_last_error())
        return c.PagefileUsage / 2**30, c.PeakPagefileUsage / 2**30
    import resource
    cur = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    return cur, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # KiB -> GiB


class step:
    def __init__(self, name, log=print):
        self.name, self.log = name, log

    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        gc.collect()
        cur, peak = mem_gb()
        self.log(f"{self.name:<34} {time.perf_counter() - self.t:7.1f}s   "
                 f"now {cur:5.2f} GB   peak {peak:5.2f} GB")


if __name__ == "__main__":
    import numpy as np
    with step("baseline"):
        pass
    with step("int32 array of 5M (20 MB)"):
        y = np.arange(5_000_000, dtype=np.int32)
    with step("list of 5M 1-char CJK str"):
        x = [chr(0x4E00 + i % 20000) for i in range(5_000_000)]
    print("-> the list step should raise the peak ~15x more than the array step.\n"
          "   Note: memory freed by Python objects is often NOT returned to the OS, so 'now'\n"
          "   stays high after del; compare peaks, and order experiments small -> large.")
