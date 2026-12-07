"""Peak-memory profile of the expensive steps on a given corpus (Windows/Linux, no psutil).

    python scripts/mem_profile.py --xml-dir C:\\InML\\Sillok\\Sillok\\dataset\\xml
    python scripts/mem_profile.py                      # snippet corpus

Prints, for each step, wall time, current private memory and the process-wide peak so far.
Peaks are monotone, so the step where the peak jumps is the culprit.
"""
import argparse
import ctypes
import gc
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parents[1] / "src"))   # repo-level src/ → core


def mem_gb():
    """(current private GB, peak private GB) for this process."""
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
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise OSError(ctypes.get_last_error())
        return c.PagefileUsage / 2**30, c.PeakPagefileUsage / 2**30
    import resource  # Linux: ru_maxrss in KiB
    cur = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    return cur, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


class step:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.perf_counter()

    def __exit__(self, *a):
        gc.collect()
        cur, peak = mem_gb()
        print(f"{self.name:<34} {time.perf_counter() - self.t:7.1f}s   now {cur:5.2f} GB   peak {peak:5.2f} GB",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml-dir")
    ap.add_argument("--legacy", action="store_true", help="token lists instead of id arrays")
    ap.add_argument("--skip-ps", action="store_true", help="skip the PeriodSVD/synthetic part")
    a = ap.parse_args()
    import numpy as np
    from corpus import ERA_NAMES, Tokenizer, era_of, load_jsonl, load_official_xml
    from core.embed import build_vocab, encode, tokenize_to_ids
    from experiments import Fitted, group, inject

    with step("load"):
        docs = load_official_xml(a.xml_dir) if a.xml_dir else load_jsonl(ROOT / "data" / "sillok_snippets.jsonl.gz")
    with step("tokenizer fit"):
        tok = Tokenizer.fit(docs)
        for d in docs:
            d.pop("places", None)
    if a.legacy:  # pre-optimisation path: per-document token lists
        with step("tokenize (token lists)"):
            for d in docs:
                d["toks"] = tok(d["text"])
        with step("vocab"):
            stoi, itos, _ = build_vocab(docs, None, 20)
    else:
        with step("tokenize_to_ids"):
            stoi, itos, _ = tokenize_to_ids(docs, tok, 20)
    byp = group(docs, lambda d: era_of(d["king_no"]))
    byp = {e: byp[e] for e in ERA_NAMES}
    with step("Fitted tr (6 eras)"):
        f = Fitted(byp, stoi, methods=("tr",), dim=100, window=3)
    del f
    if a.skip_ps:
        return
    early = [d for d in docs if d["king_no"] <= 15]
    late = [d for d in docs if d["king_no"] >= 16]
    with step("inject (late half)"):
        rng = np.random.default_rng(0)
        cl = np.bincount((x := encode(late, stoi, 1))[x >= 0], minlength=len(stoi))
        ids = [i for i in np.argsort(-cl)[200:300] if len(itos[i]) == 1]
        pairs = [(itos[t], itos[dn]) for t, dn in zip(ids[:20], ids[20:40])]
        late_mod = inject(late, pairs, 0.35, rng, stoi)
    with step("Fitted tr+ps (early/late)"):
        Fitted({"early": early, "late": late_mod}, stoi, dim=100, window=3)


if __name__ == "__main__":
    main()
