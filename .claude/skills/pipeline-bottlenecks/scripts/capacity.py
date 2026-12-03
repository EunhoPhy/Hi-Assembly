"""How many processes fit, and how long will the run take?  (Windows + Linux, no psutil)

    python capacity.py --peak-gb 5.1
    python capacity.py --peak-gb 5.1 --stages stages.json --groups "a=eras,senses;s0=synth/2;s1=synth/2"

stages.json: {"eras": [[31, 21]], "synth": [[50, 48], [200, 17]], ...}
    = per stage, a list of [number_of_fits, seconds_per_fit] (measured, not guessed).
--groups: process groups; "synth/2" = half of stage synth (a shard).
Measure free memory with nothing else heavy running; that, not total RAM, is the budget.
"""
import argparse
import ctypes
import json
import os


def ram_gb():
    """(total physical, available physical, commit used, commit limit) in GB."""
    if os.name == "nt":
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        g = 2**30
        return (m.ullTotalPhys / g, m.ullAvailPhys / g,
                (m.ullTotalPageFile - m.ullAvailPageFile) / g, m.ullTotalPageFile / g)
    info = {l.split(":")[0]: int(l.split()[1]) / 2**20 for l in open("/proc/meminfo")}
    return (info["MemTotal"], info["MemAvailable"],
            info.get("Committed_AS", 0), info.get("CommitLimit", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peak-gb", type=float, required=True, help="measured peak per process")
    ap.add_argument("--margin-gb", type=float, default=4.0, help="keep this much free")
    ap.add_argument("--stages")
    ap.add_argument("--groups")
    ap.add_argument("--contention", type=float, default=1.25)
    a = ap.parse_args()
    tot, avail, cu, cl = ram_gb()
    n = max(0, int((avail - a.margin_gb) // a.peak_gb))
    print(f"RAM total {tot:.1f} GB, available now {avail:.1f} GB, commit {cu:.1f}/{cl:.1f} GB")
    print(f"peak {a.peak_gb} GB/process, margin {a.margin_gb} GB -> at most {n} processes in parallel")
    if cl and cu / cl > 0.85:
        print("WARNING: commit charge > 85% of limit - close other programs first")
    if not a.stages:
        return
    st = json.load(open(a.stages, encoding="utf-8"))
    secs = {k: sum(n_ * s for n_, s in v) for k, v in st.items()}
    for k, v in secs.items():
        print(f"  {k:<12} {v / 60:6.1f} min")
    print(f"serial total {sum(secs.values()) / 3600:.2f} h")
    if a.groups:
        wall = {}
        for g in a.groups.split(";"):
            name, parts = g.split("=")
            t = 0.0
            for p in parts.split(","):
                stage, _, div = p.partition("/")
                t += secs[stage] / (int(div) if div else 1)
            wall[name] = t
        k = len(wall)
        print(f"{k} processes x {a.peak_gb} GB = {k * a.peak_gb:.1f} GB "
              f"({'OK' if k <= n else 'DOES NOT FIT'})")
        print("groups: " + ", ".join(f"{g} {t / 60:.0f} min" for g, t in wall.items()))
        print(f"parallel wall ~ {max(wall.values()) * a.contention / 3600:.2f} h "
              f"(contention x{a.contention})")


if __name__ == "__main__":
    main()
