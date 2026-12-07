"""Phase 1 crawler: download every meeting in data/api/meetings.csv from 국회회의록시스템 (no key needed).

    python scripts/p1_collect/crawl_minutes.py                 # all meetings
    python scripts/p1_collect/crawl_minutes.py --limit 10      # first N not yet downloaded (test)
    python scripts/p1_collect/crawl_minutes.py --ids 45039,48055

- Saves raw HTML gzip-compressed to data/raw/<CONFER_NUM>.html.gz. Already-saved IDs are skipped, so the
  script can be stopped (Ctrl+C) and restarted at any time.
- Polite: one request at a time, >= --pause seconds between requests (default 1.5), retries with backoff.
- Failed IDs go to logs/crawl_failed.txt (rewritten each run). A progress line is printed every 100 meetings,
  and a one-line summary at the end; nothing else, so the log stays small.
"""
import argparse, csv, gzip, os, pathlib, sys, time, urllib.error, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
URL = "https://record.assembly.go.kr/assembly/viewer/minutes/xml.do?id={}&type=view"
UA = {"User-Agent": "Mozilla/5.0 (course research; low-rate)"}
MIN_BYTES = 2000          # smaller responses are error pages, not minutes


def fetch(cid, retries=4):
    for a in range(retries):
        try:
            b = urllib.request.urlopen(urllib.request.Request(URL.format(cid), headers=UA), timeout=120).read()
            if len(b) < MIN_BYTES or b'class="speaker' not in b and b"spk_" not in b:
                raise ValueError(f"no speaker blocks ({len(b)} bytes)")
            return b
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):     # 400 = no text view for this meeting (PDF/HWP only); don't retry
                raise
            err = e
        except Exception as e:  # noqa: BLE001
            err = e
        time.sleep(10 * (a + 1))
    raise err


def single_instance(path):
    """Exclusive lock for the life of the process; a second crawler exits instead of doubling the request rate."""
    f = open(path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("another crawl_minutes.py is already running (lock: %s); not starting a second one" % path)
    return f          # keep the handle open


def keep_awake():
    """Windows: stop the PC from sleeping while this process runs (released automatically on exit)."""
    if os.name == "nt":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--pause", type=float, default=1.5)
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    _lock = single_instance(RAW / ".crawl.lock")  # noqa: F841
    keep_awake()

    if a.ids:
        ids = a.ids.split(",")
    else:
        ids = [r["CONFER_NUM"] for r in csv.DictReader(open(ROOT / "data/api/meetings.csv", encoding="utf-8-sig"))]
    todo = [i for i in ids if not (RAW / f"{i}.html.gz").exists()]
    n_saved, n_left = len(ids) - len(todo), len(todo)
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(ids)} meetings, {n_saved} already saved, {n_left} left, fetching {len(todo)} now", flush=True)

    failed, ok, nbytes, t0 = [], 0, 0, time.time()
    for k, cid in enumerate(todo, 1):
        t = time.time()
        try:
            b = fetch(cid)
            tmp = RAW / f"{cid}.html.gz.part"
            with gzip.open(tmp, "wb") as f:
                f.write(b)
            tmp.replace(RAW / f"{cid}.html.gz")       # atomic: no half-written files on Ctrl+C
            ok += 1; nbytes += len(b)
        except KeyboardInterrupt:
            print("interrupted; rerun to resume", flush=True); break
        except Exception as e:  # noqa: BLE001
            failed.append(f"{cid}\t{type(e).__name__}: {str(e)[:120]}")
        if k % 100 == 0 or k == len(todo):
            el = time.time() - t0
            eta = el / k * (len(todo) - k)
            print(f"[{time.strftime('%H:%M:%S')}] {k}/{len(todo)} ok={ok} fail={len(failed)} "
                  f"{nbytes / 1e6:.0f} MB raw, elapsed {el / 3600:.2f} h, eta {eta / 3600:.2f} h", flush=True)
        try:
            time.sleep(max(0.0, a.pause - (time.time() - t)) if a.pause else 0)
        except KeyboardInterrupt:
            print("interrupted; rerun to resume", flush=True); break

    (ROOT / "logs/crawl_failed.txt").write_text("\n".join(failed), encoding="utf-8")
    print(f"DONE ok={ok} fail={len(failed)} raw={nbytes / 1e6:.0f} MB "
          f"in {(time.time() - t0) / 3600:.2f} h (failed IDs: logs/crawl_failed.txt)", flush=True)


if __name__ == "__main__":
    main()
