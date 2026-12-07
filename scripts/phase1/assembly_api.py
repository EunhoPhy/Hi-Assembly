"""Minimal client for 열린국회정보 Open API (open.assembly.go.kr).

The key is read from the environment (system var `OpenAssembly`, fallback `ASSEMBLY_API_KEY`) and is never
printed, logged or written to disk: URLs containing it are not echoed, and error messages are masked.
"""
import json, os, time, urllib.parse, urllib.request

BASE = "https://open.assembly.go.kr/portal/openapi/"
UA = {"User-Agent": "Mozilla/5.0 (course research; low-rate)"}
PAGE = 1000          # documented maximum pSize
PAUSE = 0.5          # seconds between calls


def _key():
    k = os.environ.get("OpenAssembly") or os.environ.get("ASSEMBLY_API_KEY")
    if not k:
        raise RuntimeError("API key not set (env OpenAssembly / ASSEMBLY_API_KEY)")
    return k


def _mask(msg, key):
    return str(msg).replace(key, "***")


def call(code, params, page=1, size=PAGE, retries=3):
    """One page. Returns (total_count, rows, result_code)."""
    key = _key()
    q = {"KEY": key, "Type": "json", "pIndex": page, "pSize": size, **params}
    url = BASE + code + "?" + urllib.parse.urlencode(q)
    for attempt in range(retries):
        try:
            raw = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
            d = json.loads(raw.decode("utf-8"))
            break
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                raise RuntimeError(_mask(f"{code} page {page}: {e}", key)) from None
            time.sleep(3 * (attempt + 1))
    time.sleep(PAUSE)
    if code not in d:  # e.g. INFO-200 (no data) or an error
        res = d.get("RESULT", {})
        return 0, [], res.get("CODE", "?")
    head = d[code][0]["head"]
    total = head[0]["list_total_count"]
    rc = head[1]["RESULT"]["CODE"]
    rows = d[code][1].get("row", []) if len(d[code]) > 1 else []
    return total, rows, rc


def fetch_all(code, params=None, size=PAGE):
    """All pages for one parameter set. Returns rows; raises if the row count does not match the total."""
    params = params or {}
    total, rows, rc = call(code, params, 1, size)
    if rc not in ("INFO-000",):
        return []
    page = 1
    while len(rows) < total:
        page += 1
        _, more, _ = call(code, params, page, size)
        if not more:
            break
        rows += more
    if len(rows) != total:
        raise RuntimeError(f"{code} {params}: got {len(rows)} of {total}")
    return rows
