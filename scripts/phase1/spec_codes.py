"""Download Open API spec sheets (xlsx, no key needed) for minutes-type APIs and extract endpoint codes."""
import json, pathlib, re, time, urllib.request, zipfile, io, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]
cat = json.load(open(ROOT / "data/api/catalog.json", encoding="utf-8"))
want = re.compile(r"회의록|위원 명단|위원회 경력|위원회 현황|의원이력|국회의원 현황|표결|의석수|정당별")
out = {}
spec_dir = ROOT / "data/api/specs"; spec_dir.mkdir(parents=True, exist_ok=True)
for r in cat:
    if not want.search(r["INF_NM"]) or "영상" in r["INF_NM"]: continue
    p = spec_dir / f"{r['INF_ID']}.xlsx"
    if not p.exists():
        p.write_bytes(urllib.request.urlopen(urllib.request.Request(r["DDC_URL"], headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()); time.sleep(0.5)
    try:
        z = zipfile.ZipFile(p); s = z.read("xl/sharedStrings.xml").decode("utf-8")
    except Exception as e:
        out[r["INF_NM"]] = {"err": str(e)}; continue
    codes = sorted(set(re.findall(r"openapi/([A-Za-z0-9]+)", s)))
    texts = re.findall(r"<t[^>]*>([^<]*)</t>", s)
    req = [t for t in texts if re.fullmatch(r"[A-Z_]{2,}", t)]
    out[r["INF_NM"]] = {"inf_id": r["INF_ID"], "codes": codes, "upper_fields": req[:40]}
json.dump(out, open(ROOT / "data/api/endpoints.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in out.items(): print(k, "|", v.get("codes"), "|", " ".join(v.get("upper_fields", [])[:25]))
