"""Phase 1: list every 20th/21st-Assembly meeting from the 열린국회정보 minutes APIs.

Outputs (data/api/):
  meetings_raw/<code>_<params>.json   raw rows per call set (cached: re-runs skip finished sets)
  meetings.csv                        one row per CONFER_NUM (crawl ID for record.assembly.go.kr xml.do?id=)
  meetings_sources.csv                (CONFER_NUM, source API) pairs, to see which lists overlap
"""
import csv, json, pathlib, re, sys, collections
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from assembly_api import fetch_all

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data/api/meetings_raw"; RAW.mkdir(parents=True, exist_ok=True)
DAES = {"20": range(2016, 2021), "21": range(2020, 2025)}

# (code, label, kind of params)
DATE_APIS = [("ncwgseseafwbuheph", "위원회"), ("nzbyfwhwaoanttzje", "본회의"), ("ngytonzwavydlbbha", "전원위원회")]
ERACO_APIS = [("VCONFSUBCCONFLIST", "소위원회"), ("VCONFAPIGCONFLIST", "국정감사"), ("VCONFPIPCONFLIST", "국정조사"),
              ("VCONFCFRMCONFLIST", "인사청문회"), ("VCONFCHCONFLIST", "청문회"), ("VCONFSPCCONFLIST", "특별위원회"),
              ("VCONFBUDGETCONFLIST", "예결특위"), ("VCONFJMCONFLIST", "연석회의"), ("VCONFPHCONFLIST", "공청회")]


def cached(code, params):
    tag = "_".join(f"{k}{v}" for k, v in params.items())
    p = RAW / f"{code}_{tag}.json"
    if p.exists():
        return json.load(open(p, encoding="utf-8"))
    rows = fetch_all(code, params)
    json.dump(rows, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"  {code} {params}: {len(rows)} rows", flush=True)
    return rows


def id_from_url(u):
    m = re.search(r"[?&]id=(\d+)", u or "")
    return m.group(1) if m else None


meet = {}                       # CONFER_NUM -> record
src = collections.defaultdict(set)
for dae, years in DAES.items():
    for code, label in DATE_APIS:
        for y in years:
            for r in cached(code, {"DAE_NUM": dae, "CONF_DATE": str(y)}):
                cid = str(r.get("CONFER_NUM") or id_from_url(r.get("CONF_LINK_URL")))
                src[cid].add(label)
                m = meet.setdefault(cid, {"CONFER_NUM": cid, "DAE": dae, "DATE": r.get("CONF_DATE"),
                                          "CLASS": r.get("CLASS_NAME"), "COMM": r.get("COMM_NAME") or "본회의",
                                          "TITLE": r.get("TITLE"), "N_AGENDA": 0})
                m["N_AGENDA"] += 1
    for code, label in ERACO_APIS:
        for r in cached(code, {"ERACO": f"제{dae}대"}):
            cid = id_from_url(r.get("DOWN_URL"))
            if not cid:
                continue
            src[cid].add(label)
            comm = r.get("CMIT_NM") + (" " + r["SB_CMIT_NM"] if r.get("SB_CMIT_NM") else "")
            meet.setdefault(cid, {"CONFER_NUM": cid, "DAE": dae, "DATE": r.get("CONF_DT"), "CLASS": r.get("CONF_KND"),
                                  "COMM": comm, "TITLE": f"{r.get('ERACO')} {r.get('SESS')} {r.get('DGR')} {comm}",
                                  "N_AGENDA": 0})

for cid, m in meet.items():
    m["SOURCES"] = "|".join(sorted(src[cid]))
rows = sorted(meet.values(), key=lambda m: (m["DATE"] or "", int(m["CONFER_NUM"])))
with open(ROOT / "data/api/meetings.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

print(f"\n{len(rows)} unique meetings")
print("by DAE:", collections.Counter(m["DAE"] for m in rows))
print("by source set:")
for k, v in collections.Counter(m["SOURCES"] for m in rows).most_common():
    print(f"  {v:6d}  {k}")
ids = sorted(int(m["CONFER_NUM"]) for m in rows)
for dae in DAES:
    d = sorted(int(m["CONFER_NUM"]) for m in rows if m["DAE"] == dae)
    print(f"{dae}대 CONFER_NUM range {d[0]}–{d[-1]}, dates {min(m['DATE'] for m in rows if m['DAE']==dae)}–{max(m['DATE'] for m in rows if m['DAE']==dae)}")
