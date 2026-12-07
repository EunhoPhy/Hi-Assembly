"""Download the Open API catalogue (OPENSRVAPI) → data/api/catalog.json, and print entries relevant to minutes."""
import json, pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from assembly_api import fetch_all

OUT = pathlib.Path(__file__).resolve().parents[2] / "data" / "api"
OUT.mkdir(parents=True, exist_ok=True)
rows = fetch_all("OPENSRVAPI")
json.dump(rows, open(OUT / "catalog.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{len(rows)} APIs → {OUT / 'catalog.json'}")
pat = re.compile(r"회의록|국정감사|청문|표결|의원|정당|교섭|위원회")
for r in rows:
    if pat.search(r["INF_NM"]):
        print(r["INF_ID"], "|", r["INF_NM"], "|", r["CATE_NM"], "|", r["SRV_URL"].rsplit("/", 1)[-1])
