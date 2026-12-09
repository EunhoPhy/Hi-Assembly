"""Dated committee memberships (사보임 history) for the 20·21대 → data/committee_membership.csv.

Two 열린국회정보 APIs give per-member committee careers with an activity period FRTO_DATE "YYYY.MM.DD ~ YYYY.MM.DD":
  nqbeopthavwwfbekw  「역대 국회의원 위원회 경력」 (PROFILE_UNIT_CD 1000<dae>, required)
  nyzrglyvagmrypezq  「국회의원 위원회 경력」     (same fields, current-member view; covers some rows the other lacks)
Both are cached raw in data/api/committee_careers_raw.json and merged (union, exact duplicates dropped).

Output rows: naas_cd (= MONA_CD = ALLNAMEMBER NAAS_CD), name, dae, committee (name without the "제NN대 " prefix),
start, end (ISO dates, inclusive), source (which API(s) listed the row).
Validation against the minutes is in scripts/p1_collect/check_committee_membership.py.

Usage: python scripts/p1_collect/fetch_committee_careers.py [--refresh]   (API key needed only with --refresh or no cache)
"""
import csv, json, pathlib, re, sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data/api/committee_careers_raw.json"
OUT = ROOT / "data/committee_membership.csv"
DAES = (20, 21)
APIS = {"hist": "nqbeopthavwwfbekw", "curr": "nyzrglyvagmrypezq"}
PERIOD = re.compile(r"(\d{4})\.(\d{2})\.(\d{2})\s*~\s*(?:(\d{4})\.(\d{2})\.(\d{2}))?")


def fetch():
    from assembly_api import fetch_all
    return {name: {str(d): fetch_all(code, {"PROFILE_UNIT_CD": f"1000{d}"}) for d in DAES} for name, code in APIS.items()}


def main():
    if "--refresh" in sys.argv or not RAW.exists():
        RAW.write_text(json.dumps(fetch(), ensure_ascii=False), encoding="utf-8")
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    merged, bad = {}, []
    for src, by_dae in raw.items():
        for d, rows in by_dae.items():
            for r in rows:
                m = PERIOD.search(r.get("FRTO_DATE") or "")
                if not m:
                    bad.append((src, r.get("HG_NM"), r.get("FRTO_DATE"), r.get("PROFILE_SJ"))); continue
                start = f"{m[1]}-{m[2]}-{m[3]}"
                end = f"{m[4]}-{m[5]}-{m[6]}" if m[4] else ""
                comm = re.sub(r"^제\d+대\s*", "", (r.get("PROFILE_SJ") or "").strip())
                key = (r["MONA_CD"], int(d), comm, start, end)
                merged.setdefault(key, {"naas_cd": r["MONA_CD"], "name": r["HG_NM"], "dae": int(d), "committee": comm,
                                        "start": start, "end": end, "source": set()})["source"].add(src)
    out = sorted(merged.values(), key=lambda x: (x["dae"], x["name"], x["naas_cd"], x["start"], x["committee"]))
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["naas_cd", "name", "dae", "committee", "start", "end", "source"])
        w.writeheader()
        for o in out:
            w.writerow({**o, "source": "+".join(sorted(o["source"]))})
    for d in DAES:
        rows = [o for o in out if o["dae"] == d]
        both = sum(len(o["source"]) == 2 for o in rows)
        print(f"{d}대: {len(rows)} rows, {len({o['naas_cd'] for o in rows})} members; in both APIs {both}, "
              f"hist only {sum(o['source'] == {'hist'} for o in rows)}, curr only {sum(o['source'] == {'curr'} for o in rows)}")
    print(f"→ {OUT.relative_to(ROOT)}; unparsed periods: {len(bad)}", bad[:5])


if __name__ == "__main__":
    main()
