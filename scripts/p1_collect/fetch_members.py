"""20·21대 members from 열린국회정보 ALLNAMEMBER → data/api/members.csv (one row per member × 대수).

ALLNAMEMBER has one row per person with per-term values joined by "/" (PLPT_NM 정당, ELECD_NM 선거구,
ELECD_DIV_NM 지역구/비례) in the order of GTELT_ERACO ("제19대, 제20대"). This script splits them so that
each row is one member in one term. Contact fields (phone, e-mail, staff names) are not kept.

PLPT_NM is NOT reliably the party at the start of the term (e.g. 최경환(경산) 20대 = 자유한국당, elected as
새누리당); src/assembly/parties.py therefore prefers data/member_party_events.csv where a member has events.

Usage: python scripts/p1_collect/fetch_members.py [--refresh]   (API key needed only with --refresh or no cache)
"""
import csv, json, pathlib, re, sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data/api/allnamember_raw.json"
OUT = ROOT / "data/api/members.csv"
DAES = (20, 21)
FIELDS = ["naas_cd", "name", "name_hanja", "dae", "party_plpt", "district", "district_kind", "n_terms_listed"]


def main():
    if "--refresh" in sys.argv or not RAW.exists():
        from assembly_api import fetch_all
        rows = fetch_all("ALLNAMEMBER")
        RAW.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    rows = json.loads(RAW.read_text(encoding="utf-8"))
    out, misaligned = [], []
    for r in rows:
        terms = [int(x) for x in re.findall(r"제(\d+)대", r.get("GTELT_ERACO") or "")]
        if not any(t in DAES for t in terms):
            continue
        parts = {k: (r.get(k) or "").split("/") for k in ("PLPT_NM", "ELECD_NM", "ELECD_DIV_NM")}
        for i, t in enumerate(terms):
            if t not in DAES:
                continue
            def at(k):
                v = parts[k]
                if len(v) == len(terms):
                    return v[i].strip()
                misaligned.append((r["NAAS_NM"], r["GTELT_ERACO"], k, r.get(k)))
                return ""          # unknown rather than a value from another term
            out.append({"naas_cd": r["NAAS_CD"], "name": r["NAAS_NM"], "name_hanja": r.get("NAAS_CH_NM") or "",
                        "dae": t, "party_plpt": at("PLPT_NM"), "district": at("ELECD_NM"),
                        "district_kind": at("ELECD_DIV_NM"), "n_terms_listed": len(terms)})
    out.sort(key=lambda x: (x["dae"], x["name"], x["naas_cd"]))
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    per = {d: sum(o["dae"] == d for o in out) for d in DAES}
    print(f"{len(out)} member-terms → {OUT.relative_to(ROOT)} {per}; misaligned '/' lists: {len(set(misaligned))}")
    for m in sorted(set(misaligned))[:10]:
        print("  MISALIGNED", m)


if __name__ == "__main__":
    main()
