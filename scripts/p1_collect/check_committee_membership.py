"""Validate data/committee_membership.csv against who actually spoke in committee meetings.

A member speaking in the 위원 role (or 위원장/간사/소위원장) in a meeting of committee C on date d should hold a
membership row for C covering d. For every such speech (and every distinct member × meeting) we count:
  ok        a row for C covers d
  near      a row for C exists for this member but misses d by ≤ 7 days (date-boundary slip)
  other     the member has a row for C in the same term, but not near d
  never     no row for C in this term at all
Meetings: standing committees (상임위원회, their subcommittees and 국정감사) and 예산결산특별위원회.
Committee names are compared after removing spaces; 국정감사 meetings carry the committee name in COMM.

    python scripts/p1_collect/check_committee_membership.py     # → results/committee_membership_check.json
"""
from __future__ import annotations

import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.assembly.parties import PartyResolver, SpeakerJoin, is_member_speech  # noqa: E402

KINDS = {"상임위원회", "국정감사 회의록", "예산결산특별위원회", "예산결산특별위원회 회의록"}
OUT = ROOT / "results/committee_membership_check.json"


def norm(c):
    return "".join(c.split())


def main():
    rows = defaultdict(list)                       # (naas_cd, dae, committee) -> [(start, end)]
    for r in csv.DictReader(open(ROOT / "data/committee_membership.csv", encoding="utf-8")):
        rows[(r["naas_cd"], int(r["dae"]), norm(r["committee"]))].append((r["start"], r["end"] or "9999-12-31"))

    recs = []
    with gzip.open(ROOT / "data/speeches.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            if s.get("kind") in KINDS and is_member_speech(s) and s.get("comm"):
                s.pop("text", None)
                recs.append(s)
    join = SpeakerJoin(PartyResolver())
    join.learn(recs)

    by_speech, by_pair, by_kind, by_pos = Counter(), {}, defaultdict(Counter), defaultdict(Counter)
    examples = defaultdict(list)
    for s in recs:
        code, _ = join.member(s)
        if not code:
            by_speech["unjoined"] += 1; continue
        dae, d = int(s["dae"]), s["date"]
        comm = norm(s["comm"].split(" ", 1)[0])
        spans = rows.get((code, dae, comm), [])
        if any(a <= d <= b for a, b in spans):
            v = "ok"
        elif spans:
            dd = date.fromisoformat(d)
            gap = min(min(abs((dd - date.fromisoformat(a)).days), abs((dd - date.fromisoformat(b)).days))
                      for a, b in spans if b != "9999-12-31") if any(b != "9999-12-31" for a, b in spans) else 999
            v = "near" if gap <= 7 else "other"
        else:
            v = "never"
        by_speech[v] += 1
        by_kind[s["kind"]][v] += 1
        by_pos[s["pos"]][v] += 1
        by_pair[(code, s["conf"])] = v
        if v != "ok" and len(examples[v]) < 15:
            examples[v].append({"name": s["name"], "naas_cd": code, "dae": dae, "date": d, "comm": s["comm"],
                                "pos": s["pos"], "rows_for_comm": spans})
    pairs = Counter(by_pair.values())
    res = {"speeches": dict(by_speech), "member_meeting_pairs": dict(pairs),
           "by_kind": {k: dict(v) for k, v in by_kind.items()}, "by_pos": {k: dict(v) for k, v in by_pos.items()},
           "never_by_committee": Counter(), "examples": examples}
    nv = Counter(norm(s["comm"].split(" ", 1)[0]) for s in recs if by_pair.get((join.member(s)[0], s["conf"])) == "never")
    res["never_by_committee"] = dict(nv.most_common(20))
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    tot = sum(pairs.values())
    print("speeches:", dict(by_speech))
    print("member×meeting pairs:", {k: f"{v} ({v / tot:.2%})" for k, v in pairs.items()})
    for k, v in by_kind.items():
        print(" ", k, dict(v))
    print("never by committee:", res["never_by_committee"])
    print("→", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
