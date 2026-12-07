"""Gate counts for the field-reversal design (research-direction doc, §10 steps 1–2).

For each candidate concept word: usages and distinct speakers per camp, around each government change
(2017-05-10, 2022-05-10), in 12-month windows and in quarters relative to the change. Plus a weekly
event study of 공정 around 2019-08/10 and a weekly series of speeches that mention both a child and
admissions (자녀 + 입시/입학), per camp, for finding mirror-event candidates in the data.

**Gate only, not analysis.** Matching is a regex on the raw (unmasked) text, with exclusions for
institution/party names and for the obvious homographs (공정 = 工程, 정의 = 定義, 시장 = mayor). The
analysis itself uses the Kiwi tokenizer (src/assembly/tokenizer.py).

Camp is PROVISIONAL (party_lineage.csv `camp` stays empty until the team agrees):
  con = 새누리당(2012) → 자유한국당 → 미래통합당 → 국민의힘 (+ 미래한국당)
  dem = 더불어민주당 (+ 더불어시민당, 열린민주당)
  every other party → "other", reported but not used in the gate.
Member-role speeches only (parties.is_member_speech).

    python scripts/p2_prep/gate_counts.py            # → results/gate_counts.json (~15–25 min)
"""
from __future__ import annotations

import gzip
import json
import re
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.assembly.parties import PartyResolver, SpeakerJoin, is_member_speech  # noqa: E402

SPEECHES = ROOT / "data" / (sys.argv[1] if len(sys.argv) > 1 else "speeches.jsonl.gz")
OUT = ROOT / "results" / ("gate_counts.json" if len(sys.argv) <= 1 else "gate_counts_test.json")

FLIPS = {"2017": date(2017, 5, 10), "2022": date(2022, 5, 10)}   # presidential inaugurations
CON = {"새누리당(2012)", "자유한국당", "미래통합당", "국민의힘", "미래한국당"}
DEM = {"더불어민주당", "더불어시민당", "열린민주당"}

# word -> (pattern, provisional class from the doc §4.2: status / identity / control)
# negative look-arounds drop party names, institutions and homographs.
WORDS = {
    # status-word candidates (meaning expected to follow government/opposition role)
    "협치": (r"협치", "status"),
    "민생": (r"민생(?!당)", "status"),
    "독주": (r"독주", "status"),
    "발목": (r"발목", "status"),
    "정쟁": (r"정쟁", "status"),
    "정치보복": (r"정치\s?보복", "status"),
    "국정운영": (r"국정\s?운영", "status"),
    "책임": (r"책임", "status"),
    "내로남불": (r"내로남불", "status"),
    "견제": (r"견제", "status"),
    # identity-word candidates (meaning expected to follow party)
    "자유": (r"자유(?!한국|선진|민주연합)", "identity"),
    "공정": (r"공정(?!거래|위|률|표|관리|\s관리|위원회)(?<!제조공정)(?<!생산공정)", "identity"),
    "평등": (r"평등", "identity"),
    "정의": (r"정의(?!당|하|되|된|한|를\s?내|에\s?따르|\s?규정)", "identity"),
    "시장경제": (r"시장\s?경제|시장\s?원리|시장주의|자유\s?시장", "identity"),
    "노동": (r"노동(?!부|위원회|위|청)", "identity"),
    "안보": (r"안보(?!실|위원회)", "identity"),
    "평화": (r"(?<!민주)평화(?!당)", "identity"),
    "복지": (r"(?<!보건)복지(?!부|위원회|위|실|관)", "identity"),
    "개혁": (r"개혁(?!보수신당|신당)", "identity"),
    "적폐": (r"적폐", "identity"),
    "법치": (r"법치", "identity"),
    "인권": (r"인권(?!위원회|위|위원)", "identity"),
    "분배": (r"분배", "identity"),
    "성장": (r"성장", "identity"),
    "규제": (r"규제", "identity"),
    # control candidates (no camp split expected; frequency-matched later)
    "예산": (r"예산(?!결산|정책처|안)", "control"),
    "도로": (r"도로(?!공사)", "control"),
    "교육": (r"(?<!사회부총리겸)교육(?!부|위원회|위|청|감)", "control"),
    "통계": (r"통계(?!청)", "control"),
}
COMPILED = {w: re.compile(p) for w, (p, _) in WORDS.items()}
CHILD = re.compile(r"자녀|딸|아들")
ADMIT = re.compile(r"입시|입학|부정\s?입학|특혜\s?입학|표창장|논문\s?저자")

GONGJEONG_FROM, GONGJEONG_TO = date(2019, 5, 1), date(2020, 2, 1)


def camp_of(party):
    if party in CON:
        return "con"
    if party in DEM:
        return "dem"
    return "other"


def quarter_offset(d, flip):
    """Quarters since the flip: [flip, flip+91d) = 0, [flip-91d, flip) = -1, ..."""
    return (d - flip).days // 91


def nested():
    return defaultdict(nested)


def main():
    t0 = time.time()
    res = PartyResolver()
    join = SpeakerJoin(res)

    # pass 1: learn mem_id -> member code from photo-coded speeches
    def records():
        with gzip.open(SPEECHES, "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)

    join.learn(r for r in records() if is_member_speech(r))
    print(f"learned mem_id map ({len(join.memid)}) in {time.time()-t0:.0f}s", flush=True)

    usage = nested()      # usage[word][flip][camp][window] = count ; window in pre/post (12 mo)
    spk = nested()        # spk[word][flip][camp][window] = set(member)
    q_use = nested()      # q_use[word][flip][camp][q] = count
    q_spk = nested()
    gj_week = nested()    # gj_week[camp][iso-week-monday] = [usages, set(speakers)]
    child_admit = nested()  # [camp][week] = speeches
    camp_seen = defaultdict(int)
    party_cache = {}
    n = n_member = 0

    for r in records():
        n += 1
        if n % 500000 == 0:
            print(f"{n:,} speeches, {time.time()-t0:.0f}s", flush=True)
        if not is_member_speech(r):
            continue
        code, _ = join.member(r)
        if code is None:
            continue
        key = (code, r["dae"], r["date"])
        if key not in party_cache:
            party_cache[key] = res.party_on(code, r["dae"], r["date"], main=True)
        party = party_cache[key]
        if party is None:
            continue
        n_member += 1
        camp = camp_of(party)
        camp_seen[(camp, party)] += 1
        d = date.fromisoformat(r["date"])
        text = r.get("text") or ""
        hits = {w: len(rx.findall(text)) for w, rx in COMPILED.items()}

        for fl, fd in FLIPS.items():
            days = (d - fd).days
            if abs(days) > 3 * 365:
                continue
            win = "pre" if -365 <= days < 0 else "post" if 0 <= days < 365 else None
            q = quarter_offset(d, fd)
            for w, c in hits.items():
                if not c:
                    continue
                if win:
                    usage[w][fl][camp][win] = usage[w][fl][camp].get(win, 0) + c
                    s = spk[w][fl][camp].get(win)
                    if not isinstance(s, set):
                        s = spk[w][fl][camp][win] = set()
                    s.add(code)
                qk = str(q)
                prev = q_use[w][fl][camp].get(qk, 0)
                q_use[w][fl][camp][qk] = (prev if isinstance(prev, int) else 0) + c
                s = q_spk[w][fl][camp].get(qk)
                if not isinstance(s, set):
                    s = q_spk[w][fl][camp][qk] = set()
                s.add(code)

        if GONGJEONG_FROM <= d < GONGJEONG_TO and hits["공정"]:
            wk = date.fromordinal(d.toordinal() - d.weekday()).isoformat()
            cell = gj_week[camp].get(wk)
            if not isinstance(cell, list):
                cell = gj_week[camp][wk] = [0, set()]
            cell[0] += hits["공정"]
            cell[1].add(code)

        if CHILD.search(text) and ADMIT.search(text):
            wk = date.fromordinal(d.toordinal() - d.weekday()).isoformat()
            prev = child_admit[camp].get(wk, 0)
            child_admit[camp][wk] = (prev if isinstance(prev, int) else 0) + 1

    def plain(x):
        if isinstance(x, dict):
            return {k: plain(v) for k, v in x.items()}
        if isinstance(x, set):
            return len(x)
        if isinstance(x, list):
            return [plain(v) for v in x]
        return x

    # gate table: per word × flip, min over camps × windows of speakers and usages
    gate = {}
    for w, (_, cls) in WORDS.items():
        row = {"class": cls}
        for fl in FLIPS:
            cells = [(plain(usage[w][fl][c].get(win, 0)), plain(spk[w][fl][c].get(win, set())))
                     for c in ("con", "dem") for win in ("pre", "post")]
            row[fl] = {"min_usages": min(u for u, _ in cells), "min_speakers": min(s for _, s in cells),
                       "cells": {f"{c}_{win}": {"usages": u, "speakers": s}
                                 for (c, win), (u, s) in zip([(c, wn) for c in ("con", "dem")
                                                               for wn in ("pre", "post")], cells)}}
        gate[w] = row

    out = {
        "note": ("Gate counts only: regex on raw text, provisional camps (con/dem), member-role speeches. "
                 "Windows are 12 months before/after the inauguration; quarters are 91-day bins "
                 "relative to it (0 = first quarter after). 20대 starts 2016-05-30, so the 2017 'pre' "
                 "window is ~11 months."),
        "flips": {k: v.isoformat() for k, v in FLIPS.items()},
        "patterns": {w: p for w, (p, _) in WORDS.items()},
        "n_speeches": n, "n_member_speeches_with_party": n_member,
        "camp_party_counts": {f"{c}|{p}": k for (c, p), k in sorted(camp_seen.items(), key=lambda x: -x[1])},
        "gate": gate,
        "quarters": {"usages": plain(q_use), "speakers": plain(q_spk)},
        "gongjeong_2019_weekly": plain(gj_week),
        "child_admission_weekly": plain(child_admit),
        "seconds": round(time.time() - t0),
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
