"""Speaker → member (NAAS_CD) → party on the meeting date.

Inputs (all in data/):
  api/members.csv           one row per member × 대수 (scripts/p1_collect/fetch_members.py)
  member_party_events.csv   탈당·입당·제명·승계·의원직 상실, from Korean Wikipedia (fetch_party_events.py)
  party_lineage.csv         party renames/mergers and satellites (hand-built, dates verified)

Party of member m on date d (in term `dae`):
  1. m's own events in that term, matched by name (+ district for namesakes):
       last event on or before d → its new party (seat_loss → not in office)
       otherwise first event after d → its old party (seat_gain → not yet in office)
  2. no event before d → party at election from member_elected_party.csv (Wikipedia member lists);
     members.csv `party_plpt` only if that is missing (the API value is sometimes a later party)
  3. the name is carried forward through party_lineage.csv renames/mergers up to d
     (새누리당 on 2017-03-01 → 자유한국당; 더불어시민당 on 2020-06-01 → 더불어민주당).
``main_party`` maps a satellite to its main party (미래한국당 → 미래통합당), as decided for the analysis.

Speaker → member: the minutes' photo file name is the NAAS_CD for most members; otherwise name (+ 한자 name)
within the term. Namesakes: the minutes add a hint, 이수진(비) for 비례대표 or 최경환(국)/(새)/(한) for the party
initial, matched against each candidate's party on the date; else the minutes' own ``mem_id`` learned
from photo-coded speeches.

**Only member-role speeches (MEMBER_ROLES) may be analysed.** A minister who is also a member (e.g. a
member appointed 장관) speaks for the government; ``is_member_speech`` keeps them out, and a member's
earlier speeches as a civil servant get no party because the member was not in office.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
TERM_START = {20: "2016-05-30", 21: "2020-05-30"}
ELECTION = {20: "2016-04-13", 21: "2020-04-15"}


def _read(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _lo(d):
    """Start of a possibly month-only date ('2017-03' → '2017-03-01'); '' = since ever."""
    return (d + "-01")[:10] if len(d) == 7 else (d or "0000-00-00")


def _hi(d):
    """End of a possibly month-only date ('2020-06' → '2020-06-31'); '' = still existing."""
    return (d + "-31")[:10] if len(d) == 7 else (d or "9999-12-31")


def _norm_district(s):
    return re.sub(r"[\s·,]|특별시|광역시|특별자치시|특별자치도|도$", "", s or "")


# --------------------------------------------------------------------- lineage
class Lineage:
    def __init__(self, path=DATA / "party_lineage.csv"):
        self.rows = _read(path)
        self.by_name = defaultdict(list)
        for r in self.rows:
            for n in {r["party"].split("(")[0]} | {a for a in r["aliases"].split(";") if a}:
                self.by_name[n].append(r)
        self.by_id = {r["party"]: r for r in self.rows}

    def row(self, name, date):
        """Lineage row for a party *name* as used on ``date`` (picks between 국민의당(2016)/(2020) etc.)."""
        if name in self.by_id:                  # an explicit id such as 국민의당(2016)
            return self.by_id[name]
        cands = self.by_name.get(name)
        if not cands:
            raise KeyError(f"party not in party_lineage.csv: {name!r}")
        if len(cands) == 1:
            return cands[0]
        live = [r for r in cands if _lo(r["founded"]) <= date <= _hi(r["ended"])]
        key = lambda r: _lo(r["founded"])
        return max(live or cands, key=key)

    def resolve(self, name, date, anchor=None):
        """Party id on ``date`` after following renames and mergers.

        ``anchor`` is the date on which ``name`` was used (an event date, or the term start for
        members.csv); it decides which party a reused name means (새누리당 in 2016 vs in 2017).

        A name from a later date (members.csv PLPT_NM) is first walked *back* to the party that existed on
        ``date`` (자유한국당 on 2016-08-01 → 새누리당). A merged party walks back to its first listed
        predecessor (미래통합당 → 자유한국당, 민생당 → 바른미래당): members who came in from the other
        partners switched individually and so have their own events."""
        r = self.row(name, anchor or date)
        while r["founded"] and _lo(r["founded"]) > date and r["predecessor"]:
            prev = r["predecessor"].split(";")[0]
            r = self.by_id[prev] if prev in self.by_id else self.row(prev, date)
        seen = set()
        while r["ended"] and r["successor"] and _lo(r["ended"]) <= date and r["party"] not in seen:
            seen.add(r["party"])
            r = self.row(r["successor"], date) if r["successor"] not in self.by_id else self.by_id[r["successor"]]
        return r["party"]

    def main_party(self, party_id):
        r = self.by_id[party_id]
        return r["satellite_of"] or party_id

    def camp(self, party_id, wide=False):
        """Camp of a party id, as pre-registered 2026-12-14 (docs/PREREGISTRATION.md §2).
        Main analysis (``wide=False``): "con" (새누리당(2012)→자유한국당→미래통합당→국민의힘 + satellites),
        "dem" (더불어민주당 + satellites + 열린민주당), "other" (excluded). Sensitivity (``wide=True``):
        "con" / "pro" / "third" / "none" (무소속)."""
        return self.by_id[party_id]["camp_wide" if wide else "camp"]


# --------------------------------------------------------------------- members
class PartyResolver:
    def __init__(self, data=DATA):
        self.lineage = Lineage(data / "party_lineage.csv")
        self.members = _read(data / "api" / "members.csv")
        self.by_key = {(m["naas_cd"], int(m["dae"])): m for m in self.members}
        self.by_name = defaultdict(list)                     # (name, dae) -> member rows
        for m in self.members:
            self.by_name[(m["name"], int(m["dae"]))].append(m)
            if m["name_hanja"]:
                self.by_name[(m["name_hanja"], int(m["dae"]))].append(m)
        self.events = defaultdict(list)                      # (naas_cd, dae) -> events in file order
        self.unmatched = []
        for e in _read(data / "member_party_events.csv"):
            if e["kind"] == "party":
                continue
            m = self._match_event(e)
            if m is None:
                self.unmatched.append(e)
            else:
                self.events[(m["naas_cd"], int(e["dae"]))].append(e)
        for evs in self.events.values():
            evs.sort(key=lambda e: e["date"])                # stable: same-day events keep file order
        self.elected = {}                                    # (naas_cd, dae) -> party at election
        for e in _read(data / "member_elected_party.csv"):
            m = self._match_event(e)
            if m is not None:
                self.elected[(m["naas_cd"], int(e["dae"]))] = e["elected_party"]

    def _match_event(self, e):
        cands = self.by_name.get((e["name"], int(e["dae"])), [])
        if len(cands) > 1:
            d = _norm_district(e["district"])
            cands = [m for m in cands if (d and _norm_district(m["district"]).endswith(d))
                     or (d.startswith("비례") and m["district_kind"].startswith("비례"))] or cands
        return cands[0] if len(cands) == 1 else None

    def party_on(self, naas_cd, dae, date, main=False):
        """Party id of member ``naas_cd`` on ``date`` (YYYY-MM-DD), or None if not in office then."""
        m = self.by_key.get((naas_cd, int(dae)))
        if m is None:
            return None
        evs = self.events.get((naas_cd, int(dae)), [])
        before = [e for e in evs if e["date"] <= date]
        if before:
            last = before[-1]
            name, anchor = (None if last["kind"] == "seat_loss" else last["to_party"]), last["date"]
        elif evs and evs[0]["kind"] == "seat_gain":
            return None                                      # not yet in office
        elif (naas_cd, int(dae)) in self.elected:
            name, anchor = self.elected[(naas_cd, int(dae))], ELECTION[int(dae)]
        elif evs:
            name, anchor = evs[0]["from_party"], evs[0]["date"]
        else:
            name, anchor = m["party_plpt"], TERM_START[int(dae)]
        if not name:
            return None
        pid = self.lineage.resolve(name, date, anchor)
        return self.lineage.main_party(pid) if main else pid


# ------------------------------------------------------------------ speakers
MEMBER_ROLES = {"위원", "소위원장", "위원장", "의원", "간사", "의장", "부의장",
                "위원장대리", "소위원장대리", "위원장직무대리"}
_HINT = re.compile(r"\(([^)]{1,2})\)$")


def is_member_speech(s):
    return s.get("pos") in MEMBER_ROLES


class SpeakerJoin:
    """Map speech records (data/README.md format) to member codes."""

    def __init__(self, resolver: PartyResolver):
        self.r = resolver
        self.memid = {}                                     # (dae, mem_id) -> naas_cd, learned from photos

    def learn(self, recs):
        votes = defaultdict(lambda: defaultdict(int))
        for s in recs:
            if s.get("photo") and s.get("mem_id") and (s["photo"], int(s["dae"])) in self.r.by_key:
                votes[(int(s["dae"]), s["mem_id"])][s["photo"]] += 1
        for k, v in votes.items():
            if len(v) == 1:                                 # a mem_id seen with two codes is not trusted
                self.memid[k] = next(iter(v))

    def member(self, s):
        """(naas_cd, how) or (None, reason)."""
        dae = int(s["dae"])
        if s.get("photo") and (s["photo"], dae) in self.r.by_key:
            return s["photo"], "photo"
        raw = re.sub(r"\s+", "", s.get("name") or "")
        hint = _HINT.search(raw)
        base = _HINT.sub("", raw)
        cands = {m["naas_cd"] for m in self.r.by_name.get((base, dae), [])}
        if hint and len(cands) > 1:
            h = hint.group(1)
            if h in ("비", "비례"):
                cands = {c for c in cands if self.r.by_key[(c, dae)]["district_kind"].startswith("비례")}
            else:                       # party initial: prefer a party name starting with it, then containing it
                party = {c: self.r.party_on(c, dae, s["date"]) or "" for c in cands}
                cands = ({c for c in cands if party[c].startswith(h)}
                         or {c for c in cands if h in party[c]} or cands)
        if len(cands) == 1:
            return next(iter(cands)), "name"
        if s.get("mem_id") and (dae, s["mem_id"]) in self.memid:
            return self.memid[(dae, s["mem_id"])], "mem_id"
        return None, ("namesake" if cands else "not_member")
