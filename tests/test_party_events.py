"""data/member_party_events.csv (from Korean Wikipedia) must agree with data/party_lineage.csv.
python -m pytest tests -q"""
import csv
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "data" / "member_party_events.csv"
LINEAGE = ROOT / "data" / "party_lineage.csv"


@pytest.fixture(scope="module")
def events():
    if not EVENTS.exists():
        pytest.skip("run scripts/p1_collect/fetch_party_events.py first")
    with open(EVENTS, encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def lineage():
    with open(LINEAGE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    names = {}
    for r in rows:
        for n in {r["party"].split("(")[0]} | {a for a in r["aliases"].split(";") if a}:
            names.setdefault(n, []).append(r)
    return names


def _d(s):
    s = s if len(s) == 10 else s + "-15"
    return date.fromisoformat(s)


def test_every_party_is_in_lineage(events, lineage):
    missing = {p for e in events for p in (e["from_party"], e["to_party"]) if p and p not in lineage}
    assert not missing, missing


def test_kinds_are_complete(events):
    for e in events:
        assert e["date"] and e["kind"] in {"member", "seat_gain", "seat_loss", "party"}, e
        if e["kind"] == "member":
            assert e["name"] and e["from_party"] and e["to_party"], e
        if e["kind"] == "seat_gain":
            assert e["to_party"] and not e["from_party"], e
        if e["kind"] == "seat_loss":
            assert e["from_party"] and not e["to_party"], e


def test_mass_split_2016_12_27(events):
    # 새누리당 비박계 집단 탈당: 29 members on one day (merged table cells must be expanded)
    rows = [e for e in events if e["date"] == "2016-12-27"]
    assert len(rows) == 29 and all(e["from_party"] == "새누리당" for e in rows)


def test_party_level_events_match_lineage_dates(events, lineage):
    """A merger/rename in the Wikipedia table happens within 14 days of the lineage end date."""
    for e in events:
        if e["kind"] != "party" or e["from_party"] == e["to_party"]:
            continue
        rows = lineage[e["from_party"]]
        if any(r in lineage.get(e["to_party"], []) for r in rows):
            continue      # rename inside one lineage row (대한애국당 → 우리공화당 is an alias change)
        ends = [r["ended"] for r in rows if r["ended"]]
        if not ends:      # lineage keeps the party alive under a successor row (e.g. 정의당 → 녹색정의당)
            assert any(r["party"].split("(")[0] == e["to_party"] or e["to_party"] in r["aliases"]
                       for rs in lineage.values() for r in rs), e
            continue
        gap = min(abs((_d(x) - _d(e["date"])).days) for x in ends)
        assert gap <= 14, (e["from_party"], e["to_party"], e["date"], ends)


# Dates where the Wikipedia table's own seat counts disagree with its own event rows (checked 2026-12-07):
KNOWN_WIKI_COUNT_ERRORS = {
    # one-day: a resignation not yet subtracted in that row's counts; the next row agrees again
    ("20", "2017-11-08"), ("20", "2020-01-30"), ("21", "2021-03-24"), ("21", "2022-05-20"),
    # the table's total drops by one seat on 2020-03-04 with no event row; 무소속 differs by one
    # until the end of the 20대 (one independent member, no camp effect)
    ("20", "2020-03-04"), ("20", "2020-03-26"), ("20", "2020-03-27"), ("20", "2020-03-30"),
    ("20", "2020-04-27"), ("20", "2020-05-15"), ("20", "2020-05-29"),
}


def test_replay_matches_wikipedia_seat_counts(events):
    """End-to-end check of src/assembly/parties.py: on every date of the table, the number of members
    per party that PartyResolver assigns equals the table's seat count for that date."""
    import collections
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from assembly.parties import PartyResolver
    R = PartyResolver()
    seats = {}
    for e in events:
        if e["seats_after"]:
            seats[(e["dae"], e["date"])] = e["seats_after"]
    bad = {}
    for (dae, d), s in seats.items():
        want = collections.Counter()
        for x in s.split("; "):
            k, v = x.split("=")
            want[R.lineage.resolve(k, d)] += int(v)
        got = collections.Counter(p for m in R.members if m["dae"] == dae
                                  for p in [R.party_on(m["naas_cd"], dae, d)] if p)
        diff = {k: (got[k], want[k]) for k in set(got) | set(want) if got[k] != want[k]}
        if diff:
            bad[(dae, d)] = diff
    assert len(seats) > 190
    assert set(bad) <= KNOWN_WIKI_COUNT_ERRORS, {k: v for k, v in bad.items() if k not in KNOWN_WIKI_COUNT_ERRORS}
    assert all(abs(g - w) <= 1 for diff in bad.values() for g, w in diff.values())
