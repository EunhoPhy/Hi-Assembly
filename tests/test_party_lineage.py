"""Consistency checks for data/party_lineage.csv.  python -m pytest tests -q"""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from assembly.masking import PARTY, mask  # noqa: E402

TABLE = ROOT / "data" / "party_lineage.csv"


@pytest.fixture(scope="module")
def rows():
    with open(TABLE, encoding="utf-8") as f:
        return {r["party"]: r for r in csv.DictReader(f)}


def test_links_point_to_rows(rows):
    for r in rows.values():
        for col in ("successor", "satellite_of"):
            if r[col]:
                assert r[col] in rows, (r["party"], col, r[col])
        if r["end_type"]:
            assert r["ended"] and r["successor"] in rows, r["party"]


def test_dates_ordered(rows):
    for r in rows.values():
        if r["founded"] and r["ended"]:
            assert r["founded"] <= r["ended"], r["party"]
        if r["successor"] and r["ended"]:
            succ = rows[r["successor"]]
            # a successor exists by the time its predecessor ends (month precision allowed)
            assert succ["founded"][:7] <= r["ended"][:7], (r["party"], r["successor"])


def test_satellites_end_in_their_main_party(rows):
    for r in rows.values():
        if r["satellite_of"]:
            assert r["successor"] == r["satellite_of"], r["party"]


def test_camps_as_preregistered(rows):
    # docs/PREREGISTRATION.md §2 (2026-12-14): two main lineages only; the wide split is a sensitivity analysis
    assert {r["camp"] for r in rows.values()} == {"con", "dem", "other"}
    assert {r["camp_wide"] for r in rows.values()} == {"con", "pro", "third", "none"}
    con = {p for p, r in rows.items() if r["camp"] == "con"}
    dem = {p for p, r in rows.items() if r["camp"] == "dem"}
    assert con == {"새누리당(2012)", "자유한국당", "미래통합당", "국민의힘", "미래한국당", "국민의미래"}
    assert dem == {"더불어민주당", "더불어시민당", "더불어민주연합", "열린민주당"}
    for p, r in rows.items():
        if r["satellite_of"]:                          # a satellite shares its main party's camp
            assert r["camp"] == rows[r["satellite_of"]]["camp"], p
        if r["camp"] != "other":                       # the narrow camps sit inside the wide ones
            assert r["camp_wide"] == {"con": "con", "dem": "pro"}[r["camp"]], p
    assert rows["무소속"]["camp_wide"] == "none"


def test_every_name_and_alias_is_masked(rows):
    for r in rows.values():
        if r["party"] == "무소속":
            continue
        date = (r["founded"] or "2020-01-01")
        date = date if len(date) == 10 else date + "-15"
        names = {r["party"].split("(")[0]} | {a for a in r["aliases"].split(";") if a}
        for n in names:
            assert mask(n, date) == PARTY, (n, mask(n, date))
