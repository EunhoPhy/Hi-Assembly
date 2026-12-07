"""src/assembly/parties.py: party of a member on a date, and speaker → member join.  python -m pytest tests -q"""
import gzip
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from assembly.parties import PartyResolver, SpeakerJoin, is_member_speech  # noqa: E402


@pytest.fixture(scope="module")
def R():
    return PartyResolver()


def code(R, name, dae, district_part=""):
    c = [m["naas_cd"] for m in R.by_name[(name, dae)] if district_part in m["district"]]
    assert len(c) == 1, (name, dae, district_part, c)
    return c[0]


@pytest.mark.parametrize("name, dae, district, date, party", [
    # no own event: party at election, carried through renames (PLPT_NM says 자유한국당)
    ("최경환", 20, "경산", "2016-08-01", "새누리당(2012)"),
    ("최경환", 20, "경산", "2017-03-01", "자유한국당"),
    ("최경환", 20, "광주", "2016-08-01", "국민의당(2016)"),
    # 2016-12-27 탈당 → 2017-01-24 바른정당 → 2017-05-02 탈당 → 2017-05-06 자유한국당 복당
    ("김성태", 20, "강서", "2017-01-01", "무소속"),
    ("김성태", 20, "강서", "2017-03-01", "바른정당"),
    ("김성태", 20, "강서", "2017-06-01", "자유한국당"),
    ("이언주", 20, "", "2017-05-01", "국민의당(2016)"),
    ("이언주", 20, "", "2020-03-01", "미래통합당"),
    # corrected Wikipedia date (data/member_party_events_fixes.csv)
    ("민형배", 21, "", "2022-06-01", "무소속"),
    ("민형배", 21, "", "2023-06-01", "더불어민주당"),
    ("윤미향", 21, "", "2021-07-01", "무소속"),
    ("용혜인", 21, "", "2020-06-01", "기본소득당"),
    ("조정훈", 21, "", "2023-10-01", "국민의힘"),
])
def test_party_on(R, name, dae, district, date, party):
    assert R.party_on(code(R, name, dae, district), dae, date) == party


def test_not_in_office(R):
    c = code(R, "송언석", 20)                  # entered by the 2018 by-election
    assert R.party_on(c, 20, "2016-11-16") is None
    assert R.party_on(c, 20, "2018-07-01") is not None


def test_satellite_maps_to_main_party(R):
    # elected for 미래한국당 (21대 비례 1번); before the 2020-05-29 merger
    c = code(R, "윤주경", 21)
    assert R.party_on(c, 21, "2020-05-20") == "미래한국당"
    assert R.party_on(c, 21, "2020-05-20", main=True) == "미래통합당"
    assert R.party_on(c, 21, "2021-01-01") == "국민의힘"


def test_every_event_matches_one_member(R):
    assert R.unmatched == []
    assert len(R.elected) == len(R.members)


def test_sample_join():
    path = ROOT / "data" / "speeches_sample.jsonl.gz"
    if not path.exists():
        pytest.skip("sample not present")
    R = PartyResolver()
    J = SpeakerJoin(R)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    J.learn(recs)
    ms = [s for s in recs if is_member_speech(s)]
    joined = [s for s in ms if J.member(s)[0]]
    assert len(joined) / len(ms) > 0.99
    with_party = [s for s in joined if R.party_on(J.member(s)[0], s["dae"], s["date"])]
    assert len(with_party) / len(joined) > 0.99
    # ministers are not member speeches, even when the minister is also a member
    assert not any(is_member_speech(s) for s in recs if s["pos"].endswith("장관"))
