"""Tests for src/assembly/committees.py against the real meeting list.  python -m pytest tests -q"""
import csv
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from assembly.committees import FIVE, committee_info, load_table  # noqa: E402

MEETINGS = ROOT / "data" / "api" / "meetings.csv"


@pytest.fixture(scope="module")
def meetings():
    with open(MEETINGS, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def test_every_meeting_maps_and_date_is_valid(meetings):
    # raises on an unknown name or a meeting outside its committee's validity window
    strata = Counter(committee_info(r["COMM"], r["DATE"])["stratum"] for r in meetings)
    assert sum(strata.values()) == len(meetings) == 7293
    assert set(FIVE) <= set(strata)


def test_renamed_committees_share_a_stratum():
    assert committee_info("미래창조과학방송통신위원회", "2017-01-10")["stratum"] == "과방"
    assert committee_info("과학기술정보방송통신위원회", "2020-01-10")["stratum"] == "과방"
    assert committee_info("안전행정위원회")["stratum"] == committee_info("행정안전위원회")["stratum"] == "행안"
    assert committee_info("산업통상자원위원회")["stratum"] == "산자"
    assert {committee_info(c)["stratum"] for c in ("교육문화체육관광위원회", "교육위원회", "문화체육관광위원회")} == {"교문"}
    assert committee_info("교육위원회")["short"] == "교육"


def test_subcommittees_inherit_parent():
    i = committee_info("기획재정위원회 조세소위원회")
    assert (i["stratum"], i["sub"], i["parent"]) == ("기재", True, "기획재정위원회")
    assert committee_info("법제사법위원회 상법일부개정법률안(8건)에대한안건조정위원회")["stratum"] == "법사"


def test_special_committees():
    assert committee_info("국무총리(김부겸)임명동의에관한인사청문특별위원회")["stratum"] == "인사청문"
    assert committee_info("중앙선거관리위원회위원(문상부)선출에관한인사청문특별위원회")["stratum"] == "인사청문"
    assert committee_info("용산이태원참사진상규명과재발방지를위한국정조사특별위원회")["stratum"] == "국정조사"
    assert committee_info("정치개혁특별위원회 정치개혁제1소위원회")["stratum"] == "특위"
    assert committee_info("예산결산특별위원회 예산안등조정소위원회")["stratum"] == "예결"


def test_validity_window_enforced():
    with pytest.raises(ValueError):
        committee_info("안전행정위원회", "2019-01-01")
    with pytest.raises(ValueError):
        committee_info("없는위원회")


def test_table_chain_consistent():
    t = load_table()
    for name, r in t.items():
        if r["predecessor"]:
            prev = t[r["predecessor"]]
            assert prev["stratum"] == r["stratum"]
            assert prev["valid_to"] < r["valid_from"]
