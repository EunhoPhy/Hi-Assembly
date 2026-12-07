"""Unit tests for src/assembly/masking.py.  Run from the repo root:  python -m pytest tests -q"""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from assembly.masking import PARTY, RULING, mask, mask_record  # noqa: E402

P, R = PARTY, RULING


# --- party names: full, abbreviated, spaced, with particles ---------------------------------
@pytest.mark.parametrize("text, expected", [
    ("더불어민주당 위원님", f"{P} 위원님"),
    ("더불어 민주당의 입장", f"{P}의 입장"),
    ("민주당은 반대합니다", f"{P}은 반대합니다"),
    ("더민주 시절", f"{P} 시절"),
    ("더민주당 약칭", f"{P} 약칭"),
    ("국민의힘에서", f"{P}에서"),
    ("국힘당 의원", f"{P} 의원"),
    ("국힘 쪽", f"{P} 쪽"),
    ("자유한국당과 바른미래당", f"{P}과 {P}"),
    ("자유 한국당", P),
    ("새누리당 때", f"{P} 때"),
    ("미래통합당·미래한국당", f"{P}·{P}"),
    ("정의당 대표", f"{P} 대표"),
    ("녹색정의당", P),
    ("민주평화당, 민평당, 평화당", f"{P}, {P}, {P}"),
    ("민생당이", f"{P}이"),
    ("개혁신당", P),
    ("열린민주당", P),
    ("더불어시민당", P),
    ("바른정당 창당", f"{P} 창당"),
    ("국민의당 안", f"{P} 안"),
    ("한나라당", P),
    ("새정치민주연합", P),
    ("친민주당 성향", f"{P} 성향"),
    ("평화와 정의의 의원 모임", P),
    ("진보당", P),
])
def test_party_names_masked(text, expected):
    assert mask(text) == expected


# --- concept words must survive ------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "민주주의를 지키는 것",
    "자유민주주의 체제",
    "국민의 안전",
    "국민의 힘으로 이뤄낸",            # phrase, not the party
    "정의로운 사회",
    "정의 규정을 보면",
    "한반도 평화",
    "검찰 개혁",
    "민생 법안",
    "더민주적인 절차가 필요하다",       # "more democratic"
    "바른 정당 정치를 위해",            # "a proper party"
    "새로운 미래를 열겠습니다",
    "공정한 시장",
])
def test_concepts_untouched(text):
    assert mask(text) == text


# --- deliberate non-masks ------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "참여권 보장",               # 여권 inside a word
    "주민 관여권",
    "여권 신장을 위해",          # 女權 women's rights
    "여권 운동의 역사",
    "분야권역별로",
    "북한 노동당 대회",          # Workers' Party of Korea
    "미국 공화당",
    "여야 합의로",               # names both sides: no ruling-status leak
    "정당 해산 심판",
    "위성정당 방지법",
    "양당 체제",
    "담당 부서, 수당, 해당 사항, 부당하다",
])
def test_not_masked(text):
    assert mask(text) == text


# --- ruling status --------------------------------------------------------------------------
@pytest.mark.parametrize("text, expected", [
    ("여당 간사님", f"{R} 간사님"),
    ("야당은 반대", f"{R}은 반대"),
    ("정부여당이", f"{R}이"),
    ("정부 여당", R),
    ("집권여당", R),
    ("거대 야당의 횡포", f"{R}의 횡포"),
    ("제1야당", R),
    ("범여권과 야권", f"{R}과 {R}"),
    ("여권은 반대하고", f"{R}은 반대하고"),
    ("친여권 인사", f"{R} 인사"),
    ("여권 발급 수수료", f"{R} 발급 수수료"),     # passport sense masked too (decision 2026-12-07)
    ("야권 단일화", f"{R} 단일화"),
    ("당정 협의를 거쳐", f"{R}를 거쳐"),
    ("당정청 회의", f"{R} 회의"),
])
def test_ruling_status_masked(text, expected):
    assert mask(text) == expected


# --- dated names: masked only while the party existed --------------------------------------
def test_dated_names():
    assert mask("시대전환 조정훈 의원", "2021-03-02") == f"{P} 조정훈 의원"
    assert mask("디지털 시대전환", "2017-05-01") == "디지털 시대전환"
    assert mask("새로운미래", "2024-02-20") == P
    assert mask("새로운미래", "2019-02-20") == "새로운미래"
    assert mask("시대전환") == "시대전환"          # no date → not masked


# --- longest match wins: no leftover concept fragments --------------------------------------
@pytest.mark.parametrize("text", ["더불어민주당", "더불어민주연합", "새정치민주연합", "자유한국당", "미래통합당"])
def test_no_fragments(text):
    out = mask(text)
    assert out == P
    for frag in ("민주", "자유", "통합", "더불어"):
        assert frag not in out


def test_counts_and_record():
    c = Counter()
    rec = {"text": "민주당과 국민의힘, 그리고 여당", "date": "2021-01-01", "conf": 1}
    out = mask_record(rec, c)
    assert out["text"] == f"{P}과 {P}, 그리고 {R}"
    assert rec["text"] == "민주당과 국민의힘, 그리고 여당"      # input not modified
    assert c == Counter({"민주당": 1, "국민의힘": 1, "여당": 1})


def test_idempotent():
    s = "더불어민주당과 정부여당, 정의당"
    assert mask(mask(s)) == mask(s)


def test_sample_corpus_no_party_left():
    """On the committed 9-meeting sample, no full party name survives masking."""
    path = ROOT / "data" / "speeches_sample.jsonl.gz"
    if not path.exists():
        pytest.skip("sample not present")
    leftovers = ("더불어민주당", "민주당", "국민의힘", "자유한국당", "새누리당", "정의당", "바른미래당",
                 "국민의당", "미래통합당", "여당", "야당")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            m = mask(r["text"], r["date"])
            for name in leftovers:
                assert name not in m, (name, r["conf"], m[:200])
