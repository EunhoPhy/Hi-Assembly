"""src/assembly/tokenizer.py (Kiwi content morphemes + prefix glue).  python -m pytest tests -q"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
pytest.importorskip("kiwipiepy")
from assembly.tokenizer import Tokenizer  # noqa: E402


@pytest.fixture(scope="module")
def T():
    return Tokenizer(num_workers=1)


@pytest.mark.parametrize("text, concept", [
    ("공정한 경쟁", "공정"), ("공정성을 확보", "공정"), ("공정하게 처리", "공정"),
    ("보편적 복지를 확대", "복지"), ("국민에게 돌려드리겠습니다", "국민"), ("자유를 지키는", "자유"),
])
def test_inflected_forms_give_the_concept(T, text, concept):
    assert concept in T(text)


@pytest.mark.parametrize("text, token", [
    ("비정규직 문제", "비정규직"), ("반부패 정책", "반부패"), ("탈원전 정책", "탈원전"), ("불공정 거래", "불공정"),
])
def test_prefix_stays_with_its_noun(T, text, token):
    out = T(text)
    assert token in out
    assert token[1:] not in out          # e.g. no bare 정규직 for 비정규직


@pytest.mark.parametrize("text, token", [
    ("보건복지부 장관", "복지"), ("공정거래위원회가 조사", "공정"), ("서울시장께서", "시장"), ("공정위 조사", "공정"),
    ("국민연금공단 이사장", "국민"), ("인사혁신처장", "혁신"), ("국가안보실장은", "안보"),
    ("보건복지부 장관님", "복지"), ("보건복지부 장관님께서", "복지"), ("보건복지부장관님", "복지"),
])
def test_institutions_are_not_the_concept(T, text, token):
    assert token not in T(text)


def test_concept_next_to_institution_still_counts(T):
    out = T("보건복지부의 복지 정책과 공정거래위원회의 공정한 조사, 서울 시장 상인")
    assert out.count("복지") == 1 and out.count("공정") == 1 and out.count("시장") == 1


def test_user_words_do_not_merge_spaced_words(T):
    assert T("보건 복지 정책") == ["보건", "복지", "정책"]


def test_without_userdict_full_names_split(T):
    assert "복지" in Tokenizer(num_workers=1, userdict=None)("보건복지부 장관")


def test_masks_pass_through(T):
    out = T("〈정당〉 위원입니다. 〈여야〉가 합의한 〈정당〉의 안")
    assert out.count("〈정당〉") == 2 and out.count("〈여야〉") == 1


def test_segments_split_sentences(T):
    segs = T.segments("공정이 중요합니다. 복지도 중요합니다!\n자유도 그렇습니다")
    assert len(segs) == 3 and segs[0][0] == "공정" and "자유" in segs[2]


def test_deterministic(T):
    s = "문재인 대통령께서 탈원전을 선언하고 공론화위원회의 객관성과 공정성이 담보되느냐"
    assert T(s) == T(s) == Tokenizer(num_workers=1)(s)
