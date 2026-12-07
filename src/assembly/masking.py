"""Mask party names and ruling-status words in Assembly speeches.

Why: party names contain our concept words (더불어**민주**당, **국민**의힘, **정의**당, **자유**한국당,
민주**평화**당, **개혁**신당, **민생**당). Left in, a camp classifier reads the party name and "finds" a
split in 민주 or 국민 that is only a label. Ruling-status words (여당, 야당, 범여권 ...) are masked
too: they would leak which camp governs, and H2b tests exactly that (camp vs ruling status).

Two placeholder tokens, each one token for any downstream tokenizer that keeps 〈…〉 together:
    PARTY  = "〈정당〉"   any party or floor-group name, full or abbreviated
    RULING = "〈여야〉"   여당 / 야당 / 집권당 / 범여권 / 야권 / 당정(청) ...

Rules (each one is pinned by a test in tests/test_masking.py):
  * Longest name first, so 더불어민주당 is one mask, not 더불어 + mask.
  * Multi-word names also match with one space at the word border (자유 한국당 → 〈정당〉; leaving
    "자유 〈정당〉" would leak the concept word into the party's context).
  * A prefix glued to a party name is masked with it (친민주당, 범민주당 → 〈정당〉).
  * Concept words outside names stay: 민주주의, 국민의 안전, 정의로운, 자유민주주의, 평화, 개혁.
  * Names that are also ordinary phrases are only masked in their unspaced form (국민의힘, not 국민의 힘;
    바른정당, not 바른 정당),
    and three are only masked while the party existed (시대전환, 새로운미래, 국민의미래; see DATED).
  * Bare 여권/야권 are masked as words (친여권, 여권은 → 〈여야〉), including 여권 "passport": its
    passport sense carries no concept we study, and the team judged the ruling-camp leak worse
    (decision 2026-12-07; foreign workers and human-rights debate mostly use 비자). Not masked: 여권
    inside a word (참여권, 관여권, 분야권역) and 여권 女權 "women's rights" (여권 신장/운동/주의/향상).
  * NOT masked, on purpose: 노동당 (mostly North Korea's 조선노동당), 공화당 (mostly the US party),
    여야 (names both sides, so leaks no status), and generic 정당/양당/소수정당/위성정당.
  * Full list of rules and their reasons: docs/MASKING.md.
"""
from __future__ import annotations

import re
from collections import Counter

PARTY = "〈정당〉"
RULING = "〈여야〉"

# Party and floor-group names in 20·21대 speeches (2016–2024), including predecessors that speakers
# cite. A space in an entry means "optional single space here". Order does not matter; the
# pattern is built longest-first.
PARTY_NAMES = [
    # conservative lineage and satellites
    "한나라당", "새누리당", "새누리", "자유 한국당", "한국당", "자한당", "미래 통합당", "통합당", "미통당",
    "국민의힘", "국힘당", "국힘", "미래 한국당", "국민의미래", "바른정당", "바른당", "새로운 보수당", "새보수당",
    "늘푸른 한국당", "대한 애국당", "우리 공화당", "친박 신당", "자유 통일당", "기독 자유 통일당",
    "자유 공화당", "전진당", "한국 경제당",
    # democratic lineage and satellites
    "새천년 민주당", "열린 우리당", "통합 민주당", "민주 통합당", "새정치 민주연합", "새정치연합",
    "더불어 민주당", "민주당", "더불어 시민당", "시민당", "열린 민주당", "열민당", "더불어 민주연합",
    # third-way parties
    "국민의당", "바른 미래당", "바미당", "민주 평화당", "민평당", "평화당", "대안 신당", "민생당",
    "개혁 신당", "새로운미래", "시대전환", "미래당", "한국의희망",
    # progressive parties
    "민주 노동당", "통합 진보당", "진보 정의당", "정의당", "녹색 정의당", "녹색당", "민중당", "진보당",
    "기본 소득당", "조국 혁신당", "사회 민주당", "새민중정당", "새진보연합",
    # others cited in debate
    "국가 혁명당", "국가 혁명 배당금당", "자유 선진당", "선진 통일당", "자민련",
]
# Raw patterns: the 2018–2020 floor group of 민주평화당+정의당 (its name carries 평화 and 정의), and
# 더민주(당), which must not eat "더민주적" ("more democratic").
GROUP_PATTERNS = [r"평화와\s?정의의\s?의원\s?모임", r"평화와\s?정의", r"더민주당?(?![적주화성])",
                  r"미래를\s?향한\s?전진\s?4\.0"]

# Names that are also ordinary phrases: masked only inside [from, to] (ISO dates, inclusive).
# 시대전환 "transition of an era"; 새로운미래 / 국민의미래 are phrases when unspaced in old text.
DATED = {
    "시대전환": ("2020-01-01", "2024-12-31"),
    "새로운미래": ("2024-01-01", "9999-12-31"),
    "국민의미래": ("2024-02-01", "9999-12-31"),
}

# A short prefix glued to a party name belongs to the mask: 친민주당, 범민주당, 반한국당, 비국힘.
_PREFIX = r"(?:친|반|비|범|탈|구)?"

RULING_PATTERNS = [
    r"정부\s?여당", r"집권\s?여당", r"거대\s?여당", r"거대\s?야당", r"제1\s?야당",
    r"여당", r"야당", r"집권당", r"범여권", r"범야권", r"당정청", r"당정\s?협의", r"고위\s?당정",
    # bare 여권/야권 only as a word (not 참여권, 분야권역) and not 여권 女權 "women's rights"
    r"(?<![가-힣])(?:친|반)?여권(?!\s?(?:신장|운동|주의|향상|론))",
    r"(?<![가-힣])(?:친|반)?야권",
]


def _name_regex(name: str) -> str:
    return r"\s?".join(re.escape(part) for part in name.split(" "))


def _compile(names, prefix=""):
    alts = sorted({_name_regex(n) for n in names}, key=len, reverse=True)
    return re.compile(prefix + "(?:" + "|".join(alts) + ")")


_UNDATED = [n for n in PARTY_NAMES if n.replace(" ", "") not in DATED]
_PARTY_RE = _compile(_UNDATED, _PREFIX)
_GROUP_RE = re.compile("|".join(GROUP_PATTERNS))
_DATED_RE = {n: re.compile(_PREFIX + re.escape(n)) for n in DATED}
_RULING_RE = re.compile("|".join(sorted(RULING_PATTERNS, key=len, reverse=True)))


def mask(text: str, date: str | None = None, counts: Counter | None = None) -> str:
    """Return ``text`` with party names → PARTY and ruling-status words → RULING.

    ``date`` (YYYY-MM-DD, the meeting date) switches on the DATED names inside their windows;
    without a date they are left alone. ``counts`` (a Counter), if given, is incremented per
    masked surface form so that the masking can be audited on the full corpus."""
    def sub(rx, token, s):
        def rep(m):
            if counts is not None:
                counts[m.group()] += 1
            return token
        return rx.sub(rep, s)

    text = sub(_GROUP_RE, PARTY, text)
    if date is not None:
        for name, (lo, hi) in DATED.items():
            if lo <= date <= hi:
                text = sub(_DATED_RE[name], PARTY, text)
    text = sub(_PARTY_RE, PARTY, text)
    text = sub(_RULING_RE, RULING, text)
    return text


def mask_record(rec: dict, counts: Counter | None = None) -> dict:
    """Copy of a speech record (data/README.md format) with ``text`` masked using its ``date``."""
    return dict(rec, text=mask(rec["text"], rec.get("date"), counts))
