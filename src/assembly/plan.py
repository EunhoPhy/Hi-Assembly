"""Constants of the analysis plan (docs/ANALYSIS_PLAN.md, first written 2026-12-14).

Code reads these instead of repeating them; tests/test_plan.py checks them against the document.
Change them only together with the document and with the reason in the commit message (plan §0).
Fixed for good: F2 is tested once; concept classes are set before any semantic score is seen.
"""
from __future__ import annotations

# §3.2 candidates with a-priori classes. Multi-token concepts are tuples of consecutive tokens.
STATUS = ["책임", "민생", "견제", "협치", "정쟁", ("국정", "운영"), "발목", "독주"]
IDENTITY = ["공정", "불공정", "자유", "복지", "성장", "개혁", "노동", "인권", "평등", "불평등", "분배", "규제",
            "법치", "법치주의", "민주주의"]
IDENTITY_SECURITY = ["안보", "평화", "동맹", "국방", "북한", "비핵", "도발"]
CONTROL_NAMED = ["예산", "도로", "교육", "통계"]
EXCLUDED = ["정의", "시장", "민주", "적폐", "내로남불", "정치보복"]          # §3.1, never concepts or controls

CLASSES = {**{c: "status" for c in STATUS}, **{c: "identity" for c in IDENTITY},
           **{c: "identity_security" for c in IDENTITY_SECURITY}, **{c: "control" for c in CONTROL_NAMED}}

# §3.2 gate: both flips, each of camp(con, dem) × (12 months before, 12 months after)
GATE = {"analysis": (20, 50), "core": (30, 100)}     # tier -> (min speakers, min usages) per cell
GATE_CAMPS = ("con", "dem")
WINDOW_MONTHS = 12

# §3.2 control draw
N_RANDOM_CONTROLS = 30
CONTROL_SEED = 20261214
MIN_FREE_SHARE = 0.5

# §4 dates
FLIPS = {"F1": "2017-05-10", "F2": "2022-05-10"}          # F1 discovery, F2 test (run once)
IMPEACHMENT = ("2016-12-09", "2017-03-10")
BAREUN_SPLIT = "2017-01-24"
EVENTS = {"E1": "2016-10-19", "E2": "2019-08-09", "E3": "2022-04-10"}


def name(c) -> str:
    """Display name of a concept: '국정운영' for ('국정', '운영')."""
    return "".join(c) if isinstance(c, tuple) else c


def shift_months(date: str, months: int) -> str:
    """'2017-05-10' shifted by whole months (day kept; the dates used here are all ≤ 28)."""
    y, m, d = int(date[:4]), int(date[5:7]), date[8:]
    k = y * 12 + (m - 1) + months
    return f"{k // 12:04d}-{k % 12 + 1:02d}-{d}"


def windows(flip: str, months: int = WINDOW_MONTHS):
    """((pre_start, flip), (flip, post_end)) as half-open ISO date ranges [start, end)."""
    return (shift_months(flip, -months), flip), (flip, shift_months(flip, months))
