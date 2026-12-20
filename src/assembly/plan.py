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


# §6.1 P2 implementation details (fixed 2026-12-20, before any real-concept semantic score)
P2_SEED = 20261220
OCC_CAP_PER_MONTH = 150          # occurrences per word × camp × calendar month
PCA_DIM, GMM_Q, GMM_INIT = 20, 2, 10
MIN_STRATUM = 20                 # usages of a stratum in one word × flip, else pooled into "other"
N_PERM, ALPHA = 999, 0.05
GLMM_AGQ, PRIOR_SD = 7, 5.0
CLF_WINDOW, CLF_MIN_DF, CLF_C, CLF_MIN_CV, CLF_FOLDS = 10, 5, 1.0, 0.55, 5
PRT_MAX_OCC = 500
F1_DATA_END = "2021-05-10"       # the F1 phase looks only at results computed from dates before this
DATA_RANGE = ("2016-05-30", "2024-05-30")   # half-open


def placebo_dates(until: str | None = None) -> list[str]:
    """§6.1 fake flip dates: the 10th of every month ≥ 12 months from both real flips whose ±12-month windows lie in
    the data. ``until``: keep only dates whose post window ends on or before it (F1 phase: F1_DATA_END)."""
    out = []
    for y in range(2016, 2025):
        for m in range(1, 13):
            d = f"{y:04d}-{m:02d}-10"
            (lo, _), (_, hi) = windows(d)
            if lo < DATA_RANGE[0] or hi > DATA_RANGE[1]:
                continue
            if any(shift_months(f, -12) < d < shift_months(f, 12) for f in FLIPS.values()):
                continue
            if until is None or hi <= until:
                out.append(d)
    return out


# §6.3 P3 implementation details (fixed 2026-12-20, before any P3 score)
P3_PRE_WEEKS, P3_POST_WEEKS, P3_MARGIN, P3_BOOT = 8, 12, 0.1, 2000


def event_windows(event: str):
    """(axis_start, pre_start, post_end) for an event date: the camp axis is learned on [axis_start, pre_start)
    (12 months), Δm_s compares [pre_start, event) (8 weeks) with [event, post_end) (12 weeks)."""
    from datetime import date, timedelta
    e = date.fromisoformat(event)
    pre = (e - timedelta(weeks=P3_PRE_WEEKS)).isoformat()
    post = (e + timedelta(weeks=P3_POST_WEEKS)).isoformat()
    return shift_months(pre, -WINDOW_MONTHS), pre, post
