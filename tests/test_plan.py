"""src/assembly/plan.py agrees with docs/ANALYSIS_PLAN.md.  python -m pytest tests -q"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from assembly import plan as P  # noqa: E402

DOC = (ROOT / "docs" / "ANALYSIS_PLAN.md").read_text(encoding="utf-8")


def test_windows():
    assert P.windows("2017-05-10") == (("2016-05-10", "2017-05-10"), ("2017-05-10", "2018-05-10"))
    assert P.shift_months("2022-01-15", -1) == "2021-12-15"


def test_every_candidate_is_in_the_registered_document():
    for c in P.STATUS + P.IDENTITY + P.IDENTITY_SECURITY + P.CONTROL_NAMED:
        assert P.name(c) in DOC, c


def test_classes_disjoint_and_excluded_absent():
    groups = [P.STATUS, P.IDENTITY, P.IDENTITY_SECURITY, P.CONTROL_NAMED]
    names = [P.name(c) for g in groups for c in g]
    assert len(names) == len(set(names))
    assert not set(P.EXCLUDED) & set(names)


def test_dates_match_document():
    for d in list(P.FLIPS.values()) + list(P.EVENTS.values()) + list(P.IMPEACHMENT) + [P.BAREUN_SPLIT]:
        assert d in DOC, d


def test_gate_tiers_in_document():
    for s, u in P.GATE.values():
        assert f"화자 {s}명 이상, 용례 {u}건 이상" in DOC
