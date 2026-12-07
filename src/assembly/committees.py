"""Committee lineage: map any committee name in data/api/meetings.csv to a stable analysis stratum.

Committee names changed inside 20·21대 (미래창조과학방송통신위원회 → 과학기술정보방송통신위원회, 안전행정 →
행정안전, 산업통상자원 → 산업통상자원중소벤처기업 in 2017; 교육문화체육관광 split into 교육 and 문화체육관광
in 2018). Comparing camps *within* a committee over 2016–2024 needs one stratum per lineage, so:

  short    the committee as named at the time (미방, 과방, 교문, 교육 ...)
  stratum  stable across the whole period (과방 covers 미방+과방; 교문 covers 교문+교육+문체)

Standing committees come from the hand-built table data/committee_lineage.csv. Everything else is
rule-based: subcommittees and 안건조정위원회 inherit their parent's stratum (``sub=True``); 인사청문,
국정조사 and 전원위원회 get their own strata; any other special committee is stratum 특위.
"""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

TABLE = Path(__file__).resolve().parents[2] / "data" / "committee_lineage.csv"

FIVE = ("과방", "법사", "행안", "산자", "기재")   # the team's 5-committee subset (reported alongside)


@lru_cache(maxsize=None)
def load_table(path: str | None = None) -> dict:
    with open(path or TABLE, encoding="utf-8") as f:
        return {r["name"]: r for r in csv.DictReader(f)}


def _parent(comm: str) -> tuple[str, bool]:
    """'기획재정위원회 조세소위원회' → ('기획재정위원회', True). Sub-bodies are written after a space."""
    comm = comm.strip()
    if " " in comm:
        return comm.split(" ", 1)[0], True
    return comm, False


def committee_info(comm: str, date: str | None = None) -> dict:
    """Stratum information for a meeting's ``COMM`` (and its date, YYYY-MM-DD, if given).

    Returns dict(parent, short, stratum, sub, special). Raises ValueError if ``date`` lies outside
    the standing committee's validity window (a sign of a wrong table row)."""
    parent, sub = _parent(comm)
    table = load_table()
    row = table.get(parent)
    if row is not None:
        if date is not None and not (row["valid_from"] <= date <= row["valid_to"]):
            raise ValueError(f"{parent} not valid on {date} ({row['valid_from']}–{row['valid_to']})")
        return {"parent": parent, "short": row["short"], "stratum": row["stratum"], "sub": sub,
                "special": row["stratum"] == "예결"}
    if "인사청문" in parent or "임명동의" in parent or "선출에관한" in parent:
        stratum = "인사청문"
    elif "국정조사" in parent:
        stratum = "국정조사"
    elif "전원위원회" in parent:
        stratum = "전원위"
    elif parent.endswith("특별위원회"):
        stratum = "특위"
    else:
        raise ValueError(f"unknown committee: {comm!r}")
    return {"parent": parent, "short": stratum, "stratum": stratum, "sub": sub, "special": True}
