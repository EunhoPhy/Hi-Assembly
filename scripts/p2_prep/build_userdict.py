"""Build data/tokenizer_userdict.txt: institution and office names Kiwi must keep whole.

Why: Kiwi splits long institution names into their parts (보건복지부 → 보건/복지/부, 공정거래위원회 →
공정/거래/위원회, 서울시장께서 → 서울/시장), so the concept counts for 복지, 공정, 시장, 국민, 혁신 ...
pick up the ministry or company name. Added as NNP user words they stay one token
(docs/TOKENIZER.md, "Institution names").

Source: the speaker positions of data/speeches.jsonl.gz (보건복지부장관 → 보건복지부); a name is kept when
it heads at least MIN_SPEECHES speeches. Plus the heads of the metropolitan cities (서울시장 ...), which
are not witnesses in committee often enough to show up but are talked about all the time.

    python scripts/p2_prep/build_userdict.py
Rerun after the crawl grows; the file is committed so tokens are reproducible without the corpus.
"""
from __future__ import annotations

import collections
import gzip
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "speeches.jsonl.gz"
OUT = ROOT / "data" / "tokenizer_userdict.txt"
MIN_SPEECHES = 20

SUFFIX = (r"위원회|공사|공단|재단|은행|연구원|감독원|감사원|진흥원|평가원|개발원|재판소|법원|검찰청|"
          r"안보실|비서실|조정실|본부|부|처(?!기업)|청")
INST = re.compile(rf"(?:{SUFFIX})")
# A cut followed by one of these is inside a name or a deputy title, not at the end of an institution:
# 부산광역시경제부|시장, 전라남도정무부|지사, 해병대부|사령관, 혁신도시발전추진단부|단장, 주식회사KTCustomer부|문장,
# 한국부|동산원, 2030부|산세계박람회…, 국립부|산과학관, 주상트페테르부|르크, 교원소청|심사위원장.
# The next suffix further right is tried instead (한국부동산원, 2030부산세계박람회유치위원회).
NOT_END = re.compile(r"(?:시장|지사|사령관|단장|문장|동산|르크|심사위원|산(?:세계|과학))")


def institution(position):
    """Leading institution name of a speaker position (보건복지부장관 → 보건복지부), or None."""
    for m in INST.finditer(position):
        if m.start() >= 1 and not NOT_END.match(position, m.end()):
            return position[:m.end()]
    return None


# not an institution, or a department of one (한국감정원부 = 한국감정원 + 부장), or a cut-off name
DROP = re.compile(r"[()㈜․]|^(?:한국|서울|경기도|경기|강원도)?(?:남부|북부|서부|중부|동부|청)$|"
                  r"(?:원|사|소|회|대학교|학교)(?:\w{0,6})?부$|^자문위원회$|기획조정실$|본부$|^주코트디부$|^한국벤처$")
CITIES = ["서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종"]
EXTRA = ([f"{c}시장" for c in CITIES]
         + ["서울특별시장", "부산광역시장", "대구광역시장", "인천광역시장", "광주광역시장", "대전광역시장",
            "울산광역시장", "세종특별자치시장", "중소벤처기업부", "질병관리본부", "우정사업본부", "합동참모본부",
            # names the position cut-off or the drop rule above loses
            "민주평화통일자문회의", "한국벤처투자", "한국수력원자력", "한국감정원", "한국소비자원", "한국공정거래조정원", "한국부동산원"])


def main():
    pos = collections.Counter()
    with gzip.open(SRC, "rt", encoding="utf-8") as f:
        for line in f:
            pos[json.loads(line)["pos"]] += 1
    inst = collections.Counter()
    for p, n in pos.items():
        name = institution(re.sub(r"^부총리겸", "", p or ""))
        if name:
            inst[name] += n
    words = sorted({w for w, n in inst.items() if n >= MIN_SPEECHES and len(w) >= 3 and not DROP.search(w)}
                   | set(EXTRA))
    OUT.write_text("# NNP user words for src/assembly/tokenizer.py; built by scripts/p2_prep/build_userdict.py\n"
                   + "\n".join(words) + "\n", encoding="utf-8")
    print(f"{len(words)} words → {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
