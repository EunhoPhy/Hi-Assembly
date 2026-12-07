"""Corpus loading, cleaning and periodisation for the Sillok semantic-change project.

Two loaders produce the same record format (one JSON object per document):

    {"id": str, "king_no": int, "king": str, "year": int|None, "text": str}

* ``load_snippets``  - the keyword-context corpus derived from the NIKH XML by the
  Sillok-Metrics project (KOGL type 1, 1392-1863).  Used for the v0 prototype.
* ``load_official_xml`` - the full NIKH XML release (data.go.kr 15053647).  Drop the
  ``2nd_*.xml`` files in a folder and the whole pipeline runs on the full text
  (main editions only: 346,035 articles, 41.3M CJK chars = 13.5x the snippet corpus).

Tokenisation is character level: Literary Chinese is (mostly) one morpheme per
character and no reliable word segmenter exists for Hanja, so a character is the
honest unit.  Only CJK ideographs are kept; punctuation and Hangul split segments.
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

csv.field_size_limit(10**9)

# King number -> (Korean name, first year of reign).  Used for eras and as a year
# fallback when an article carries no CE date.
KINGS = {
    1: ("태조", 1392), 2: ("정종", 1398), 3: ("태종", 1400), 4: ("세종", 1418),
    5: ("문종", 1450), 6: ("단종", 1452), 7: ("세조", 1455), 8: ("예종", 1468),
    9: ("성종", 1469), 10: ("연산군", 1494), 11: ("중종", 1506), 12: ("인종", 1544),
    13: ("명종", 1545), 14: ("선조", 1567), 15: ("광해군", 1608), 16: ("인조", 1623),
    17: ("효종", 1649), 18: ("현종", 1659), 19: ("숙종", 1674), 20: ("경종", 1720),
    21: ("영조", 1724), 22: ("정조", 1776), 23: ("순조", 1800), 24: ("헌종", 1834),
    25: ("철종", 1849), 26: ("고종", 1863), 27: ("순종", 1907),
}
KING_BY_NAME = {v[0]: k for k, v in KINGS.items()}

# Historiographically motivated eras (boundaries are reign boundaries).
ERAS = [
    ("E1", "건국·수성", 1, 8),      # 1392-1468
    ("E2", "사림·훈구", 9, 13),     # 1469-1567
    ("E3", "붕당·왜란", 14, 15),    # 1567-1623
    ("E4", "호란·예송", 16, 18),    # 1623-1674
    ("E5", "환국·탕평", 19, 21),    # 1674-1776
    ("E6", "정조·세도", 22, 25),    # 1776-1863
]
ERA_NAMES = [e[0] for e in ERAS]


def era_of(king_no: int) -> str | None:
    for code, _, a, b in ERAS:
        if a <= king_no <= b:
            return code
    return None


CJK = re.compile(r"[\ue000㐀-䶿一-鿿豈-﫿\U00020000-\U0002ffff]+")
NOTE = re.compile(r"【[^】]*】")  # in-line original notes (原註), e.g. 【桓祖諱。】


def segments(text: str) -> list[str]:
    """Split a text into runs of CJK ideographs (punctuation/Hangul are boundaries)."""
    return CJK.findall(NOTE.sub("。", text))


# ------------------------------------------------------ toponym-aware tokeniser
PROVINCES = ["京畿", "忠淸", "慶尙", "全羅", "黃海", "江原", "平安", "咸鏡", "永安",
             "公淸", "淸洪", "洪忠", "公洪", "忠洪", "全光", "慶全"]
ADMIN_SUFFIX = set("州縣郡府鎭驛浦")
GENERIC = set("各諸一本其此該他列外某隣大小同每兩三數十百州縣郡府之於以爲"
              "入往于聞遣居復道赴至在從來移更置故而且卽當已令然及與自向到還出抵送發歸"
              "其等使禁政勳體內言報奪辱憲")


# Unambiguous surname characters (金 is left out on purpose: 後金 = the Later Jin).
SURNAMES = set("李朴鄭趙尹崔柳姜沈韓吳徐權閔兪蔡曺盧睦洪")
NAME_STOP = set("氏姓哥家等曰啓之也")
AFTER_NAME = set("曰啓等之爲以與及奏議言疏上請所卒死誅罷而亦則乃")
PERSON = "〈人〉"
PERSON_MARK = "\ue000"  # private-use char emitted by the XML loader for tagged names


class Tokenizer:
    """Character tokens, except that place names are fused into one token.

    Person names (surname + given name) are replaced by one placeholder token, so
    that given-name characters (彦, 吉, 恒...) do not masquerade as semantic change
    when the cast of officials changes.  A bigram is a place name if it is a province name or if it is *usually*
    followed by an administrative suffix (淸風+郡, 淸安+縣); "X州/X縣/X郡/X府"
    bigrams themselves are fused too.  Toponymic 淸 (忠淸道, 淸州) would otherwise
    drown the conceptual senses of 淸 (purity / office / the Qing state).
    """

    PLACE_SHARE = 0.3  # min share of a bigram's occurrences that open a 지명-tagged span

    def __init__(self, merges=(), mask_names=True):
        self.merges = set(merges)
        self.mask_names = mask_names

    @classmethod
    def fit(cls, docs, min_count=5, ratio=0.5):
        """Statistical toponym detection.  If the documents carry NIKH place tags
        (``places``, from the XML loader), a candidate bigram is additionally kept
        only if >= PLACE_SHARE of its occurrences open a 지명-tagged span.  On the
        full text the suffix rule alone fuses ~800 pairs, half of them junk
        (中樞+府, 判+義州, 前+濟州); the tagged share is bimodal (~0 vs ~1)."""
        bi, tri_suf, tagged = Counter(), Counter(), Counter()
        has_tags = False
        for d in docs:
            if "places" in d:
                has_tags = True
                for pl in d["places"]:
                    if len(pl) >= 2:
                        tagged[pl[:2]] += 1
            for s in segments(d["text"]):
                for i in range(len(s) - 1):
                    bi[s[i:i + 2]] += 1
                    if i + 2 < len(s) and s[i + 2] in ADMIN_SUFFIX:
                        tri_suf[s[i:i + 2]] += 1
        merges = set(PROVINCES)
        for b, n in bi.items():
            if n >= min_count and b[1] == "州" and b[0] not in GENERIC:
                merges.add(b)
            if n >= min_count and tri_suf[b] / n >= ratio and not (set(b) & (ADMIN_SUFFIX | GENERIC)):
                merges.add(b)
        if has_tags:
            merges = {b for b in merges
                      if b in PROVINCES or tagged[b] >= cls.PLACE_SHARE * bi[b]}
        return cls(merges)

    def __call__(self, text):
        """-> list of token lists, one per CJK segment."""
        out = []
        for s in segments(text):
            toks, i = [], 0
            while i < len(s):
                if s[i] == PERSON_MARK:
                    toks.append(PERSON)
                    i += 1
                    continue
                if (self.mask_names and s[i] in SURNAMES and i + 1 < len(s)
                        and s[i + 1] not in NAME_STOP and s[i:i + 2] not in self.merges):
                    # surname + 1- or 2-character given name -> one person token
                    two = i + 2 < len(s) and s[i + 2] not in AFTER_NAME
                    toks.append(PERSON)
                    i += 3 if two else 2
                    continue
                if s[i:i + 2] in self.merges:
                    toks.append(s[i:i + 2])
                    i += 2
                else:
                    toks.append(s[i])
                    i += 1
            out.append(toks)
        return out


# ---------------------------------------------------------------- snippet corpus
def load_snippets(hits_csv_gz: str | Path, articles_csv_gz: str | Path) -> list[dict]:
    """Keyword-context snippets -> one document per article (deduplicated)."""
    meta = {}
    with gzip.open(articles_csv_gz, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["is_main"] != "True" or not r["king_no"]:
                continue  # drop 수정/개수실록 duplicates and non-Sillok sources
            k = int(r["king_no"])
            if k > 25:
                continue  # Gojong/Sunjong are KOGL type 4: no text is used
            y = int(float(r["year_ce"])) if r["year_ce"] else None
            meta[r["article_id"]] = (k, y)
    per_article: dict[str, list[tuple[str, str]]] = {}
    with gzip.open(hits_csv_gz, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["article_id"] in meta and r["context"]:
                per_article.setdefault(r["article_id"], []).append((r["context"], r["pattern"]))
    docs = []
    for aid, ctxs in per_article.items():
        # drop exact duplicates and contexts contained in a longer context of the
        # same article; every kept context is one document tagged with its keyword
        uniq = sorted(set(ctxs), key=lambda cp: len(cp[0]), reverse=True)
        kept: list[tuple[str, str]] = []
        for c, pat in uniq:
            if not any(c in k for k, _ in kept):
                kept.append((c, pat))
        k, y = meta[aid]
        for j, (c, pat) in enumerate(kept):
            docs.append({"id": f"{aid}#{j}", "king_no": k, "king": KINGS[k][0], "year": y,
                         "pattern": pat, "text": c})
    docs.sort(key=lambda d: d["id"])
    return docs


# ----------------------------------------------------------- official NIKH XML
_LEVEL = re.compile(r"^level[1-6]$")
# 악보 = music notation (pitch names such as 黃淸 would pollute 淸); 교감주/번역주 = editorial
_SKIP_NOTES = {"교감주", "번역주", "악보"}
_PERSON_TAGS = {"이름", "인명"}
# text struck out of the 광해군일기 draft (중초본); kept as markup in the release
_SKIP_PROOF = {"광해군일기중초본_산삭", "광해군일기중초본_산삭내수정"}
# "(誤)〔正〕" = original reading + editorial correction -> keep the correction only
_CORRECTION = re.compile(r"\(([^()〔〕]*)\)〔([^〔〕]*)〕")

# File code (2nd_<code>_NNN.xml) -> king_no.  Verified against the 2026-12 release:
# article counts per code equal the Sillok-Metrics metadata (data/articles.csv.gz).
CODE_KING = {
    "waa": 1, "wba": 2, "wca": 3, "wda": 4, "wea": 5, "wfa": 6, "wga": 7, "wha": 8,
    "wia": 9, "wja": 10, "wka": 11, "wla": 12, "wma": 13, "wna": 14, "wnb": 14,
    "woa": 15, "wob": 15, "wpa": 16, "wqa": 17, "wra": 18, "wrb": 18, "wsa": 19,
    "wsb": 19, "wta": 20, "wtb": 20, "wua": 21, "wva": 22, "wwa": 23, "wxa": 24,
    "wya": 25, "wza": 26, "wzb": 27, "wzc": 27,
}
# Re-edited/duplicate editions, excluded by default exactly as in the snippet corpus
# (is_main == False): 선조수정, 광해군일기 중초본, 현종개수, 숙종보궐정오, 경종수정, 순종부록.
# Keeping them would duplicate whole reigns (중초본 ~ 정초본), which biases PPMI.
NON_MAIN = {"wnb", "woa", "wrb", "wsb", "wtb", "wzc"}


def _text_of(el: ET.Element) -> str:
    out = []

    def rec(e):
        if (e.tag == "postScript" or (e.tag == "annotation" and e.get("type") in _SKIP_NOTES)
                or (e.tag == "proofreading" and e.get("type") in _SKIP_PROOF)):
            if e.tail:
                out.append(e.tail)
            return
        if e.tag == "index" and e.get("type") in _PERSON_TAGS:
            out.append(PERSON_MARK)  # tagged person name -> one placeholder
            if e.tail:
                out.append(e.tail)
            return
        if e.text:
            out.append(e.text)
        for ch in e:
            rec(ch)
        if e.tail and e is not el:
            out.append(e.tail)

    rec(el)
    return _CORRECTION.sub(r"\2", re.sub(r"\s*\n\s*", "", "".join(out)))


def load_official_xml(xml_dir: str | Path, pattern: str = "2nd_*.xml",
                      main_only: bool = True) -> list[dict]:
    """Parse the full NIKH Sillok XML release (data.go.kr dataset 15053647).

    Article = biblioData[@type="T"]; CE year from the nearest dateOccured[@type="서기"];
    the historian's commentary (postScript, 史論), editorial/translation notes, music
    notation and the struck-out text of the 광해군일기 draft are excluded; "(誤)〔正〕"
    keeps the correction; tagged person names become one placeholder token; the
    지명-tagged spans are kept in ``places`` (used by ``Tokenizer.fit``).
    Kings come from the file code (exact; the year is kept for 20-year bins), and the
    re-edited editions in NON_MAIN are skipped unless ``main_only=False``."""
    docs = []
    for path in sorted(Path(xml_dir).glob(pattern)):
        code = path.name.split("_")[1]
        if main_only and code in NON_MAIN:
            continue
        raw = path.read_text(encoding="utf-8")
        raw = re.sub(r"&#(5[5-7]\d{3});", "�", raw)  # lone surrogate NCRs
        root = ET.fromstring(raw)

        def walk(node, year):
            bib = node.find("./front/biblioData")
            if bib is not None:
                for d in bib.findall("./date/dateOccured"):
                    if d.get("type") == "서기":
                        m = re.match(r"(\d{4})", (d.get("date") or d.text or ""))
                        if m:
                            year = int(m.group(1))
                if bib.get("type") == "T":
                    t = node.find("./text")
                    body = _text_of(t) if t is not None else ""
                    if body:
                        places = ["".join("".join(e.itertext()).split())
                                  for e in t.iter("index") if e.get("type") == "지명"]
                        docs.append({"id": node.get("id", ""), "code": code,
                                     "year": year, "text": body, "places": places})
            for ch in node:
                if _LEVEL.match(ch.tag):
                    walk(ch, year)

        walk(root, None)
    for d in docs:
        k = CODE_KING.get(d["code"])
        d["king_no"] = k
        d["king"] = KINGS[k][0] if k else ""
    # Gojong/Sunjong (king_no > 25) are KOGL type 4: never use their text.
    return [d for d in docs if d["king_no"] and d["king_no"] <= 25]


# ------------------------------------------------------- sampling-frame weights
def frame_weights(docs, period_key, stratum_key="pattern", clip=(0.2, 5.0)):
    """Importance weights that give every period the same stratum mix.

    The snippet corpus is a keyword-driven sample: 'slaves' contexts are 33% of
    1392-1468 but 4% of 1776-1863.  Without correction, every word looks as if it
    changed simply because the genre of the sample changed.  w = pi(stratum) /
    pi(stratum | period), measured in characters, clipped for variance control.
    Documents without a stratum (full XML) get weight 1."""
    tot, per = Counter(), {}
    for d in docs:
        s_, p = d.get(stratum_key), period_key(d)
        if s_ is None or p is None:
            continue
        n = len(d["text"])
        tot[s_] += n
        per.setdefault(p, Counter())[s_] += n
    T = sum(tot.values()) or 1
    for d in docs:
        s_, p = d.get(stratum_key), period_key(d)
        if s_ is None or p is None:
            d["w"] = 1.0
            continue
        P = per[p]
        w = (tot[s_] / T) / (P[s_] / sum(P.values()))
        d["w"] = float(min(max(w, clip[0]), clip[1]))
    return docs


# ------------------------------------------------------------------- utilities
def save_jsonl(docs: list[dict], path: str | Path) -> None:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "wt", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[dict]:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def corpus_stats(docs: list[dict]) -> dict:
    by_era = Counter()
    chars = Counter()
    for d in docs:
        e = era_of(d["king_no"])
        by_era[e] += 1
        chars[e] += sum(len(s) for s in segments(d["text"]))
    return {"docs": dict(by_era), "chars": dict(chars),
            "total_docs": len(docs), "total_chars": sum(chars.values())}
