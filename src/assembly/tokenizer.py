"""Tokenizer for masked Assembly speeches: Kiwi morphological analysis, content morphemes only.

Chosen by scripts/p2_prep/compare_tokenizers.py (docs/TOKENIZER.md): against whitespace eojeol,
eojeol + particle stripping and soynlp, Kiwi recovers concept words as tokens (공정한 / 공정성을 → 공정)
and keeps institution names apart from the concepts. Short forms (복지부, 공정위, 안보실) are single tokens in
Kiwi already; full names (보건복지부, 공정거래위원회, 서울시장) are split unless they are user words, so
data/tokenizer_userdict.txt (scripts/p2_prep/build_userdict.py) adds them as NNP.

Rules
  * text is split on the mask tokens 〈정당〉/〈여야〉 (src/assembly/masking.py) first; they pass through unchanged
  * kept: NNG NNP NR XR SL SH MAG, and VV/VA as 어간+다 (공정하다 is 공정 + 하다; 좋다, 되다 ...)
  * a prefix (XPN) is glued to the following noun: 비정규직, 반부패, 탈원전 stay themselves. Without this the
    prefix is dropped and the meaning flips (비정규직 → 정규직)
  * dropped: particles, endings, suffixes (공정성 → 공정, 보편적 → 보편), punctuation, bound nouns (NNB), pronouns
Deterministic for a fixed kiwipiepy + model version (pinned in requirements.txt; KIWI_VERSION checks it).
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

KIWI_VERSION = "0.25.1"
MASK_RE = re.compile(r"(〈정당〉|〈여야〉)")
SENT_RE = re.compile(r"(?<=[.?!…])\s+|\n+")
CONTENT = {"NNG", "NNP", "NR", "XR", "SL", "SH", "MAG", "VV", "VA"}
NOUNS = {"NNG", "NNP", "XR"}
# User-word score. With the default 0, Kiwi still splits a full name when an honorific follows the next word:
# "보건복지부 장관님" → 보건/복지/부 (but "보건복지부 장관" → 보건복지부). 5 fixes this without merging spaced text
# ("보건 복지 정책" stays three words); tests/test_tokenizer.py checks both.
USER_SCORE = 5.0
USERDICT = Path(__file__).resolve().parents[2] / "data" / "tokenizer_userdict.txt"


class Tokenizer:
    def __init__(self, num_workers: int = 0, userdict: Path | None = USERDICT):
        import kiwipiepy
        from kiwipiepy import Kiwi
        if kiwipiepy.__version__ != KIWI_VERSION:
            warnings.warn(f"kiwipiepy {kiwipiepy.__version__} != {KIWI_VERSION}: tokens may differ from the reports")
        self.kiwi = Kiwi(num_workers=num_workers)
        self.user_words = []
        if userdict is not None:
            self.user_words = [ln.strip() for ln in userdict.read_text(encoding="utf-8").splitlines()
                               if ln.strip() and not ln.startswith("#")]
            for w in self.user_words:
                self.kiwi.add_user_word(w, "NNP", USER_SCORE)

    def _morphs(self, tokens):
        out, prefix = [], ""
        for t in tokens:
            tag = t.tag.split("-")[0]
            if tag == "XPN":
                prefix += t.form
                continue
            if tag in CONTENT:
                form = t.form + "다" if tag in ("VV", "VA") else t.form
                out.append(prefix + form if prefix and tag in NOUNS else form)
            prefix = ""
        return out

    def spans(self, text: str, next_tag: bool = False) -> list[tuple]:
        """Same tokens as ``__call__``, as (token, tag, start, end) with character offsets into ``text``.
        A prefix-glued noun spans prefix + noun; a mask has tag "MASK"; VV/VA span the stem only.
        With ``next_tag`` a fifth field gives the tag of the next Kiwi morpheme of any kind ("END" at the end):
        src/assembly/text_inject.py uses it to tell a free-standing noun (복지가) from one inside a derived
        verb or compound (개발하면, 개발목적)."""
        out, off = [], 0
        for part in MASK_RE.split(text):
            if part and MASK_RE.fullmatch(part):
                out.append((part, "MASK", off, off + len(part)) + (("END",) if next_tag else ()))
            elif part:
                pstart = None
                toks = self.kiwi.tokenize(part)
                for j, t in enumerate(toks):
                    tag = t.tag.split("-")[0]
                    if tag == "XPN":
                        pstart = t.start if pstart is None else pstart
                        continue
                    if tag in CONTENT:
                        glued = pstart is not None and tag in NOUNS
                        s = off + (pstart if glued else t.start)
                        form = t.form + "다" if tag in ("VV", "VA") else t.form
                        if glued:
                            form = text[s:off + t.start] + t.form
                        item = (form, tag, s, off + t.start + t.len)
                        if next_tag:
                            item += (toks[j + 1].tag.split("-")[0] if j + 1 < len(toks) else "END",)
                        out.append(item)
                    pstart = None
            off += len(part)
        return out

    def __call__(self, text: str) -> list[str]:
        out = []
        for part in MASK_RE.split(text):
            if not part:
                continue
            if MASK_RE.fullmatch(part):
                out.append(part)
            else:
                out.extend(self._morphs(self.kiwi.tokenize(part)))
        return out

    def segments(self, text: str) -> list[list[str]]:
        """Token lists per sentence, for co-occurrence windows that stop at sentence borders
        (src/core/embed.py pads between segments; ``tokenize_to_ids(docs, tok.segments)``)."""
        return [t for t in (self(p) for p in SENT_RE.split(text)) if t]
