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
                self.kiwi.add_user_word(w, "NNP")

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
