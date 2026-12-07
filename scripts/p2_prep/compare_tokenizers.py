"""Phase 2: choose a tokenizer for the Assembly minutes (concept words must survive as tokens).

Candidates
  A eojeol        whitespace split, punctuation stripped
  B eojeol-josa   A + strip common particles/endings by rule (공정한 → 공정한, 공정성을 → 공정성)
  C kiwi-content  src/assembly/tokenizer.py: Kiwi, content morphemes only, verbs as 어간+다, prefixes glued
                  to their noun (비정규직 stays 비정규직) — the chosen tokenizer
  D kiwi-all      Kiwi, every morpheme (function morphemes included)
  E soynlp-L      unsupervised L-tokenizer (cohesion scores learned on the sample)

Every candidate sees masked text (src/assembly/masking.py) and must keep 〈정당〉/〈여야〉 as one token:
the text is split on the mask tokens first and they are re-inserted unchanged.

Measures, on a seeded random sample of member-role speeches (src/assembly/parties.is_member_speech):
  speed (chars/s, one process) and projected time for the full corpus; vocabulary size; concept recall
  = (# tokens equal to the concept) / (# string occurrences of the concept in the masked text);
  recall_free uses as denominator only the occurrences outside the institution names of
  data/tokenizer_userdict.txt (보건복지부, 공정거래위원회, 서울시장 ...): a concept token made from inside such a
  name is a leak, not a hit, so recall_free > 1 means leaked tokens;
  concept spread = number of distinct token types that contain the concept string; mask preservation;
  determinism (two runs identical).

Usage: python scripts/p2_prep/compare_tokenizers.py [--n 20000] [--speeches data/speeches.jsonl.gz]
Writes results/tokenizers.json and prints a table (docs/TOKENIZER.md is written from it by hand).
"""
import argparse, gzip, json, pathlib, random, re, sys, time
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from assembly.masking import mask  # noqa: E402
from assembly.parties import is_member_speech  # noqa: E402
from assembly.tokenizer import USERDICT, Tokenizer  # noqa: E402

# concept list as in docs/DATA_SOURCES.md (정의 dropped; 평등·법치·분배 kept here only to see their counts)
CONCEPTS = ["국민", "복지", "시장", "규제", "안보", "혁신", "공정", "평화", "자유", "성장", "민주", "개혁", "민생",
            "평등", "법치", "분배"]
MASK_RE = re.compile(r"(〈정당〉|〈여야〉)")
PUNCT = re.compile(r"[^\w〈〉]+")

JOSA = sorted("""은 는 이 가 을 를 의 에 에서 에게 께 한테 으로 로 으로서 로서 으로써 로써 과 와 도 만 까지 부터 마저 조차
 이나 나 이라도 라도 이든 든 처럼 같이 보다 이라는 라는 이라고 라고 이며 며 이고 고 에는 에서는 으로는 로는 과는 와는 에도 에서도
 이란 란 이요 요 입니다 이다 다""".split(), key=len, reverse=True)
JOSA_RE = re.compile("(?:" + "|".join(JOSA) + ")$")
INST_WORDS = [ln.strip() for ln in USERDICT.read_text(encoding="utf-8").splitlines() if ln.strip() and ln[0] != "#"]
INST_RE = re.compile("|".join(map(re.escape, sorted(INST_WORDS, key=len, reverse=True))))


def segments(text):
    """Split masked text into (is_mask, piece)."""
    for part in MASK_RE.split(text):
        if part:
            yield (MASK_RE.fullmatch(part) is not None), part


def tok_eojeol(text, strip_josa=False):
    out = []
    for is_mask, part in segments(text):
        if is_mask:
            out.append(part)
            continue
        for w in PUNCT.sub(" ", part).split():
            if strip_josa and len(w) > 1:
                w2 = JOSA_RE.sub("", w)
                w = w2 if w2 else w
            out.append(w)
    return out


class KiwiTok:
    CONTENT = {"NNG", "NNP", "XR", "SL", "SH", "VV", "VA", "MAG", "NR"}

    def __init__(self, content_only):
        from kiwipiepy import Kiwi
        self.kiwi = Kiwi(num_workers=1)
        self.content_only = content_only

    def __call__(self, text):
        out = []
        for is_mask, part in segments(text):
            if is_mask:
                out.append(part)
                continue
            for t in self.kiwi.tokenize(part):
                tag = t.tag.split("-")[0]
                if self.content_only:
                    if tag not in self.CONTENT:
                        continue
                    out.append(t.form + "다" if tag in ("VV", "VA") else t.form)
                elif tag not in ("SF", "SP", "SS", "SE", "SO", "SW"):
                    out.append(t.form)
        return out


class SoyTok:
    def __init__(self, texts):
        from soynlp.word import WordExtractor
        from soynlp.tokenizer import LTokenizer
        we = WordExtractor(min_frequency=20)
        we.train([PUNCT.sub(" ", MASK_RE.sub(" ", t)) for t in texts])
        scores = {w: s.cohesion_forward for w, s in we.extract().items()}
        self.lt = LTokenizer(scores=scores)

    def __call__(self, text):
        out = []
        for is_mask, part in segments(text):
            if is_mask:
                out.append(part)
            else:
                out.extend(self.lt.tokenize(PUNCT.sub(" ", part)))
        return out


def load(path, n, seed=0):
    recs = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            if is_member_speech(s) and s["text"]:
                recs.append(s)
    total_chars = sum(len(s["text"]) for s in recs)
    rng = random.Random(seed)
    sample = rng.sample(recs, min(n, len(recs)))
    return [mask(s["text"], s["date"]) for s in sample], len(recs), total_chars


def evaluate(name, tok, texts):
    t0 = time.perf_counter()
    toks = [tok(t) for t in texts]
    dt = time.perf_counter() - t0
    again = [tok(t) for t in texts[:500]]
    flat = Counter(w for ts in toks for w in ts)
    chars = sum(len(t) for t in texts)
    string_n = {c: sum(t.count(c) for t in texts) for c in CONCEPTS}
    free = [INST_RE.sub(" ", t) for t in texts]
    free_n = {c: sum(t.count(c) for t in free) for c in CONCEPTS}
    mask_in = sum(t.count("〈정당〉") + t.count("〈여야〉") for t in texts)
    mask_out = flat["〈정당〉"] + flat["〈여야〉"]
    res = {
        "chars_per_s": round(chars / dt),
        "tokens": sum(flat.values()), "types": len(flat), "types_ge20": sum(1 for v in flat.values() if v >= 20),
        "deterministic": again == toks[:500],
        "mask_preserved": round(mask_out / mask_in, 4) if mask_in else None,
        "concept": {c: {"string": string_n[c], "token": flat[c],
                        "recall": round(flat[c] / string_n[c], 3) if string_n[c] else None,
                        "string_free": free_n[c],
                        "recall_free": round(flat[c] / free_n[c], 3) if free_n[c] else None,
                        "spread": sum(1 for w in flat if c in w and w not in ("〈정당〉", "〈여야〉")),
                        "top_types": [w for w, _ in Counter({w: v for w, v in flat.items() if c in w}).most_common(6)]}
                    for c in CONCEPTS},
    }
    return res, toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--speeches", default=str(ROOT / "data" / "speeches.jsonl.gz"))
    a = ap.parse_args()
    texts, n_member, member_chars = load(a.speeches, a.n)
    print(f"sample {len(texts)} of {n_member} member-role speeches ({member_chars/1e6:.1f}M chars in file)")
    cands = {
        "A eojeol": lambda t: tok_eojeol(t),
        "B eojeol-josa": lambda t: tok_eojeol(t, strip_josa=True),
        "C kiwi-content": Tokenizer(num_workers=1),
        "D kiwi-all": KiwiTok(False),
        "E soynlp-L": SoyTok(texts),
    }
    results, examples = {}, {}
    ex_idx = [i for i, t in enumerate(texts) if any(c in t for c in ("공정", "자유민주", "〈정당〉"))][:3]
    # prefix probe: words whose meaning flips if the prefix is dropped
    probes = ["비정규직", "반부패", "탈원전", "비핵화", "무상급식"]
    for name, tok in cands.items():
        res, toks = evaluate(name, tok, texts)
        results[name] = res
        examples[name] = [" | ".join(toks[i][:40]) for i in ex_idx]
        flat = Counter(w for ts in toks for w in ts)
        res["prefix_probe"] = {w: [sum(t.count(w) for t in texts), flat[w]] for w in probes}
        print(f"{name:15s} {res['chars_per_s']:>9,} chars/s  types {res['types']:>7,} (≥20: {res['types_ge20']:>6,})"
              f"  mask {res['mask_preserved']}  det {res['deterministic']}")
    out = {"n_sample": len(texts), "n_member_speeches_in_file": n_member, "member_chars_in_file": member_chars,
           "concepts": CONCEPTS, "results": results, "examples": {"texts": [texts[i][:300] for i in ex_idx],
                                                               "tokens": examples}}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "tokenizers.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nconcept recall (token == concept / string occurrences)")
    print("concept  string  " + "  ".join(f"{k.split()[0]:>6s}" for k in results))
    for c in CONCEPTS:
        print(f"{c:6s} {results['A eojeol']['concept'][c]['string']:>7}  " +
              "  ".join(f"{(r['concept'][c]['recall'] or 0):6.2f}" for r in results.values()))
    print("\nconcept recall outside institution names (>1 = tokens leaked from institution names)")
    print("concept  string  " + "  ".join(f"{k.split()[0]:>6s}" for k in results))
    for c in CONCEPTS:
        print(f"{c:6s} {results['A eojeol']['concept'][c]['string_free']:>7}  " +
              "  ".join(f"{(r['concept'][c]['recall_free'] or 0):6.2f}" for r in results.values()))
    print("\nprefix words: string count / token count")
    for w in probes:
        print(f"{w:6s} " + "  ".join(f"{r['prefix_probe'][w][0]:>4}/{r['prefix_probe'][w][1]:<4}" for r in results.values()))
    print("\nconcept spread (distinct token types containing the concept)")
    for c in CONCEPTS:
        print(f"{c:6s} " + "  ".join(f"{r['concept'][c]['spread']:6d}" for r in results.values()))


if __name__ == "__main__":
    main()
