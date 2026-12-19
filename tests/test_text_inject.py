"""src/assembly/text_inject.py (text-level injection for the LM benchmark).  python -m pytest tests -q

Toy corpus: Korean sentences built from templates, each noun followed by the particle its final consonant
needs, so the input itself passes the particle rules. Checks: final-consonant classes and particle rules,
tokenizer spans == tokenizer tokens, realised counts after re-tokenising == the report's expected counts
(target frequency unchanged, as in core.synthetic.inject_ids), R2 recovery 100 % with no particle mismatch,
C3 document removal, determinism, and that untouched documents are passed through as they are.
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
pytest.importorskip("kiwipiepy")
from assembly.text_inject import check_r2, final_class, inject_text, particle_ok, sentence_spans  # noqa: E402
from assembly.tokenizer import Tokenizer  # noqa: E402

NOUNS = ["복지", "의료", "규제", "노동", "환경", "안보", "교육", "경제", "예산", "정책", "주거", "보육"]


@pytest.fixture(scope="module")
def T():
    return Tokenizer(num_workers=1)


def subj(w):
    return w + ("가" if final_class(w) == "none" else "이")


def obj(w):
    return w + ("를" if final_class(w) == "none" else "을")


def means(w):
    return w + ("로" if final_class(w) in ("none", "rieul") else "으로")


TEMPLATES = [lambda a, b: f"{subj(a)} 중요합니다.", lambda a, b: f"{obj(a)} 강화해야 합니다.",
             lambda a, b: f"{means(a)} 해결하겠습니다?", lambda a, b: f"{subj(a)} {obj(b)} 살립니다!",
             lambda a, b: f"{a}{'와' if final_class(a) == 'none' else '과'} 관련해서 {obj(b)} 묻겠습니다."]


def make_docs(n=240, seed=0):
    rng = np.random.default_rng(seed)
    docs = []
    for k in range(n):
        sents = []
        for _ in range(rng.integers(2, 6)):
            a, b = rng.choice(NOUNS, 2, replace=False)
            sents.append(TEMPLATES[rng.integers(len(TEMPLATES))](a, b))
        docs.append({"text": " ".join(sents), "stratum": ["복지", "환노", "국방"][k % 3], "id": k})
    return docs


def counts(docs, T, words):
    c = Counter()
    for d in docs:
        for f, tag, _, _ in T.spans(d["text"]):
            if tag == "NNG" and f in words:
                c[f] += 1
    return c


def test_final_class():
    assert final_class("복지") == "none" and final_class("노동") == "other" and final_class("물") == "rieul"
    assert final_class("AI") is None and final_class("") is None


@pytest.mark.parametrize("noun, rest, ok", [
    ("복지", "가 중요", True), ("복지", "이 중요", False), ("정책", "이 중요", True), ("정책", "가 중요", False),
    ("복지", "를 ", True), ("정책", "를 ", False), ("복지", "로 가", True), ("정책", "으로 가", True),
    ("정책", "로 가", False), ("물", "로 가", True), ("물", "으로 가", False), ("복지", "이다", None),
    ("복지", " 정책", None), ("정책", "과 ", True), ("복지", "과 ", False),
])
def test_particle_rules(noun, rest, ok):
    assert particle_ok(noun, rest) is ok


def test_spans_match_tokens(T):
    for text in ["〈정당〉은 복지가 중요합니다. 비정규직 문제와 공정성을 말씀드렸습니다!",
                 "보건복지부 장관님, 노동으로 가겠습니다\n자유는 소중합니다"]:
        sp = T.spans(text)
        assert [f for f, *_ in sp] == T(text)
        for f, tag, s, e in sp:
            if tag in ("NNG", "NNP", "MASK"):
                assert text[s:e] == f


def test_sentence_spans_match_segments(T):
    text = "공정이 중요합니다. 복지도 중요합니다!\n자유도 그렇습니다"
    assert [T(text[a:b]) for a, b in sentence_spans(text)] == T.segments(text)


@pytest.fixture(scope="module")
def injected(T):
    docs = make_docs()
    pairs = [("복지", "의료"), ("노동", "환경")]
    out, rep = inject_text(docs, T, pairs=pairs, thin=["안보"], topic=["교육"], p=0.3,
                           rng=np.random.default_rng(7))
    return docs, out, rep, pairs


def test_realised_counts(T, injected):
    docs, out, rep, pairs = injected
    after = counts(out, T, set(NOUNS))
    for it in rep["items"]:
        if it["kind"] == "positive":
            assert not it["skipped"]
            assert after[it["word"]] == it["expect_after"]
            assert it["expect_after"] == it["n_before"] - (it["n_lost"] - it["n_lost_own"])  # only background loss
            assert it["n_rewritten"] == it["n_lost_own"] >= round(0.3 * it["n_before"]) and it["p_real"] < 0.45
            assert after[it["donor"]] == it["donor_expect_after"]
        elif it["kind"] == "thin":
            assert after[it["word"]] == it["expect_after"] < it["n_before"]


def test_r2(T, injected):
    _, out, rep, _ = injected
    r2 = check_r2(out, rep, T)
    assert r2["n"] == rep["rewritten_tokens"] > 0
    assert r2["recovery_rate"] == 1.0, r2["failures"][:3]
    assert r2["particle_checked"] > 0 and r2["particle_mismatch"] == 0


def test_topic_removal(injected):
    docs, out, rep, _ = injected
    it = next(i for i in rep["items"] if i["kind"] == "topic")
    assert it["docs_removed"] == round(0.3 * it["stratum_docs"]) == rep["removed_docs"]
    kept = Counter(d["stratum"] for d in out)
    assert kept[it["stratum"]] == it["stratum_docs"] - it["docs_removed"]


def test_untouched_docs_pass_through(injected):
    docs, out, rep, _ = injected
    edited = [d for d in out if d.get("edited")]
    assert 0 < len(edited) < len(out)
    ids = {d["id"] for d in docs}
    for d in out:
        if not d.get("edited"):
            assert d is docs[d["id"]]
    assert {d["id"] for d in out} <= ids
    assert all("  " not in d["text"] for d in edited)


def test_deterministic(T):
    docs = make_docs(80, seed=3)
    runs = [inject_text(docs, T, pairs=[("복지", "의료")], thin=["안보"], p=0.3, rng=np.random.default_rng(1))
            for _ in range(2)]
    assert [d["text"] for d in runs[0][0]] == [d["text"] for d in runs[1][0]]


def test_pair_classes_must_match(T):
    with pytest.raises(ValueError):
        inject_text(make_docs(5), T, pairs=[("복지", "노동")])
    with pytest.raises(ValueError):
        inject_text(make_docs(5), T, pairs=[("복지", "의료")], thin=["복지"])


def test_collateral_random_thinning_passes_and_flags_outlier():
    from assembly.text_inject import collateral
    rng = np.random.default_rng(0)
    nb = {f"w{i}": int(n) for i, n in enumerate(rng.integers(50, 2000, 500))}
    na = {w: int(rng.binomial(n, 0.97)) for w, n in nb.items()}       # 3 % random thinning
    r = collateral(nb, na, item_words=set())
    assert r["pass"] and r["flagged_share"] <= 0.02 and abs(r["q"] - 0.03) < 0.005
    na["w0"] = nb["w0"] // 2                                           # one word loses half
    r = collateral(nb, na, item_words=set())
    assert "w0" in [w for w, *_ in r["flagged_top"]]
    assert collateral(nb, na, item_words={"w0"})["flagged"] < r["flagged"]   # items are excluded


def test_per_item_p_and_parse_hook_match_scalar(T):
    """p given per word (all equal) and a custom parser give the same corpus as the scalar/serial call."""
    from assembly.text_inject import parse_serial
    docs = make_docs(80, seed=5)
    kw = dict(pairs=[("복지", "의료")], thin=["안보"])
    a, _ = inject_text(docs, T, p=0.3, rng=np.random.default_rng(2), **kw)
    calls = []

    def parse(items, words):
        calls.append(len(items))
        return parse_serial(items[::-1], words, T)       # order of the parser's output must not matter
    b, rep = inject_text(docs, T, p={"복지": 0.3, "안보": 0.3}, rng=np.random.default_rng(2), parse=parse, **kw)
    assert calls and [d["text"] for d in a] == [d["text"] for d in b]
    assert {it["p"] for it in rep["items"] if "p" in it} == {0.3}


def test_stratum_removal(T):
    docs = make_docs(90, seed=6)
    out, rep = inject_text(docs, T, strata={"국방": 0.5, "복지": 0.2}, rng=np.random.default_rng(0))
    kept = Counter(d["stratum"] for d in out)
    assert kept["국방"] == 30 - 15 and kept["복지"] == 30 - 6 and kept["환노"] == 30
    assert rep["removed_docs"] == 21


def test_resample_c4(T):
    """C4: realised count back to n_before minus background loss; copies are verbatim input sentences in which the
    word stands alone; sources are reused only when a word lost more than it has; other items still check out."""
    docs = make_docs(240, seed=8)
    out, rep = inject_text(docs, T, pairs=[("복지", "의료")], thin=["안보"], resample=["경제", "정책"],
                           p={"복지": 0.3, "안보": 0.3, "경제": 0.3, "정책": 0.6}, rng=np.random.default_rng(3),
                           resample_rng=np.random.default_rng(9))
    after = counts(out, T, set(NOUNS))
    c4 = [it for it in rep["items"] if it["kind"] == "resample"]
    assert len(c4) == 2
    for it in c4:
        assert not it["skipped"] and it["n_inserted"] == it["n_lost_own"] >= round(it["p"] * it["n_before"])
        assert after[it["word"]] == it["expect_after"] == it["n_before"] - (it["n_lost"] - it["n_lost_own"])
    assert {it["word"]: it["max_reuse"] for it in c4}["경제"] == 1
    for it in rep["items"]:
        if it["kind"] == "positive":
            assert after[it["word"]] == it["expect_after"] and after[it["donor"]] == it["donor_expect_after"]
        elif it["kind"] == "thin":
            assert after[it["word"]] == it["expect_after"]
    src = {tuple(s) for d in docs for s in T.segments(d["text"])}
    for d in out:
        for s in T.segments(d["text"]):
            assert tuple(s) in src or "복지" in s     # new sentences are input copies or donor rewrites
