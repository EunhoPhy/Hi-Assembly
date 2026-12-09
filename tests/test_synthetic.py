"""Tests for src/core/synthetic.py on a small generated corpus.  python -m pytest tests -q

Toy corpus: 400 words in 20 topic clusters; every document draws its tokens from one cluster, so a
word's contexts are its cluster. Relabelling donor occurrences from another cluster as the target
moves the target's group-B contexts: a planted split the methods should find.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from core.embed import PAD  # noqa: E402
from core.synthetic import group_counts, inject_ids, synthetic_trial, thin_ids  # noqa: E402

V, K, DOC_LEN = 400, 20, 30


def make_group(n_docs, seed):
    rng = np.random.default_rng(seed)
    per = V // K
    zipf = 1.0 / np.arange(1, per + 1) ** 0.8
    zipf /= zipf.sum()
    docs = []
    for _ in range(n_docs):
        c = rng.integers(K)
        toks = c * per + rng.choice(per, DOC_LEN, p=zipf)
        docs.append({"ids": np.r_[toks, [-1] * PAD].astype(np.int32)})
    return docs


@pytest.fixture(scope="module")
def corpus():
    itos = [f"w{i}" for i in range(V)]
    stoi = {w: i for i, w in enumerate(itos)}
    groups = {"A": make_group(3000, 1), "B": make_group(3000, 2)}
    return groups, stoi, itos


def test_inject_keeps_target_frequency_and_input(corpus):
    groups, stoi, itos = corpus
    before = [d["ids"].copy() for d in groups["B"]]
    c0 = group_counts(groups["B"], V)
    # w20 heads cluster 1, so it has enough occurrences to donate (a too-rare donor is skipped)
    out = inject_ids(groups["B"], [("w0", "w20")], 0.3, np.random.default_rng(0), stoi)
    c1 = group_counts(out, V)
    assert c1[0] == c0[0]                                  # target frequency unchanged
    assert c1[20] == c0[20] - int(round(0.3 * c0[0]))      # donor lost what the target gained
    assert all(np.array_equal(a, d["ids"]) for a, d in zip(before, groups["B"]))  # input untouched


def test_thin_changes_only_frequency(corpus):
    groups, stoi, itos = corpus
    c0 = group_counts(groups["B"], V)
    c1 = group_counts(thin_ids(groups["B"], ["w3"], 0.5, np.random.default_rng(0), stoi), V)
    assert c1[3] == c0[3] - int(round(0.5 * c0[3]))
    assert np.array_equal(np.delete(c1, 3), np.delete(c0, 3))


def test_trial_separates_positive_and_controls(corpus):
    groups, stoi, itos = corpus
    r = synthetic_trial(groups, "A", "B", stoi, itos, p=0.5, seed=0, n_pos=20, n_neg=20, n_freq=20,
                        band=(50, 100000), dim=30, ln_min=10)
    assert r["n"] == {"pos": 20, "neg": 20, "freq": 20}
    auc, auc_f = r["auc"], r["auc_freq"]
    # Some random donors come from the target's own cluster (no real change), so AUC < 1 is expected;
    # observed 0.83–0.99 over seeds and p in {0.35, 0.5}.
    for m in ("tr", "procrustes", "ppmi_raw"):
        assert auc[m] > 0.75, (m, auc[m])          # finds the planted split
        assert auc_f[m] > 0.75, (m, auc_f[m])      # not fooled by a pure frequency shift
    assert auc["freq"] < 0.75                        # B1: target frequency was kept
    assert auc_f["freq"] < 0.25                      # B1 ranks frequency-only words as "split"
    assert auc["fightin"] < 0.75 and auc_f["fightin"] < 0.25   # B4 is a frequency measure too
    assert 0.2 < auc["random"] < 0.8


def test_trial_is_deterministic(corpus):
    groups, stoi, itos = corpus
    kw = dict(p=0.35, seed=3, n_pos=10, n_neg=10, n_freq=10, band=(50, 100000), dim=20,
              methods=("freq", "tr"))
    assert synthetic_trial(groups, "A", "B", stoi, itos, **kw) == synthetic_trial(groups, "A", "B", stoi, itos, **kw)


def test_matches_archive_injection(corpus):
    """The port must make the same edit as archive/sillok_v0 for the same rng state."""
    sys.path.insert(0, str(ROOT / "archive" / "sillok_v0" / "src"))
    exp = pytest.importorskip("experiments")
    groups, stoi, itos = corpus
    pairs = [("w0", "w25"), ("w40", "w61"), ("w100", "w141")]
    a = exp._inject_ids(groups["B"], pairs, 0.4, np.random.default_rng(7), stoi)
    b = inject_ids(groups["B"], pairs, 0.4, np.random.default_rng(7), stoi)
    assert all(np.array_equal(x["ids"], y["ids"]) for x, y in zip(a, b))


def test_fightin_words_formula():
    from core.baselines import fightin_words_scores
    ca = np.array([100, 100, 10, 0, 500])
    assert np.allclose(fightin_words_scores(ca, ca), 0)                       # same use → 0
    cb = np.array([100, 300, 10, 0, 500])
    s = fightin_words_scores(ca, cb)
    assert np.allclose(s, fightin_words_scores(cb, ca))                       # symmetric
    assert s[1] > s[0] and s[1] > s[2] and s[3] == 0   # the shifted word beats the unshifted ones (word 4 also
    # moves: its share drops when the total grows, and with 500 occurrences that is significant too)
    # z penalises rare words: same 3× ratio on 10 vs 1000 occurrences
    r = fightin_words_scores(np.array([10, 1000, 5000]), np.array([30, 3000, 5000]))
    assert r[1] > r[0]
