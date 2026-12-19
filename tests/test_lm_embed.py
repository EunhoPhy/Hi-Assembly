"""src/assembly/lm_embed.py (L1 occurrence embeddings and scores).  python -m pytest tests -q

Without torch/transformers (main environment) only the pure-numpy parts run; the end-to-end smoke test with a
tiny randomly initialised RoBERTa runs in the `lm` environment (docs/LM_COMPARISON.md §5, tests 3–5).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from assembly.lm_embed import apd, occurrence_index, prt, split_half, subword_window  # noqa: E402


def test_occurrence_index():
    ids = np.array([5, 1, 5, -1, 5, 2, 5, 5])
    offsets = np.array([0, 4, 6, 8])                   # docs [0,4) [4,6) [6,8)
    doc, k = occurrence_index(ids, offsets, 5)
    assert doc.tolist() == [0, 0, 1, 2, 2] and k.tolist() == [0, 1, 0, 0, 1]


def test_subword_window_alignment_with_fake_offsets():
    """Test 3 of §5: character span → overlapping subwords, with a fake tokenizer (2-char pieces)."""
    text = "가나다라마바사아자차카타파하" * 20
    offs = [(i, i + 2) for i in range(0, len(text), 2)]
    lo, hi, idx = subword_window(offs, (101, 104), max_len=32)
    assert hi - lo <= 30 and [offs[lo + i] for i in idx] == [(100, 102), (102, 104)]
    lo, hi, idx = subword_window(offs, (0, 2), max_len=32)          # at the start
    assert lo == 0 and idx == [0]
    lo, hi, idx = subword_window(offs, (len(text) - 2, len(text)), max_len=32)   # at the end
    assert hi == len(offs) and offs[lo + idx[0]] == (len(text) - 2, len(text))


def test_identical_camps_score_zero():
    """Test 4 of §5: the same occurrences in both camps → PRT = 0; APD equals the within-camp spread."""
    x = np.random.default_rng(0).normal(size=(50, 16))
    assert abs(prt(x, x)) < 1e-12
    assert apd(x, x) == pytest.approx(apd(x, x[::-1]))


def test_scores_grow_with_planted_shift():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(200, 16)) + 3 * np.eye(16)[0]
    b0 = rng.normal(size=(200, 16)) + 3 * np.eye(16)[0]
    b1 = b0.copy()
    b1[:60] = rng.normal(size=(60, 16)) + 3 * np.eye(16)[1]          # 30 % of B uses another sense
    assert prt(a, b1) > prt(a, b0) and apd(a, b1) > apd(a, b0)
    h1, h2 = split_half(a, b1, prt, np.random.default_rng(0))
    assert h1 > prt(a, b0) and h2 > prt(a, b0)


def test_end_to_end_tiny_random_model():
    """Test 5 of §5: full extraction with a tiny random RoBERTa and a char-level fast tokenizer (no download)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, RobertaConfig, RobertaForMaskedLM
    from assembly.lm_embed import embed_occurrences
    chars = sorted(set("복지가 중요합니다 정책을 강화해야 합니다 예산"))
    vocab = {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "[MASK]": 4, **{c: i + 5 for i, c in enumerate(chars)}}
    core = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    core.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok = PreTrainedTokenizerFast(tokenizer_object=core, pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]",
                                  unk_token="[UNK]", mask_token="[MASK]")
    torch.manual_seed(0)
    model = RobertaForMaskedLM(RobertaConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=4,
                                             num_attention_heads=2, intermediate_size=64, max_position_embeddings=80,
                                             pad_token_id=0))
    text = "복지가 중요합니다 정책을 강화해야 합니다 예산"
    occs = [(text, (0, 2)), (text, (10, 12)), (text, (0, 2))]
    out = embed_occurrences(model, tok, occs, max_len=16, batch=2, device="cpu")
    assert out["last"].shape == (3, 32) and out["last4"].shape == (3, 32)
    assert np.allclose(out["last"][0], out["last"][2], atol=1e-3)     # same occurrence, same vector
    assert not np.allclose(out["last"][0], out["last"][1], atol=1e-3)
