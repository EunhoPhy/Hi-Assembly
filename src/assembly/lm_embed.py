"""Occurrence embeddings from a masked-LM encoder and the L1 change scores (docs/LM_COMPARISON.md §2).

The unit of analysis is a Kiwi content token (src/assembly/tokenizer.py). An occurrence is located by its
character span in the (masked) speech; the encoder's subword tokens that overlap that span are found through
``offset_mapping`` and their hidden states averaged. Context: a window of at most ``max_len`` subwords around the
occurrence, inside the same speech.

Scores per word, from the occurrences of camp A (n_A × H) and camp B (n_B × H):
  PRT  cosine distance between the two camp means (Kutuzov & Giulianelli 2020)
  APD  mean cosine distance over pairs (one occurrence from A, one from B) (Giulianelli et al. 2020)

Torch and transformers are imported lazily: the main environment can import this module without them.
"""
from __future__ import annotations

import numpy as np

from .text_inject import sentence_spans


# ------------------------------------------------------------------ locating occurrences
def kiwi_occurrences(text, tok, form):
    """Character spans (start, end) of every Kiwi content token equal to ``form``, in token order, analysing
    sentence by sentence exactly as ``Tokenizer.segments`` (the token cache) does."""
    out = []
    for a, b in sentence_spans(text):
        for f, _tag, s, e in tok.spans(text[a:b]):
            if f == form:
                out.append((a + s, a + e))
    return out


def occurrence_index(ids, offsets, word_id):
    """For every occurrence of ``word_id`` in the concatenated id array: (document index, k-th occurrence of the
    word inside that document). ``offsets``: document boundaries (len = n_docs + 1)."""
    pos = np.flatnonzero(ids == word_id)
    doc = np.searchsorted(offsets, pos, side="right") - 1
    k = np.zeros(len(pos), dtype=np.int64)
    if len(pos):
        start = np.r_[True, doc[1:] != doc[:-1]]
        grp = np.cumsum(start) - 1
        first = np.flatnonzero(start)
        k = np.arange(len(pos)) - first[grp]
    return doc, k


# ------------------------------------------------------------------ subword windows
def subword_window(offsets, span, max_len=128):
    """Given the subword ``offsets`` [(start, end), ...] of a whole text (no special tokens) and a character
    ``span``, return (lo, hi, idx): the window [lo, hi) of at most ``max_len - 2`` subwords (room for CLS/SEP),
    roughly centred on the occurrence, and ``idx`` = positions (relative to lo) of the subwords overlapping it."""
    a, b = span
    hit = [i for i, (s, e) in enumerate(offsets) if s < b and e > a and e > s]
    if not hit:
        raise ValueError(f"no subword overlaps span {span}")
    body = max_len - 2
    mid = (hit[0] + hit[-1]) // 2
    lo = max(0, min(mid - body // 2, len(offsets) - body))
    hi = min(len(offsets), lo + body)
    if hit[0] < lo or hit[-1] >= hi:                     # occurrence longer than the window: start at it
        lo, hi = hit[0], min(len(offsets), hit[0] + body)
    return lo, hi, [i - lo for i in hit if lo <= i < hi]


def embed_occurrences(model, hf_tok, occs, max_len=128, batch=128, device="cuda", layers=("last", "last4")):
    """occs: list of (text, (start, end)). Returns {layer: float16 array (n × H)}, in input order.
    Texts are tokenised once each; windows are batched (padded) through the encoder with fp16 autocast."""
    import torch
    cache = {}
    rows = []                                              # (input ids, positions to average)
    for text, span in occs:
        if text not in cache:
            enc = hf_tok(text, add_special_tokens=False, return_offsets_mapping=True)
            cache[text] = (enc["input_ids"], enc["offset_mapping"])
        ids, offs = cache[text]
        lo, hi, idx = subword_window(offs, span, max_len)
        rows.append(([hf_tok.cls_token_id] + ids[lo:hi] + [hf_tok.sep_token_id], [i + 1 for i in idx]))
    out = {l: [] for l in layers}
    enc_model = getattr(model, "roberta", None) or getattr(model, "base_model", model)
    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                         dtype=torch.float16, enabled=device == "cuda"):
        for s in range(0, len(rows), batch):
            part = rows[s:s + batch]
            L = max(len(r[0]) for r in part)
            x = torch.full((len(part), L), hf_tok.pad_token_id, dtype=torch.long)
            m = torch.zeros((len(part), L), dtype=torch.long)
            for j, (ids, _) in enumerate(part):
                x[j, :len(ids)] = torch.tensor(ids)
                m[j, :len(ids)] = 1
            hs = enc_model(input_ids=x.to(device), attention_mask=m.to(device), output_hidden_states=True).hidden_states
            reps = {"last": hs[-1], "last4": torch.stack(hs[-4:]).mean(0)}
            for l in layers:
                h = reps[l].float()
                for j, (_, idx) in enumerate(part):
                    out[l].append(h[j, idx].mean(0).cpu().numpy().astype(np.float16))
    return {l: np.stack(v) if v else np.zeros((0, 0), np.float16) for l, v in out.items()}


# ------------------------------------------------------------------ scores
def _unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def prt(xa, xb):
    """Cosine distance between the mean vectors of the two camps."""
    ma, mb = np.asarray(xa, np.float64).mean(0), np.asarray(xb, np.float64).mean(0)
    return float(1 - ma @ mb / max(np.linalg.norm(ma) * np.linalg.norm(mb), 1e-12))


def apd(xa, xb):
    """Mean cosine distance over all (A, B) occurrence pairs."""
    return float(1 - (_unit(xa) @ _unit(xb).T).mean())


def split_half(xa, xb, score, rng):
    """Score on two random halves of each camp's occurrences (for split-half reliability across words)."""
    ia, ib = rng.permutation(len(xa)), rng.permutation(len(xb))
    ha, hb = len(xa) // 2, len(xb) // 2
    return score(xa[ia[:ha]], xb[ib[:hb]]), score(xa[ia[ha:]], xb[ib[hb:]])
