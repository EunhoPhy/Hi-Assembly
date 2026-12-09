"""Synthetic sense injection with positive and negative controls (corpus-agnostic).

Ported from archive/sillok_v0/src/experiments.py, where groups were periods (early/late). Here a
"group" is any split of the corpus: periods, camps (보수/진보) or camp×period cells. Only documents
prepared by ``embed.tokenize_to_ids`` (``d["ids"]``) are supported; the tokenizer is the caller's.

Design of one trial (group A untouched, group B edited):
  positive   target t, donor d: in B, delete a fraction p of t's occurrences and relabel the same
             number of d's occurrences as t. t's frequency is unchanged but p of its B-usages now
             carry d's meaning: a planted split with known ground truth (pseudo-word design,
             Shoemark et al. 2019).
  negative   untouched words in the same frequency band: their score is sampling noise only.
  freq-neg   (control) in B, delete a fraction p of the word's occurrences and nothing else: its
             frequency moves but its meaning does not. A method that ranks these as "split" is
             measuring frequency (B1 does by construction).

Reported per method: ``auc`` (positive vs negative) = sensitivity; ``auc_freq`` (positive vs
freq-neg) = specificity against a pure frequency shift. A method needs both well above 0.5.

``archive/sillok_v0`` keeps its own copy and is not affected; tests/test_synthetic.py checks that
``inject_ids`` reproduces the archive's ``_inject_ids`` draw for draw.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from .baselines import fightin_words_scores, freq_scores, ppmi_raw_scores, random_scores, unaligned_scores
from .embed import PeriodSVD, TemporalReferencing, align_chain, cos_dist, local_neighbourhood

METHODS = ["random", "freq", "fightin", "unaligned", "ppmi_raw", "procrustes", "tr", "tr_ln"]
METHOD_LABEL = {
    "random": "B0 무작위",
    "freq": "B1 빈도변화",
    "fightin": "B4 Fightin' Words(로그 오즈비, 정보적 사전분포)",
    "unaligned": "B2 비정렬 SVD",
    "ppmi_raw": "B3 PPMI 문맥벡터(SVD 없음)",
    "procrustes": "M1 SVD+Procrustes",
    "tr": "M2 Temporal Referencing",
    "tr_ln": "M3 TR + 국소이웃(LN)",
}


class Fitted:
    """All change/split scores on one {group: docs} split (groups in insertion order)."""

    def __init__(self, groups, stoi, dim=100, window=3, seed=0, methods=("tr", "ps"), ln_min=20):
        self.groups = list(groups)
        self.V = len(stoi)
        self.ln_min = ln_min
        self.tr = TemporalReferencing(dim, window, seed=seed).fit(groups, stoi) if "tr" in methods else None
        self.ps, self.aligned = None, None
        if "ps" in methods:
            self.ps = PeriodSVD(dim, window, seed=seed).fit(groups, stoi)
            self.aligned = align_chain(self.ps)
        ref = self.tr or self.ps
        self.counts = ref.counts
        self.N = {g: c.sum() for g, c in self.counts.items()}

    def scores(self, method, a, b, rng=None):
        ca, cb = self.counts[a], self.counts[b]
        if method == "random":
            return random_scores(self.V, rng)
        if method == "freq":
            return freq_scores(ca, cb, self.N[a], self.N[b])
        if method == "fightin":
            return fightin_words_scores(ca, cb)
        if method == "unaligned":
            return unaligned_scores(self.ps.vecs[a], self.ps.vecs[b])
        if method == "ppmi_raw":
            return ppmi_raw_scores(self.tr.P, self.V, self.groups.index(a), self.groups.index(b))
        if method == "procrustes":
            return cos_dist(self.aligned[a], self.aligned[b])
        if method == "tr":
            return cos_dist(self.tr.vecs[a], self.tr.vecs[b])
        if method == "tr_ln":
            valid = (ca >= self.ln_min) & (cb >= self.ln_min)
            return local_neighbourhood(self.tr.vecs[a], self.tr.vecs[b], valid)
        raise ValueError(method)


# ------------------------------------------------------------------- edits
def _flat(docs):
    lens = [len(d["ids"]) for d in docs]
    return np.concatenate([d["ids"] for d in docs]), lens


def _unflat(docs, new, lens):
    out, o = [], 0
    for doc, n in zip(docs, lens):  # views into `new`; untouched fields shared
        out.append(dict(doc, ids=new[o:o + n]))
        o += n
    return out


def inject_ids(docs, pairs, p, rng, stoi):
    """Positive control. For each (target, donor) word pair: delete round(p·n_target) target
    occurrences (→ -1) and relabel as many donor occurrences as the target. Pairs whose donor is
    too rare are skipped. Input docs are not modified."""
    arr, lens = _flat(docs)
    pos = {w: np.flatnonzero(arr == stoi[w]) for pr in pairs for w in pr}
    new = arr.copy()
    for t, d in pairs:
        n = int(round(p * len(pos[t])))
        if n == 0 or len(pos[d]) < n:
            continue
        new[pos[t][rng.choice(len(pos[t]), n, replace=False)]] = -1  # occurrence removed
        new[pos[d][rng.choice(len(pos[d]), n, replace=False)]] = stoi[t]
    return _unflat(docs, new, lens)


def thin_ids(docs, words, p, rng, stoi):
    """Frequency-only control: delete round(p·n) occurrences of each word (→ -1), nothing else."""
    arr, lens = _flat(docs)
    new = arr.copy()
    for w in words:
        pos = np.flatnonzero(arr == stoi[w])
        n = int(round(p * len(pos)))
        if n:
            new[pos[rng.choice(len(pos), n, replace=False)]] = -1
    return _unflat(docs, new, lens)


def group_counts(docs, V):
    arr, _ = _flat(docs)
    return np.bincount(arr[arr >= 0], minlength=V)


# ------------------------------------------------------------------- trial
def synthetic_trial(groups, a, b, stoi, itos, p, seed, n_pos=50, n_neg=50, n_freq=50,
                    band=(100, 3000), eligible=None, methods=METHODS, **kw):
    """One injection trial: positives and freq-negatives edited in group ``b``; ``a`` and any other
    groups are left as they are. ``eligible(word) -> bool`` restricts which words may be targets or
    donors (e.g. single Hanja in the Annals, content words in the minutes).

    Returns {"auc": {method: AUC}, "auc_freq": {method: AUC}, "n": {...}, "pairs": [...]}."""
    rng = np.random.default_rng(seed)
    V = len(itos)
    ca, cb = group_counts(groups[a], V), group_counts(groups[b], V)
    pool = [i for i in range(V)
            if (eligible is None or eligible(itos[i]))
            and band[0] <= ca[i] <= band[1] and band[0] <= cb[i] <= band[1]]
    rng.shuffle(pool)
    k = n_pos + n_neg + n_freq
    pos, neg, fneg = pool[:n_pos], pool[n_pos:n_pos + n_neg], pool[n_pos + n_neg:k]
    pairs, used = [], set()
    for t in pos:
        for dn in pool[k:]:
            if dn not in used and cb[dn] >= p * cb[t] * 1.05:
                pairs.append((itos[t], itos[dn]))
                used.add(dn)
                break
    edited = inject_ids(groups[b], pairs, p, rng, stoi)
    edited = thin_ids(edited, [itos[i] for i in fneg], p, rng, stoi)
    f = Fitted({**groups, b: edited}, stoi, seed=seed, **kw)

    ip = np.array([stoi[t] for t, _ in pairs], dtype=int)
    ineg, ifn = np.array(neg, dtype=int), np.array(fneg, dtype=int)
    res = {"auc": {}, "auc_freq": {}, "n": {"pos": len(ip), "neg": len(ineg), "freq": len(ifn)},
           "pairs": pairs}
    for m in methods:
        s = np.nan_to_num(f.scores(m, a, b, rng=rng))
        for key, other in (("auc", ineg), ("auc_freq", ifn)):
            if len(ip) and len(other):
                y = np.r_[np.ones(len(ip)), np.zeros(len(other))]
                res[key][m] = float(roc_auc_score(y, np.r_[s[ip], s[other]]))
    return res
