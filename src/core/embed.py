"""Count-based diachronic embeddings: PPMI -> truncated SVD.

Two ways to make vectors from different periods comparable:

1. ``PeriodSVD`` + ``procrustes`` (Hamilton, Leskovec & Jurafsky 2016):
   one PPMI-SVD space per period, then an orthogonal rotation onto a reference.
2. ``TemporalReferencing`` (Dubossarsky et al. 2019, adapted to count models):
   every *centre* word is tagged with its period (淸@E4) while *context* words are
   shared.  The stacked [word@period x context] PPMI matrix is factorised ONCE, so
   all period vectors live in one coordinate system by construction - no alignment.

Everything is numpy/scipy; the whole pipeline is deterministic given a seed.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds



# ------------------------------------------------------------------ vocabulary
def _toks(d, tok):
    return d["toks"] if tok is None else tok(d["text"])


def build_vocab(docs, tok=None, min_count=20):
    c = Counter()
    for d in docs:
        for s in _toks(d, tok):
            c.update(s)
    itos = [w for w, n in c.most_common() if n >= min_count]
    return {w: i for i, w in enumerate(itos)}, itos, c


PAD = 3  # -1 pads stored after every segment in d["ids"]; must be >= any window used


def tokenize_to_ids(docs, tok, min_count=20):
    """Tokenise every document straight into an int32 id array (memory-light).

    Equivalent to ``d["toks"] = tok(d["text"])`` + ``build_vocab`` + ``encode``, but
    never holds the token lists of the whole corpus: 41M one-character ``str``
    objects cost ~3.3 GB, the int32 arrays ~0.2 GB.  Vocabulary order is identical
    to ``build_vocab`` (frequency, ties by first occurrence).  Sets d["ids"]
    (vocab ids, -1 = OOV or pad, PAD pads after each segment) and d["ntok"]."""
    prov = {}
    for d in docs:
        parts, n = [], 0
        for s in tok(d["text"]):
            parts.extend(prov.setdefault(t, len(prov)) for t in s)
            parts.extend((-1,) * PAD)
            n += len(s)
        d["ids"] = np.asarray(parts, dtype=np.int32)
        d["ntok"] = n
    counts = np.zeros(len(prov), dtype=np.int64)
    for d in docs:
        a = d["ids"]
        counts += np.bincount(a[a >= 0], minlength=len(prov))
    c = Counter(dict(zip(prov, counts.tolist())))  # insertion order = first occurrence
    itos = [w for w, n in c.most_common() if n >= min_count]
    stoi = {w: i for i, w in enumerate(itos)}
    lut = np.array([stoi.get(w, -1) for w in prov] + [-1], dtype=np.int32)  # lut[-1] -> -1
    for d in docs:
        d["ids"] = lut[d["ids"]]
    return stoi, itos, c


def encode(docs, stoi, window, tok=None, with_weights=False):
    """Concatenate all documents into one int array, with `window` -1 pads between
    segments so that no co-occurrence crosses punctuation or document borders.
    With ``with_weights`` also return the per-token document weight d["w"].
    Documents prepared by ``tokenize_to_ids`` are just concatenated (PAD >= window
    pads give exactly the same co-occurrences and counts)."""
    if tok is None and docs and "ids" in docs[0]:
        assert window <= PAD
        arr = np.concatenate([d["ids"] for d in docs]) if docs else np.zeros(0, np.int32)
        if not with_weights:
            return arr
        lens = np.fromiter((len(d["ids"]) for d in docs), dtype=np.int64, count=len(docs))
        w = np.fromiter((d.get("w", 1.0) for d in docs), dtype=np.float64, count=len(docs))
        return arr, np.repeat(w, lens)
    pad = [-1] * window
    out, wts = [], []
    for d in docs:
        w = d.get("w", 1.0)
        for s in _toks(d, tok):
            out.extend(stoi.get(ch, -1) for ch in s)
            out.extend(pad)
            if with_weights:
                wts.extend([w] * (len(s) + window))
    arr = np.asarray(out, dtype=np.int64)
    return (arr, np.asarray(wts, dtype=np.float64)) if with_weights else arr


def cooc(arr, V, window, row_ids=None, n_rows=None, weights=None):
    """Symmetric, 1/distance-weighted co-occurrence counts.

    ``row_ids`` (same length as arr) lets the *row* index differ from the token id -
    this is how temporal referencing tags the centre word with its period.
    """
    if row_ids is None:
        row_ids, n_rows = arr, V
    # Accumulate one (distance, direction) block at a time: concatenating all 2*window
    # blocks before the COO->CSR conversion peaked at ~10 GB on the full XML corpus.
    M = sp.csr_matrix((n_rows, V), dtype=np.float64)
    for dist in range(1, window + 1):
        a, b = arr[:-dist], arr[dist:]
        ok = (a >= 0) & (b >= 0)
        w = (1.0 / dist) * (weights[:-dist][ok] if weights is not None else np.ones(int(ok.sum())))
        a, b = a[ok], b[ok]
        ra, rb = row_ids[:-dist][ok], row_ids[dist:][ok]
        del ok
        for r, c in ((ra, b), (rb, a)):
            M = M + sp.coo_matrix((w, (r, c)), shape=(n_rows, V)).tocsr()
    M.sum_duplicates()
    return M


def ppmi(M, alpha=0.75, shift=1.0):
    """Positive PMI with context-distribution smoothing (Levy et al. 2015)."""
    M = M.tocoo()
    total = M.sum()
    rs = np.asarray(M.sum(1)).ravel()
    cs = np.asarray(M.sum(0)).ravel() ** alpha
    cs = cs / cs.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(M.data / total) - np.log(rs[M.row] / total) - np.log(cs[M.col]) - np.log(shift)
    keep = pmi > 0
    return sp.csr_matrix((pmi[keep], (M.row[keep], M.col[keep])), shape=M.shape)


def svd_embed(P, dim=100, eig=0.5, seed=0):
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(min(P.shape))
    U, S, _ = svds(P.astype(np.float64), k=dim, v0=v0)
    order = np.argsort(-S)
    X = U[:, order] * (S[order] ** eig)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1
    return X / n


# ------------------------------------------------------- model 1: per period
class PeriodSVD:
    """Independent PPMI-SVD per period over a shared vocabulary."""

    def __init__(self, dim=100, window=3, alpha=0.75, seed=0):
        self.dim, self.window, self.alpha, self.seed = dim, window, alpha, seed

    def fit(self, docs_by_period, stoi, tok=None):
        V = len(stoi)
        self.periods = list(docs_by_period)
        self.vecs, self.counts = {}, {}
        for i, p in enumerate(self.periods):
            arr, w = encode(docs_by_period[p], stoi, self.window, tok, with_weights=True)
            self.counts[p] = np.bincount(arr[arr >= 0], weights=w[arr >= 0], minlength=V)
            self.vecs[p] = svd_embed(ppmi(cooc(arr, V, self.window, weights=w), self.alpha),
                                     self.dim, seed=self.seed + i)
        return self


def procrustes(A, B, mask):
    """Rotation R minimising ||A[mask] R - B[mask]||_F (orthogonal Procrustes)."""
    u, _, vt = np.linalg.svd(A[mask].T @ B[mask])
    return u @ vt


def align_chain(model, min_count=50):
    """Rotate every period onto the previous one (Hamilton et al. 2016)."""
    out = {model.periods[0]: model.vecs[model.periods[0]]}
    for prev, cur in zip(model.periods, model.periods[1:]):
        mask = (model.counts[prev] >= min_count) & (model.counts[cur] >= min_count)
        R = procrustes(model.vecs[cur], out[prev], mask)
        out[cur] = model.vecs[cur] @ R
    return out


# --------------------------------------------- model 2: temporal referencing
class TemporalReferencing:
    """Joint factorisation of the stacked [word@period x shared context] matrix."""

    def __init__(self, dim=100, window=3, alpha=0.75, seed=0):
        self.dim, self.window, self.alpha, self.seed = dim, window, alpha, seed

    def fit(self, docs_by_period, stoi, tok=None):
        V = len(stoi)
        self.periods = list(docs_by_period)
        arrs, rids, wts = [], [], []
        self.counts = {}
        for j, p in enumerate(self.periods):
            a, w = encode(docs_by_period[p], stoi, self.window, tok, with_weights=True)
            arrs.append(a)
            wts.append(w)
            rids.append(np.where(a >= 0, a + j * V, -1))
            self.counts[p] = np.bincount(a[a >= 0], weights=w[a >= 0], minlength=V)
        arr, rid, wt = np.concatenate(arrs), np.concatenate(rids), np.concatenate(wts)
        M = cooc(arr, V, self.window, row_ids=rid, n_rows=V * len(self.periods), weights=wt)
        self.P = ppmi(M, self.alpha)
        X = svd_embed(self.P, self.dim, seed=self.seed)
        self.vecs = {p: X[j * V:(j + 1) * V] for j, p in enumerate(self.periods)}
        self.V = V
        return self


# ------------------------------------------------------------------ measures
def cos_dist(a, b):
    return 1.0 - np.sum(a * b, axis=-1)


def local_neighbourhood(Xa, Xb, valid, k=25):
    """Hamilton et al. (2016b) local-neighbourhood change for every word.

    For word w take the union N of its k nearest neighbours in both periods and
    compare the *second-order* similarity profiles s_a = cos(w_a, N_a),
    s_b = cos(w_b, N_b).  Being rotation-invariant and insensitive to drift that
    moves a whole region of the space, it measures how a word moves relative to
    its own neighbourhood."""
    Sa, Sb = Xa @ Xa[valid].T, Xb @ Xb[valid].T
    vidx = np.where(valid)[0]
    out = np.full(len(Xa), np.nan)
    for i in vidx:
        a, b = Sa[i].copy(), Sb[i].copy()
        self_j = np.searchsorted(vidx, i)
        a[self_j] = b[self_j] = -np.inf
        N = np.union1d(np.argpartition(-a, k)[:k], np.argpartition(-b, k)[:k])
        va, vb = Sa[i, N], Sb[i, N]
        out[i] = 1 - va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12)
    return out


def neighbours(X, i, k=10, valid=None):
    s = X @ X[i]
    s[i] = -np.inf
    if valid is not None:
        s[~valid] = -np.inf
    idx = np.argpartition(-s, k)[:k]
    return idx[np.argsort(-s[idx])], s
