"""Change scores, baselines, permutation null, synthetic injection and change points."""
from __future__ import annotations

import copy

import numpy as np
from sklearn.metrics import roc_auc_score

from corpus import frame_weights
from core.baselines import freq_scores, ppmi_raw_scores, random_scores, unaligned_scores
from core.embed import PeriodSVD, TemporalReferencing, align_chain, cos_dist, local_neighbourhood

METHODS = ["random", "freq", "unaligned", "ppmi_raw", "procrustes", "tr", "tr_ln"]
METHOD_LABEL = {
    "random": "B0 무작위",
    "freq": "B1 빈도변화",
    "unaligned": "B2 비정렬 SVD",
    "ppmi_raw": "B3 PPMI 문맥벡터(SVD 없음)",
    "procrustes": "M1 SVD+Procrustes",
    "tr": "M2 Temporal Referencing",
    "tr_ln": "M3 TR + 국소이웃(LN)",
    "tr_z": "M2+z 셔플 보정",
}


def group(docs, key):
    out = {}
    for d in docs:
        k = key(d)
        if k is not None:
            out.setdefault(k, []).append(d)
    return out


class Fitted:
    """All methods fitted on one {period: docs} split."""

    def __init__(self, byp, stoi, dim=100, window=3, seed=0, methods=("tr", "ps")):
        self.periods = list(byp)
        self.V = len(stoi)
        self.tr = TemporalReferencing(dim, window, seed=seed).fit(byp, stoi) if "tr" in methods else None
        self.ps, self.aligned = None, None
        if "ps" in methods:
            self.ps = PeriodSVD(dim, window, seed=seed).fit(byp, stoi)
            self.aligned = align_chain(self.ps)
        ref = self.tr or self.ps
        self.counts = ref.counts
        self.N = {p: c.sum() for p, c in self.counts.items()}

    def scores(self, method, a, b, rng=None):
        ca, cb = self.counts[a], self.counts[b]
        if method == "random":
            return random_scores(self.V, rng)
        if method == "freq":
            return freq_scores(ca, cb, self.N[a], self.N[b])
        if method == "unaligned":
            return unaligned_scores(self.ps.vecs[a], self.ps.vecs[b])
        if method == "ppmi_raw":
            return ppmi_raw_scores(self.tr.P, self.V, self.periods.index(a), self.periods.index(b))
        if method == "procrustes":
            return cos_dist(self.aligned[a], self.aligned[b])
        if method == "tr":
            return cos_dist(self.tr.vecs[a], self.tr.vecs[b])
        if method == "tr_ln":
            valid = (ca >= 20) & (cb >= 20)
            return local_neighbourhood(self.tr.vecs[a], self.tr.vecs[b], valid)
        raise ValueError(method)


# ------------------------------------------------------------ permutation null
def permutation_null(docs, key, stoi, pairs, n_perm=20, seed=0, weighted=False, **kw):
    """Shuffle period labels across documents (keeping period sizes) and record the
    TR distance of every word for every period pair.  Under the null, a word's
    distance is pure sampling noise *at that word's frequency* - exactly the
    nuisance that makes rare words look like they change (Dubossarsky et al. 2017).
    """
    rng = np.random.default_rng(seed)
    labels = [key(d) for d in docs]
    idx = [i for i, l in enumerate(labels) if l is not None]
    lab = np.array([labels[i] for i in idx], dtype=object)
    out = np.zeros((n_perm, len(pairs), len(stoi)))
    for k in range(n_perm):
        perm = rng.permutation(lab)
        byp = {}
        for i, l in zip(idx, perm):
            byp.setdefault(l, []).append(docs[i])
        byp = {p: byp[p] for p in sorted(byp)}
        if weighted:  # re-derive frame weights for the permuted periods
            byp = {p: [dict(d, _pp=p) for d in ds] for p, ds in byp.items()}
            frame_weights([d for ds in byp.values() for d in ds], lambda d: d["_pp"])
        f = Fitted(byp, stoi, methods=("tr",), seed=seed + k + 1, **kw)
        for j, (a, b) in enumerate(pairs):
            out[k, j] = f.scores("tr", a, b)
    return out


def zscore(obs, null):
    mu, sd = null.mean(0), null.std(0, ddof=1)
    return (obs - mu) / np.where(sd > 1e-9, sd, np.nan)


# -------------------------------------------------- synthetic sense injection
def _positions(docs, wanted):
    pos = {w: [] for w in wanted}
    for di, d in enumerate(docs):
        for si, seg in enumerate(d["toks"]):
            for ti, t in enumerate(seg):
                if t in pos:
                    pos[t].append((di, si, ti))
    return pos


def inject(late_docs, pairs, p, rng, stoi=None):
    """For each (target, donor): in the late period, delete a fraction p of the
    target's own occurrences and relabel the same number of donor occurrences as
    the target.  The target's frequency is unchanged, but a fraction p of its
    late usages now carry the donor's meaning - a planted sense change with
    known ground truth (pseudo-word design, cf. Shoemark et al. 2019).

    Documents prepared by ``embed.tokenize_to_ids`` (d["ids"]) are edited as one
    int array instead of deep-copying every token list; positions are visited in
    the same (doc, segment, token) order, so the rng draws are identical."""
    if late_docs and "ids" in late_docs[0]:
        return _inject_ids(late_docs, pairs, p, rng, stoi)
    docs = copy.deepcopy(late_docs)
    pos = _positions(docs, {w for pr in pairs for w in pr})
    for t, d in pairs:
        n = int(round(p * len(pos[t])))
        if n == 0 or len(pos[d]) < n:
            continue
        for k in rng.choice(len(pos[t]), n, replace=False):
            di, si, ti = pos[t][k]
            docs[di]["toks"][si][ti] = "□"  # out-of-vocabulary: occurrence removed
        for k in rng.choice(len(pos[d]), n, replace=False):
            di, si, ti = pos[d][k]
            docs[di]["toks"][si][ti] = t
    return docs


def _inject_ids(late_docs, pairs, p, rng, stoi):
    lens = [len(d["ids"]) for d in late_docs]
    arr = np.concatenate([d["ids"] for d in late_docs])
    pos = {w: np.flatnonzero(arr == stoi[w]) for pr in pairs for w in pr}
    new = arr.copy()
    for t, d in pairs:
        n = int(round(p * len(pos[t])))
        if n == 0 or len(pos[d]) < n:
            continue
        new[pos[t][rng.choice(len(pos[t]), n, replace=False)]] = -1  # occurrence removed
        new[pos[d][rng.choice(len(pos[d]), n, replace=False)]] = stoi[t]
    out, o = [], 0
    for doc, n in zip(late_docs, lens):  # views into `new`; untouched fields shared
        out.append(dict(doc, ids=new[o:o + n]))
        o += n
    return out


def synthetic_trial(early, late, stoi, itos, counts_e, counts_l, p, seed, n_pos=50, n_neg=50,
                    band=(100, 3000), n_perm=0, weighted=False, **kw):
    rng = np.random.default_rng(seed)
    pool = [i for i in range(len(itos))
            if len(itos[i]) == 1 and band[0] <= counts_e[i] <= band[1] and band[0] <= counts_l[i] <= band[1]]
    rng.shuffle(pool)
    tg = pool[:n_pos + n_neg]
    pos, neg = tg[:n_pos], tg[n_pos:]
    donors = [i for i in pool[n_pos + n_neg:]]
    pairs, used = [], set()
    for t in pos:
        for dn in donors:
            if dn not in used and counts_l[dn] >= p * counts_l[t] * 1.05:
                pairs.append((itos[t], itos[dn]))
                used.add(dn)
                break
    late_mod = inject(late, pairs, p, rng, stoi)
    byp = {"early": early, "late": late_mod}
    f = Fitted(byp, stoi, seed=seed, **kw)
    y = np.r_[np.ones(len(pairs)), np.zeros(len(neg))]
    ids = np.r_[[stoi[t] for t, _ in pairs], neg].astype(int)
    res = {}
    for m in METHODS:
        s = f.scores(m, "early", "late", rng=rng)[ids]
        res[m] = roc_auc_score(y, np.nan_to_num(s))
    if n_perm:
        docs_all = [dict(d, _p="early") for d in early] + [dict(d, _p="late") for d in late_mod]
        null = permutation_null(docs_all, lambda d: d["_p"], stoi, [("early", "late")],
                                n_perm=n_perm, seed=seed + 1000, weighted=weighted, **kw)
        z = zscore(f.scores("tr", "early", "late"), null[:, 0])[ids]
        res["tr_z"] = roc_auc_score(y, np.nan_to_num(z))
    return res


# ----------------------------------------------------------------- change points
def change_point(X):
    """Best single split of a trajectory X (T x d, unit rows), energy-distance
    criterion: mean between-segment distance minus mean within-segment distance.
    Returns (split index s: bins [0,s) vs [s,T), scores per split)."""
    T = len(X)
    D = 1 - X @ X.T
    sc = np.full(T, -np.inf)
    for s in range(2, T - 1):
        within = 0.5 * (D[:s, :s][np.triu_indices(s, 1)].mean() + D[s:, s:][np.triu_indices(T - s, 1)].mean())
        sc[s] = D[:s, s:].mean() - within
    return int(np.argmax(sc)), sc
