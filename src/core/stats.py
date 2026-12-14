"""Paired comparison of two ROC AUCs on the same items: DeLong, DeLong & Clarke-Pearson (1988).

Fast form via mid-ranks (Sun & Xu 2014, IEEE Signal Processing Letters 21(11)). Used by the synthetic
benchmark (docs/LM_COMPARISON.md §4, docs/ANALYSIS_PLAN.md P1) to compare methods scored on the same
positives and negatives.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm, rankdata


def _components(pos, neg):
    """AUC and the DeLong structural components V10 (per positive) and V01 (per negative)."""
    m, n = len(pos), len(neg)
    allr = rankdata(np.r_[pos, neg])
    rp, rn = rankdata(pos), rankdata(neg)
    v10 = (allr[:m] - rp) / n                     # share of negatives below each positive (ties ½)
    v01 = 1.0 - (allr[m:] - rn) / m               # share of positives above each negative
    return v10.mean(), v10, v01


def delong_paired(y, s1, s2):
    """Two-sided DeLong test of AUC(s1) = AUC(s2) on the same items. y: 1 positive, 0 negative.
    Returns {"auc1", "auc2", "diff", "se", "z", "p"}."""
    y = np.asarray(y).astype(bool)
    s1, s2 = np.asarray(s1, float), np.asarray(s2, float)
    a1, v10a, v01a = _components(s1[y], s1[~y])
    a2, v10b, v01b = _components(s2[y], s2[~y])
    m, n = y.sum(), (~y).sum()
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    se = float(np.sqrt(max(var, 0.0)))
    z = (a1 - a2) / se if se > 0 else 0.0
    return {"auc1": float(a1), "auc2": float(a2), "diff": float(a1 - a2), "se": se, "z": float(z),
            "p": float(2 * norm.sf(abs(z)))}


def auc_se(y, s):
    """AUC and its DeLong standard error."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, float)
    a, v10, v01 = _components(s[y], s[~y])
    return float(a), float(np.sqrt(v10.var(ddof=1) / y.sum() + v01.var(ddof=1) / (~y).sum()))
