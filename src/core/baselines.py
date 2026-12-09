"""Comparison (baseline) models for semantic-change scoring.

Every function returns one change score per vocabulary item for periods a -> b.
Higher = "more changed".  They are evaluated with exactly the same protocol as
our models (src/experiments.py), so any gap is attributable to the method.

B0 random      - chance level; the floor every method must beat.
B1 frequency   - |log relative-frequency ratio|.  Tests the null hypothesis that
                 "meaning change" is just "usage-volume change".
B2 unaligned   - per-period SVD embeddings compared WITHOUT alignment.  Shows
                 that independent embedding spaces are arbitrary rotations of
                 each other, i.e. that alignment (M1) or a shared space (M2) is
                 the necessary ingredient.
B3 PPMI raw    - cosine between raw (sparse, high-dimensional) PPMI context
                 vectors in the shared context space; a strong count-based
                 baseline with no learned low-rank representation.
B4 Fightin' Words - |z| of the log-odds ratio with an informative Dirichlet prior
                 (Monroe, Colaresi & Quinn 2008, Political Analysis 16(4)), the
                 standard measure in political science of which words two groups
                 use differently *often*. Like B1 it sees usage volume only, never
                 contexts; it is the field's known answer that our meaning-level
                 methods have to beat, and it should fail the frequency-only control.
"""
from __future__ import annotations

import numpy as np

from .embed import cos_dist


def random_scores(V, rng=None):
    return (rng or np.random.default_rng(0)).random(V)


def freq_scores(ca, cb, Na, Nb):
    return np.abs(np.log((ca + 1) / Na) - np.log((cb + 1) / Nb))


def fightin_words_scores(ca, cb, prior_scale=1.0):
    """Monroe et al. (2008) §3.5.1, two groups a, b; returns |z| per word (higher = used more differently).

    Prior: alpha_w = prior_scale * (ca_w + cb_w), i.e. the pooled corpus as the background, the common choice
    when no outside corpus is used (Jurafsky et al. 2014); alpha_0 = sum_w alpha_w.
      delta_w = log((ca+alpha)/(Na+alpha0-ca-alpha)) - log((cb+alpha)/(Nb+alpha0-cb-alpha))
      var_w  ~= 1/(ca+alpha) + 1/(cb+alpha),   z_w = delta_w / sqrt(var_w)
    The paper ranks by z (it penalises rare words); we keep that rather than |delta| so B4 is the method as
    published. Words with no occurrence in either group get 0."""
    ca, cb = np.asarray(ca, float), np.asarray(cb, float)
    alpha = prior_scale * (ca + cb)
    a0, Na, Nb = alpha.sum(), ca.sum(), cb.sum()
    out = np.zeros_like(ca)
    m = alpha > 0
    ya, yb = ca[m] + alpha[m], cb[m] + alpha[m]
    delta = np.log(ya / (Na + a0 - ya)) - np.log(yb / (Nb + a0 - yb))
    out[m] = np.abs(delta / np.sqrt(1 / ya + 1 / yb))
    return out


def unaligned_scores(Xa, Xb):
    return cos_dist(Xa, Xb)


def ppmi_raw_scores(P, V, ia, ib):
    """P: stacked [word@period x context] PPMI matrix (TemporalReferencing.P)."""
    A, B = P[ia * V:(ia + 1) * V], P[ib * V:(ib + 1) * V]
    dot = np.asarray(A.multiply(B).sum(1)).ravel()
    na = np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel())
    nb = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel())
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1 - dot / (na * nb)
