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
"""
from __future__ import annotations

import numpy as np

from .embed import cos_dist


def random_scores(V, rng=None):
    return (rng or np.random.default_rng(0)).random(V)


def freq_scores(ca, cb, Na, Nb):
    return np.abs(np.log((ca + 1) / Na) - np.log((cb + 1) / Nb))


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
