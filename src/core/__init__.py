"""Shared embedding engine (corpus-agnostic): co-occurrence, PPMI, SVD, Procrustes alignment (M1),
temporal referencing (M2), local neighbourhood (M3), and baselines B0–B3.

Used by archive/sillok_v0 (Joseon Annals v0) and the Assembly-minutes project. Determinism matters:
any change here must keep `archive/sillok_v0` reproducing its golden outputs (scripts/check_regression.py).
"""
