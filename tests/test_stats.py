"""src/core/stats.py (DeLong paired AUC test).  python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from core.stats import auc_se, delong_paired  # noqa: E402


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(40), np.zeros(60)]
    s1 = np.round(rng.normal(y * 0.8, 1), 1)       # rounded: ties
    s2 = rng.normal(y * 0.3, 1)
    r = delong_paired(y, s1, s2)
    assert abs(r["auc1"] - roc_auc_score(y, s1)) < 1e-12 and abs(r["auc2"] - roc_auc_score(y, s2)) < 1e-12


def test_identical_scores_give_zero_difference():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(30), np.zeros(30)]
    s = rng.normal(y, 1)
    r = delong_paired(y, s, s)
    assert r["diff"] == 0 and r["p"] == 1.0


def test_null_calibration():
    """Two equally good, independent scorers: p < 0.05 in about 5 % of runs."""
    rng = np.random.default_rng(2)
    y = np.r_[np.ones(100), np.zeros(100)]
    ps = [delong_paired(y, rng.normal(y * .7, 1), rng.normal(y * .7, 1))["p"] for _ in range(400)]
    assert 0.02 < np.mean(np.array(ps) < 0.05) < 0.09


def test_se_matches_hanley_mcneil_scale():
    """AUC ≈ .8 with 50 + 50 items: SE near the Hanley–McNeil value 0.045 (docs/LM_COMPARISON.md §3.4)."""
    rng = np.random.default_rng(3)
    y = np.r_[np.ones(50), np.zeros(50)]
    ses = [auc_se(y, rng.normal(y * 1.19, 1))[1] for _ in range(200)]
    assert 0.035 < np.mean(ses) < 0.055
