"""Random-intercept logistic regression (src/assembly/glmm.py): recovery on simulated data."""
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from assembly.glmm import RandomInterceptLogit, logit  # noqa: E402


def simulate(G=150, per=30, beta=(-0.3, 0.8, 0.2, -1.4), sigma=1.0, seed=0):
    """Speakers with a fixed camp; each speaks before and after a flip (design of the field-reversal model)."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(G), per)
    camp = (np.arange(G) % 2)[g]
    post = rng.integers(0, 2, len(g))
    X = np.c_[np.ones(len(g)), camp, post, camp * post]
    b = rng.normal(0, sigma, G)
    y = (rng.random(len(g)) < expit(X @ np.asarray(beta) + b[g])).astype(float)
    return X, y, g


def test_recovers_parameters():
    beta = np.array([-0.3, 0.8, 0.2, -1.4])
    X, y, g = simulate(G=300, per=40, beta=beta, sigma=1.0)
    m = RandomInterceptLogit().fit(X, y, g)
    assert m.converged
    z = (m.coef_ - beta) / m.se_
    assert np.all(np.abs(z) < 3.5), (m.coef_, m.se_)
    assert abs(m.sigma_ - 1.0) < 0.15


def test_standard_errors_are_calibrated():
    """Across replications the spread of the camp × post estimate matches the reported standard error."""
    est, se = [], []
    for s in range(30):
        X, y, g = simulate(G=80, per=20, seed=100 + s)
        m = RandomInterceptLogit(n_agq=5).fit(X, y, g)
        est.append(m.coef_[3]); se.append(m.se_[3])
    ratio = np.std(est) / np.mean(se)
    assert 0.7 < ratio < 1.35, ratio


def test_no_speaker_variance_matches_plain_logit():
    X, y, g = simulate(G=200, per=20, sigma=0.0, seed=3)
    m = RandomInterceptLogit().fit(X, y, g)
    assert m.sigma_ < 0.3
    assert np.allclose(m.coef_, logit(X, y), atol=0.05)


def test_laplace_close_to_quadrature():
    X, y, g = simulate(G=150, per=30, seed=4)
    a = RandomInterceptLogit(n_agq=1).fit(X, y, g)
    b = RandomInterceptLogit(n_agq=9).fit(X, y, g)
    # Laplace is known to shrink binary-outcome coefficients slightly; the gap must stay small
    assert np.allclose(a.coef_, b.coef_, atol=0.1)


def test_separated_stratum_stays_finite():
    X, y, g = simulate(G=100, per=20, seed=5)
    extra = np.zeros(len(y))
    extra[:15] = 1
    y[:15] = 1                                            # a stratum where every outcome is 1
    m = RandomInterceptLogit().fit(np.c_[X, extra], y, g)
    assert np.all(np.isfinite(m.coef_)) and abs(m.coef_[-1]) < 20


def test_optimum_is_stationary_and_fixed_node_gradient_close():
    """At the fit the adaptive-quadrature objective is flat; the closed-form fixed-node gradient is close to the
    numerical one for 7 nodes (it ignores how the nodes move, which matters only at the quadrature-error level)."""
    X, y, g = simulate(G=60, per=15, seed=6)
    m = RandomInterceptLogit().fit(X, y, g)
    assert np.max(np.abs(m._num_grad(m.theta_))) < 1e-3
    t = m.theta_ + 0.1
    _, grad = m._adaptive(t)
    assert np.allclose(grad, m._num_grad(t), rtol=1e-2, atol=1e-2)


def test_sparse_unbalanced_data_does_not_diverge():
    """Few usages per speaker, one outcome dominant (the 단서 case of the first F1 run)."""
    X, y, g = simulate(G=150, per=3, beta=(1.8, 0.2, 0.1, -0.2), sigma=0.3, seed=7)
    m = RandomInterceptLogit().fit(X, y, g)
    assert m.converged and np.all(np.abs(m.coef_) < 5) and m.sigma_ < 5


def test_modes_converge_for_one_sided_groups():
    """Groups with a few all-1 outcomes and a large intercept: the mode search must not oscillate."""
    rng = np.random.default_rng(8)
    g = np.repeat(np.arange(40), 3)
    y = np.ones(len(g))
    y[rng.choice(len(g), 10, replace=False)] = 0
    m = RandomInterceptLogit()
    m.X, m.y = np.ones((len(g), 1)), y
    m.levels, m.g = np.unique(g, return_inverse=True)
    m.G = len(m.levels)
    eta = np.full(len(g), 3.5)
    b, _ = m._modes(eta, 2.12, np.zeros(m.G))
    mu = 1 / (1 + np.exp(-(eta + b[m.g])))
    grad = np.bincount(m.g, y - mu, m.G) - b / 2.12 ** 2
    assert np.max(np.abs(grad)) < 1e-8
