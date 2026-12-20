"""Logistic regression with one random intercept per group (speaker), fitted by maximum likelihood.

    y_k ~ Bernoulli(logistic(x_k·β + b_{g(k)})),   b_g ~ N(0, σ²)

The marginal likelihood integrates each speaker's intercept out with adaptive Gauss–Hermite quadrature
(Pinheiro & Bates 1995; ``n_agq = 1`` is the Laplace approximation, as in lme4's ``nAGQ``). Every evaluation of
the objective re-centres and re-scales each speaker's nodes at the mode and curvature of its posterior intercept
under the current (β, σ), and L-BFGS maximises that adaptive-quadrature log-likelihood with a central-difference
gradient of it. (The closed-form gradient with the nodes held fixed ignores how the nodes move with θ; that is a
real bias for the Laplace case, so it is only used inside tests.) Standard errors come from a finite-difference
Hessian of the same objective.

(Fixed 2026-12-20 after the F1 run: the first version adapted the nodes only between whole L-BFGS runs, so one
run could carry σ far from where the nodes were adapted, where the fixed-node quadrature is useless; on sparse
words this diverged, e.g. σ → 20 and |β| > 100.)

``prior_sd`` puts a weak N(0, prior_sd²) penalty on the non-intercept coefficients so that a stratum with only one
outcome (complete separation) gives a finite estimate; with prior_sd = 5 it has no visible effect elsewhere.

Also ``logit``: plain logistic regression by IRLS (same penalty), used for permutation statistics.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logsumexp


def logit(X, y, prior_sd=5.0, n_iter=50, tol=1e-8):
    """Penalised logistic regression by IRLS. Column 0 of X is the (unpenalised) intercept. Returns β."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    pen = np.full(X.shape[1], 1 / prior_sd ** 2)
    pen[0] = 0
    b = np.zeros(X.shape[1])
    for _ in range(n_iter):
        mu = expit(X @ b)
        W = mu * (1 - mu)
        H = (X * W[:, None]).T @ X + np.diag(pen)
        g = X.T @ (y - mu) - pen * b
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < tol:
            break
    return b


class RandomInterceptLogit:
    def __init__(self, n_agq=7, prior_sd=5.0, max_rounds=30, tol=1e-6):
        self.n_agq, self.prior_sd, self.max_rounds, self.tol = n_agq, prior_sd, max_rounds, tol

    # ------------------------------------------------------------------ pieces
    def _group_logpost(self, eta, b, sigma):
        """log p(y_i | b_i) + log N(b_i; 0, σ²) up to a constant, per group."""
        lin = eta + b[self.g]
        ll = self.y * log_expit(lin) + (1 - self.y) * log_expit(-lin)
        return np.bincount(self.g, ll, self.G) - 0.5 * (b / sigma) ** 2

    def _modes(self, eta, sigma, b0):
        """Posterior mode and curvature of every group's intercept given the fixed part ``eta``: Newton with a
        per-group backtracking line search (plain Newton oscillates for groups with few, one-sided outcomes)."""
        b = b0.copy()
        f = self._group_logpost(eta, b, sigma)
        for _ in range(100):
            mu = expit(eta + b[self.g])
            grad = np.bincount(self.g, self.y - mu, self.G) - b / sigma ** 2
            hess = np.bincount(self.g, mu * (1 - mu), self.G) + 1 / sigma ** 2
            step = grad / hess
            if np.max(np.abs(step)) < 1e-10:
                break
            t = np.ones(self.G)
            todo = np.ones(self.G, bool)
            for _ in range(40):
                cand = np.where(todo, b + t * step, b)
                fc = self._group_logpost(eta, cand, sigma)
                ok = todo & (fc >= f - 1e-12)
                b[ok], f[ok] = cand[ok], fc[ok]
                todo &= ~ok
                if not todo.any():
                    break
                t[todo] /= 2
        mu = expit(eta + b[self.g])
        hess = np.bincount(self.g, mu * (1 - mu), self.G) + 1 / sigma ** 2
        return b, 1 / np.sqrt(hess)

    def _nodes(self, bhat, shat):
        """Nodes (G × Q) and the log of their weights including the change of variables."""
        z, w = np.polynomial.hermite.hermgauss(self.n_agq)
        nodes = bhat[:, None] + np.sqrt(2) * shat[:, None] * z[None, :]
        logw = np.log(w)[None, :] + z[None, :] ** 2 + np.log(np.sqrt(2) * shat)[:, None]
        return nodes, logw

    def _loglik(self, theta, nodes, logw, grad=True):
        """Fixed-node quadrature marginal log-likelihood (minus the penalty) and its gradient in θ = (β, log σ)."""
        beta, ls = theta[:-1], theta[-1]
        sigma = np.exp(ls)
        eta = self.X @ beta
        lin = eta[:, None] + nodes[self.g]                                  # n × Q
        ll_obs = self.y[:, None] * log_expit(lin) + (1 - self.y[:, None]) * log_expit(-lin)
        lq = np.stack([np.bincount(self.g, ll_obs[:, q], self.G) for q in range(nodes.shape[1])], 1)  # G × Q
        lq += -0.5 * (nodes / sigma) ** 2 - ls - 0.5 * np.log(2 * np.pi) + logw
        lg = logsumexp(lq, axis=1)
        pen = 0.5 * np.sum(self.pen * beta ** 2)
        val = lg.sum() - pen
        if not grad:
            return val
        pi = np.exp(lq - lg[:, None])                                       # G × Q, posterior node weights
        r = (self.y[:, None] - expit(lin)) * pi[self.g]                      # n × Q
        gb = self.X.T @ r.sum(1) - self.pen * beta
        gs = np.sum(pi * ((nodes / sigma) ** 2 - 1))
        return val, np.r_[gb, gs]

    # ------------------------------------------------------------------ fit
    def _adaptive(self, theta, grad=True):
        """Adaptive-quadrature log-likelihood at θ (nodes adapted at θ; warm start of the modes kept)."""
        b, sd = self._modes(self.X @ theta[:-1], np.exp(theta[-1]), self._b)
        self._b = b
        nodes, logw = self._nodes(b, sd)
        return self._loglik(theta, nodes, logw, grad)

    def _num_grad(self, theta, h=1e-5):
        g = np.empty(len(theta))
        for j in range(len(theta)):
            e = np.zeros(len(theta))
            e[j] = h
            g[j] = (self._adaptive(theta + e, grad=False) - self._adaptive(theta - e, grad=False)) / (2 * h)
        return g

    def fit(self, X, y, groups, beta0=None):
        """X: n × p design with intercept in column 0; y ∈ {0, 1}; groups: any hashable labels."""
        self.X, self.y = np.asarray(X, float), np.asarray(y, float)
        self.levels, self.g = np.unique(np.asarray(groups), return_inverse=True)
        self.G = len(self.levels)
        p = self.X.shape[1]
        self.pen = np.full(p, 1 / self.prior_sd ** 2)
        self.pen[0] = 0
        beta = logit(self.X, self.y, self.prior_sd) if beta0 is None else np.asarray(beta0, float)
        theta = np.r_[beta, np.log(0.5)]
        self._b = np.zeros(self.G)

        def f(t):
            return -self._adaptive(t, grad=False), -self._num_grad(t)

        res = minimize(f, theta, jac=True, method="L-BFGS-B",
                       bounds=[(None, None)] * p + [(np.log(1e-3), np.log(20))],
                       options={"maxiter": 2000, "gtol": 1e-6, "ftol": 1e-12})
        theta = res.x
        self.converged, self.message, self.n_iter = bool(res.success), str(res.message), int(res.nit)
        self.loglik_ = float(self._adaptive(theta, grad=False))
        self.theta_ = theta
        self.coef_, self.sigma_, self.ranef_ = theta[:-1], float(np.exp(theta[-1])), self._b.copy()
        self.sigma_at_bound_ = bool(theta[-1] <= np.log(1e-3) + 1e-6 or theta[-1] >= np.log(20) - 1e-6)
        # observed information by central differences of the numerical gradient (nodes re-adapted at every point)
        h = 1e-3
        H = np.empty((p + 1, p + 1))
        for j in range(p + 1):
            e = np.zeros(p + 1)
            e[j] = h
            H[j] = (self._num_grad(theta + e) - self._num_grad(theta - e)) / (2 * h)
        self._adaptive(theta, grad=False)
        H = (H + H.T) / 2
        try:
            self.cov_ = np.linalg.inv(-H)
        except np.linalg.LinAlgError:
            self.cov_ = np.full((p + 1, p + 1), np.nan)
        self.se_ = np.sqrt(np.clip(np.diag(self.cov_)[:-1], 0, None))
        return self
