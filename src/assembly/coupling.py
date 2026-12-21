"""Camp-level coupling test (docs/ANALYSIS_PLAN.md §8.1; docs/PHYSICS_PRIMER.md §10.2). Exploratory.

Kinetic Ising with fields and a lagged staggered mean field:
    logit P(s_k = +1) = 2H_k,  H_k = β η + α η g(t) + λ η m_s^(−i)(t−1) + c(t) + strata
so the logistic coefficient of z = η · m_s^(−i)(t−1) is γ = 2λ (λ = J + K). J − K would multiply the camp-sum of the
lagged means, which the quarter fixed effects c(t) absorb.

    s = axis_oof_all(d, X)              # one camp axis over the whole period, out of fold by speaker
    d = add_lag(d.assign(s=s))          # quarter, g, z (rows without a valid lag dropped)
    res = fit_word(d)                   # I0 vs I_c: γ, sandwich SE, ΔELPD (speaker × year block CV)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from . import plan as P
from .fieldrev import strata_dummies
from .glmm import logit

MIN_SPK = 3


def axis_oof_all(d, X, seed=P.P2_SEED, dim=P.PCA_DIM, return_score=False):
    """s = ±1 from a con-vs-dem logistic axis on PCA(dim) of the L2-normalised vectors, every row scored by the
    fold model that did not see its speaker (GroupKFold(CLF_FOLDS) by speaker). Returns (s, OOF balanced acc)."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    X = np.asarray(X, np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    Z = PCA(n_components=min(dim, X.shape[1], len(X) - 1), random_state=seed).fit_transform(X)
    y = (d.camp.to_numpy() == "con").astype(int)
    f = np.zeros(len(d))
    for tr, te in GroupKFold(P.CLF_FOLDS).split(Z, y, d.naas_cd.to_numpy()):
        m = LogisticRegression(C=P.CLF_C, class_weight="balanced", max_iter=3000).fit(Z[tr], y[tr])
        f[te] = m.decision_function(Z[te])
    s = np.where(f > 0, 1, -1)
    if return_score:
        return s, float(balanced_accuracy_score(y, s > 0)), f
    return s, float(balanced_accuracy_score(y, s > 0))


def government(dates):
    """g(t): +1 conservative government (to 2017-05-09 and from 2022-05-10; the acting period counts as +1), −1 else."""
    d = np.asarray(dates)
    return np.where((d >= P.FLIPS["F1"]) & (d < P.FLIPS["F2"]), -1, 1)


def quarter_id(dates):
    d = pd.Series(np.asarray(dates))
    return (d.str[:4].astype(int) * 4 + (d.str[5:7].astype(int) - 1) // 3).to_numpy()


def add_lag(d, min_spk=MIN_SPK):
    """Adds q, g, eta and z = η · m_s^(−i)(q − 1): the previous quarter's staggered mean with speaker i left out
    (speaker means → camp means over the other speakers). Rows with < min_spk other speakers in either camp in the
    previous quarter are dropped."""
    d = d.copy()
    d["q"] = quarter_id(d.date)
    d["g"] = government(d.date)
    d["eta"] = np.where(d.camp == "con", 1, -1)
    sp = d.groupby(["q", "camp", "naas_cd"]).s.mean().rename("sig").reset_index()
    tot = {k: (float(v["sum"]), int(v["size"])) for k, v in sp.groupby(["q", "camp"]).sig.agg(["sum", "size"]).iterrows()}
    own = {}
    for q, camp, i, sig in zip(sp.q, sp.camp, sp.naas_cd, sp.sig):
        own.setdefault((q, i), (camp, sig))           # a speaker in two camps in one quarter: first row
    z = np.full(len(d), np.nan)
    for j, (q, i, eta) in enumerate(zip(d.q.to_numpy(), d.naas_cd.to_numpy(), d.eta.to_numpy())):
        p = q - 1
        m = {}
        for camp in ("con", "dem"):
            if (p, camp) not in tot:
                break
            s_, n_ = tot[(p, camp)]
            o = own.get((p, i))
            if o is not None and o[0] == camp:
                s_, n_ = s_ - o[1], n_ - 1
            if n_ < min_spk:
                break
            m[camp] = s_ / n_
        if len(m) == 2:
            z[j] = eta * (m["con"] - m["dem"]) / 2
    d["z"] = z
    return d[np.isfinite(d.z)].reset_index(drop=True)


def design(d, with_z):
    qs = np.sort(d.q.unique())
    Q = (d.q.to_numpy()[:, None] == qs[None, 1:]).astype(float)      # first quarter = reference
    S, _ = strata_dummies(d.stratum.to_numpy())
    con = (d.eta.to_numpy() > 0).astype(float)
    cols = [np.ones(len(d)), con, con * d.g.to_numpy(), Q, S]
    if with_z:
        cols.append(d.z.to_numpy())
    return np.column_stack(cols)


def sandwich_se(X, y, b, groups, prior_sd=P.PRIOR_SD):
    """Cluster-robust SE. ``groups``: one array (one-way) or a list of two arrays (two-way: V_a + V_b − V_ab)."""
    mu = expit(X @ b)
    pen = np.full(X.shape[1], 1 / prior_sd ** 2)
    pen[0] = 0
    Hi = np.linalg.inv((X * (mu * (1 - mu))[:, None]).T @ X + np.diag(pen))
    sc = X * (y - mu)[:, None]

    def meat(gr):
        _, g = np.unique(np.asarray(gr).astype(str), return_inverse=True)
        U = np.zeros((g.max() + 1, X.shape[1]))
        np.add.at(U, g, sc)
        return U.T @ U
    if isinstance(groups, list):
        a, b_ = groups
        M = meat(a) + meat(b_) - meat(pd.Series(np.asarray(a).astype(str)).str.cat(pd.Series(np.asarray(b_).astype(str)), sep="|"))
    else:
        M = meat(groups)
    V = Hi @ M @ Hi
    return np.sqrt(np.clip(np.diag(V), 0, None))


def _lpd(X, y, b):
    mu = np.clip(expit(X @ b), 1e-12, 1 - 1e-12)
    return y * np.log(mu) + (1 - y) * np.log(1 - mu)


def fit_word(d, folds=P.CLF_FOLDS):
    """I0 vs I_c on rows with s, eta, g, q, z, stratum, naas_cd, date."""
    from sklearn.model_selection import GroupKFold
    y = (d.s.to_numpy() > 0).astype(float)
    X0, X1 = design(d, False), design(d, True)
    b1 = logit(X1, y, P.PRIOR_SD)
    se = sandwich_se(X1, y, b1, [d.naas_cd.to_numpy(), d.q.to_numpy()])   # z varies by quarter
    gam, sg = float(b1[-1]), float(se[-1])
    blocks = d.naas_cd.astype(str).str.cat(d.date.str[:4], sep="|").to_numpy()
    diff = np.zeros(len(d))
    for tr, te in GroupKFold(folds).split(X1, y, blocks):
        diff[te] = _lpd(X1[te], y[te], logit(X1[tr], y[tr], P.PRIOR_SD)) - _lpd(X0[te], y[te], logit(X0[tr], y[tr], P.PRIOR_SD))
    delpd, se_elpd = float(diff.sum()), float(np.sqrt(len(diff)) * diff.std(ddof=1))
    return {"n": int(len(d)), "speakers": int(d.naas_cd.nunique()), "quarters": int(d.q.nunique()),
            "gamma": gam, "se_gamma": sg, "lambda": gam / 2, "lambda_ci95": [(gam - 1.96 * sg) / 2, (gam + 1.96 * sg) / 2],
            "beta2_camp": float(b1[1]), "alpha2_camp_x_g": float(b1[2]),
            "delta_elpd": delpd, "se_delta_elpd": se_elpd,
            "coupling": bool(delpd > 2 * se_elpd and gam > 0)}


# ------------------------------------------------------------------ §8.2 state-space AR(1) with known noise
def quarter_g(q):
    """g(t) at the middle of quarter id q (year·4 + quarter index)."""
    q = np.asarray(q)
    return government([f"{y:04d}-{m:02d}-15" for y, m in zip(q // 4, 3 * (q % 4) + 2)])


def quarterly_series(d, col="s", min_spk=MIN_SPK):
    """Per quarter: m = (mean over con speakers − mean over dem speakers)/2 of the speaker means of ``col``, and
    its sampling variance v = (var_con/n_con + var_dem/n_dem)/4 (speaker means). Quarters with < min_spk speakers
    in a camp are left out."""
    t = d.assign(q=quarter_id(d.date))
    sp = t.groupby(["q", "camp", "naas_cd"])[col].mean()
    g = sp.groupby(["q", "camp"]).agg(["mean", "var", "size"]).unstack("camp")
    ok = (g["size"]["con"] >= min_spk) & (g["size"]["dem"] >= min_spk)
    g = g[ok.fillna(False)]
    m = ((g["mean"]["con"] - g["mean"]["dem"]) / 2).to_numpy()
    v = ((g["var"]["con"] / g["size"]["con"] + g["var"]["dem"] / g["size"]["dem"]) / 4).to_numpy()
    q = g.index.to_numpy()
    return pd.DataFrame({"q": q, "m": m, "v": np.maximum(v, 1e-6), "g": quarter_g(q)})


def _kalman_ll(params, q, m, v, gq):
    """Exact Gaussian log-likelihood of θ_t = c_g + φ θ_{t−1} + w (sd σ_w), y_t = θ_t + e_t (var v_t), over the
    consecutive quarters q[0] … q[-1] (missing quarters predicted, not updated)."""
    cp, cm, phi, lsw = params
    sw2 = np.exp(2 * lsw)
    obs = dict(zip(q, zip(m, v)))
    th, P_ = m[0], v[0] + sw2                       # start at the first observation
    ll = 0.0
    for t in range(q[0] + 1, q[-1] + 1):
        c = cp if gq(t) > 0 else cm
        th, P_ = c + phi * th, phi * phi * P_ + sw2
        if t in obs:
            y, vt = obs[t]
            S = P_ + vt
            ll += -0.5 * (np.log(2 * np.pi * S) + (y - th) ** 2 / S)
            K = P_ / S
            th, P_ = th + K * (y - th), (1 - K) * P_
    return ll


def kalman_ar1(series, phi_grid=np.round(np.arange(-0.95, 1.5001, 0.025), 3)):
    """MLE of (c_+, c_−, φ, σ_w) and the profile-likelihood 95% interval of φ (2ΔlogL < 3.84 on phi_grid)."""
    from scipy.optimize import minimize
    q, m, v = series.q.to_numpy(), series.m.to_numpy(), series.v.to_numpy()
    gmap = dict(zip(range(q[0], q[-1] + 1), quarter_g(np.arange(q[0], q[-1] + 1))))
    gq = gmap.get
    start = np.array([m.mean() * 0.5, m.mean() * 0.5, np.log(max(m.std(), 1e-3))])

    def prof(phi, x0):
        f = lambda x: -_kalman_ll((x[0], x[1], phi, x[2]), q, m, v, gq)  # noqa: E731
        r = minimize(f, x0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 2000})
        return -r.fun, r.x
    pl, x = [], start
    for phi in phi_grid:
        ll, x = prof(phi, x)
        pl.append(ll)
    pl = np.array(pl)
    # second pass from the other end, keep the better profile value (Nelder–Mead warm starts can stick)
    x = start
    for j in range(len(phi_grid) - 1, -1, -1):
        ll, x = prof(phi_grid[j], x)
        pl[j] = max(pl[j], ll)
    k = int(np.argmax(pl))
    inside = phi_grid[pl >= pl[k] - 3.84 / 2]
    j0 = int(np.argmin(np.abs(phi_grid)))
    from scipy.stats import chi2
    return {"phi": float(phi_grid[k]), "phi_ci95": [float(inside.min()), float(inside.max())],
            "ci_at_bound": bool(inside.min() <= phi_grid[0] or inside.max() >= phi_grid[-1]),
            "loglik": float(pl[k]), "p_phi0": float(chi2.sf(2 * (pl[k] - pl[j0]), 1)),
            "quarters_observed": int(len(q)), "quarters_span": int(q[-1] - q[0] + 1),
            "median_noise_sd": float(np.median(np.sqrt(v))), "sd_m": float(m.std())}


def pool_dl(est, se):
    """DerSimonian–Laird random-effects pooling → (mean, se, tau²)."""
    est, se = np.asarray(est, float), np.asarray(se, float)
    w = 1 / se ** 2
    fe = np.sum(w * est) / w.sum()
    Q = np.sum(w * (est - fe) ** 2)
    tau2 = max(0.0, (Q - (len(est) - 1)) / (w.sum() - np.sum(w ** 2) / w.sum()))
    w2 = 1 / (se ** 2 + tau2)
    mu = np.sum(w2 * est) / w2.sum()
    return float(mu), float(np.sqrt(1 / w2.sum())), float(tau2)
