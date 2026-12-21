"""P2 field reversal on real concept words (docs/ANALYSIS_PLAN.md §5, §6 P2, §6.1).

Input: one table of embedded occurrences (scripts/p4_real/embed_real.py) with columns
word, date, camp ('con'/'dem'), naas_cd (speaker), stratum, pos (index into the token cache ids), and the L1 vectors.

    s, info = camp_axis_labels(win, Xwin)            # camp axis learned on the pre window → s_k = ±1 (con-like)
    fit, info, win = flip_with_axis(win, X)          # the same, then the mixed logistic regression, r_w
    s = sense_labels(X)                              # unsupervised q = 2 sense basis (first design, superseded)
    fit_flip(df, flip)                               # mixed logistic regression, r_w
    perm_camp_p(df, flip)                            # speaker-block permutation p of the pre-flip camp coefficient
    crossflip_classifier(df, flip, ids)              # P2-비교: train pre, test post
    camp_prt(df, X, lo, hi)                          # L1 PRT between camps in one window (for the M2 rank agreement)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import plan as P
from .glmm import RandomInterceptLogit, logit
from .lm_embed import prt


# ------------------------------------------------------------------ sense basis
def sense_labels(X, seed=P.P2_SEED, dim=P.PCA_DIM, n_init=P.GMM_INIT, bic_q=range(1, 6)):
    """L2-normalise → PCA(dim) → GaussianMixture(q = 2, full). Returns (s ∈ {−1, +1}, info).
    Component order (hence the sign of s) is arbitrary; r_w does not depend on it."""
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    X = np.asarray(X, np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    Z = PCA(n_components=min(dim, X.shape[1], len(X) - 1), random_state=seed).fit_transform(X)
    gm = GaussianMixture(P.GMM_Q, covariance_type="full", n_init=n_init, random_state=seed).fit(Z)
    lab = gm.predict(Z)
    bic = {}
    for q in bic_q:
        bic[q] = float(GaussianMixture(q, covariance_type="full", n_init=2, random_state=seed).fit(Z).bic(Z))
    info = {"share_plus": float(lab.mean()), "bic": bic, "bic_best_q": int(min(bic, key=bic.get)),
            "mean_max_posterior": float(gm.predict_proba(Z).max(1).mean())}
    return np.where(lab == 1, 1, -1), info


def camp_axis_labels(d, X, seed=P.P2_SEED, dim=P.PCA_DIM):
    """Camp axis learned on the pre window (plan §6.1, change log 2026-12-20 '진영 축'); supersedes sense_labels.

    d: window rows (post, camp, naas_cd) and X their L1 vectors, same order. L2-normalise → PCA(dim) fitted on
    the pre rows → L2 logistic regression con vs dem (C = CLF_C, balanced class weights) in GroupKFold(CLF_FOLDS)
    by speaker on the pre rows. Pre rows get the decision value of the one fold model that did not see their
    speaker (out of fold); post rows get the mean decision value of the same fold models, so both windows are
    scored by models trained on the same amount of data. s = +1 (con-like) if the decision value > 0, else −1.
    Returns (s, info): info has the pre out-of-fold and post balanced accuracy of s against camp."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    X = np.asarray(X, np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    is_pre = d.post.to_numpy() == 0
    y = (d.camp.to_numpy() == "con").astype(int)
    ypre, spk = y[is_pre], d.naas_cd.to_numpy()[is_pre]
    if len(set(ypre)) < 2 or len(set(spk)) < P.CLF_FOLDS:
        raise ValueError("pre window needs both camps and ≥ CLF_FOLDS speakers")
    pca = PCA(n_components=min(dim, X.shape[1], int(is_pre.sum()) - 1), random_state=seed).fit(X[is_pre])
    Zpre, Zpost = pca.transform(X[is_pre]), pca.transform(X[~is_pre])
    f_pre, f_post = np.zeros(len(Zpre)), np.zeros(len(Zpost))
    for tr, te in GroupKFold(P.CLF_FOLDS).split(Zpre, ypre, spk):
        if len(set(ypre[tr])) < 2:
            raise ValueError("a training fold has one camp only")
        m = LogisticRegression(C=P.CLF_C, class_weight="balanced", max_iter=3000).fit(Zpre[tr], ypre[tr])
        f_pre[te] = m.decision_function(Zpre[te])
        if len(Zpost):
            f_post += m.decision_function(Zpost) / P.CLF_FOLDS
    f = np.empty(len(d))
    f[is_pre], f[~is_pre] = f_pre, f_post
    s = np.where(f > 0, 1, -1)
    ypost = y[~is_pre]
    info = {"n_pre": int(is_pre.sum()), "n_post": int((~is_pre).sum()),
            "pca_var": float(pca.explained_variance_ratio_.sum()),
            "bacc_pre_oof": float(balanced_accuracy_score(ypre, s[is_pre] > 0)),
            "bacc_post": (float(balanced_accuracy_score(ypost, s[~is_pre] > 0)) if len(set(ypost)) == 2 else None)}
    return s, info


def flip_with_axis(win, X):
    """win: window rows (index = row into X). Learn the camp axis on win, then fit_flip. Returns (fit, axis info,
    win with s)."""
    s, info = camp_axis_labels(win, X[win.index.to_numpy()])
    win = win.assign(s=s)
    return fit_flip(win), info, win


# ------------------------------------------------------------------ regression
def window_rows(df, flip):
    """Rows of ``df`` within flip ± 12 months, with ``post`` (0/1)."""
    (lo, mid), (_, hi) = P.windows(flip)
    d = df[(df.date >= lo) & (df.date < hi)].copy()
    d["post"] = (d.date >= mid).astype(int)
    return d


def strata_dummies(strata, min_n=P.MIN_STRATUM):
    """Dummy matrix for strata (rare → 'other'; reference = most frequent level). Returns (matrix, names)."""
    s = pd.Series(np.asarray(strata, dtype=object))
    vc = s.value_counts()
    s = s.where(s.map(vc) >= min_n, "other")
    vc = s.value_counts()
    levels = [l for l in vc.index[1:]]                    # vc.index[0] = reference (most frequent)
    M = np.stack([(s == l).to_numpy(float) for l in levels], 1) if levels else np.zeros((len(s), 0))
    return M, levels


def fit_flip(d, n_agq=P.GLMM_AGQ):
    """d: window rows with s, camp, post, stratum, naas_cd. Mixed logistic regression of §6 P2 → dict."""
    y = (d.s.to_numpy() > 0).astype(float)
    con = (d.camp.to_numpy() == "con").astype(float)
    post = d.post.to_numpy().astype(float)
    S, levels = strata_dummies(d.stratum.to_numpy())
    X = np.c_[np.ones(len(d)), con, post, con * post, S]
    m = RandomInterceptLogit(n_agq=n_agq, prior_sd=P.PRIOR_SD).fit(X, y, d.naas_cd.to_numpy())
    bc, bi = m.coef_[1], m.coef_[3]
    out = {"n": int(len(d)), "speakers": int(d.naas_cd.nunique()), "strata": len(levels) + 1,
           "share_plus": float(y.mean()), "beta_camp": float(bc), "se_camp": float(m.se_[1]),
           "beta_post": float(m.coef_[2]), "beta_camp_x_post": float(bi), "se_camp_x_post": float(m.se_[3]),
           "beta_camp_post_total": float(bc + bi),
           "se_camp_post_total": float(np.sqrt(max(m.cov_[1, 1] + m.cov_[3, 3] + 2 * m.cov_[1, 3], 0))),
           "sigma_speaker": m.sigma_, "converged": bool(m.converged),
           "r": float((bc + bi) / bc) if bc != 0 else float("nan")}
    from scipy.stats import norm
    out["p_camp_x_post"] = float(2 * norm.sf(abs(bi) / m.se_[3])) if m.se_[3] > 0 else float("nan")
    return out


def perm_camp_p(pre, n_perm=P.N_PERM, seed=P.P2_SEED):
    """Speaker-block permutation of the camp coefficient in the pre-flip window (statistic: penalised logit
    s ~ con + strata). Every speaker carries one camp label (its majority camp in the window); labels are
    shuffled across speakers. Two-sided p = (1 + #|β*| ≥ |β|) / (1 + n_perm)."""
    y = (pre.s.to_numpy() > 0).astype(float)
    S, _ = strata_dummies(pre.stratum.to_numpy())
    spk, g = np.unique(pre.naas_cd.to_numpy(), return_inverse=True)
    is_con = (pre.camp.to_numpy() == "con").astype(float)
    lab = (np.bincount(g, is_con, len(spk)) / np.bincount(g, minlength=len(spk))) > 0.5
    base = np.c_[np.ones(len(pre)), np.zeros(len(pre)), S]

    def stat(labels):
        base[:, 1] = labels[g]
        return logit(base, y, P.PRIOR_SD)[1]

    obs = stat(lab.astype(float))
    rng = np.random.default_rng(seed)
    perm = np.array([stat(rng.permutation(lab).astype(float)) for _ in range(n_perm)])
    return {"beta_obs": float(obs), "p": float((1 + np.sum(np.abs(perm) >= abs(obs))) / (1 + n_perm)),
            "speakers": int(len(spk)), "speakers_con": int(lab.sum())}


# ------------------------------------------------------------------ P2-비교: cross-flip classifier
def contexts(ids, pos, window=P.CLF_WINDOW):
    """Bag-of-context-ids (±window content tokens, excluding the occurrence itself and sentence pads) for each
    global position → scipy CSR matrix over the global vocabulary."""
    from scipy.sparse import csr_matrix
    rows, cols = [], []
    n = len(ids)
    for j, p in enumerate(pos):
        lo, hi = max(0, p - window), min(n, p + window + 1)
        c = np.r_[ids[lo:p], ids[p + 1:hi]]
        c = c[c >= 0]
        rows.append(np.full(len(c), j)); cols.append(c)
    r, c = (np.concatenate(rows), np.concatenate(cols)) if rows else (np.zeros(0, int), np.zeros(0, int))
    V = int(max(ids.max(), c.max() if len(c) else 0)) + 1
    return csr_matrix((np.ones(len(r)), (r, c)), shape=(len(pos), V))


def crossflip_classifier(d, ids, seed=P.P2_SEED):
    """d: window rows (with post, camp, naas_cd, pos). Train a camp classifier on the pre window, evaluate after.
    Balanced accuracy throughout; CV folds grouped by speaker."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    pre, post = d[d.post == 0], d[d.post == 1]
    Xpre, Xpost = contexts(ids, pre.pos.to_numpy()), contexts(ids, post.pos.to_numpy())
    keep = np.flatnonzero(np.asarray((Xpre > 0).sum(0)).ravel() >= P.CLF_MIN_DF)
    Xpre, Xpost = Xpre[:, keep], Xpost[:, keep]
    ypre, ypost = (pre.camp == "con").to_numpy().astype(int), (post.camp == "con").to_numpy().astype(int)

    def model():
        return LogisticRegression(C=P.CLF_C, class_weight="balanced", max_iter=3000)

    cv = []
    for tr, te in GroupKFold(P.CLF_FOLDS).split(Xpre, ypre, pre.naas_cd.to_numpy()):
        cv.append(balanced_accuracy_score(ypre[te], model().fit(Xpre[tr], ypre[tr]).predict(Xpre[te])))
    m = model().fit(Xpre, ypre)
    pred = m.predict(Xpost)
    new = ~post.naas_cd.isin(set(pre.naas_cd)).to_numpy()
    out = {"cv_pre": float(np.mean(cv)), "eligible": bool(np.mean(cv) >= P.CLF_MIN_CV),
           "post": float(balanced_accuracy_score(ypost, pred)), "n_pre": int(len(pre)), "n_post": int(len(post)),
           "features": int(len(keep)), "n_post_new_speakers": int(new.sum())}
    out["post_new_speakers"] = (float(balanced_accuracy_score(ypost[new], pred[new]))
                                if new.sum() and len(set(ypost[new])) == 2 else None)
    return out


# ------------------------------------------------------------------ L1 camp score for the rank agreement
def camp_prt(d, X, lo, hi, max_occ=P.PRT_MAX_OCC, seed=P.P2_SEED):
    """PRT between camps on the occurrences of one word in [lo, hi): ≤ max_occ per camp, seeded."""
    rng = np.random.default_rng(seed)
    sel = d[(d.date >= lo) & (d.date < hi)]
    parts = []
    for camp in ("con", "dem"):
        idx = sel.index[sel.camp == camp].to_numpy()
        if len(idx) > max_occ:
            idx = np.sort(rng.choice(idx, max_occ, replace=False))
        parts.append(X[idx].astype(np.float32))
    return prt(*parts) if all(len(p) for p in parts) else float("nan")


# ------------------------------------------------------------------ multiple testing
def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    m, run = len(order), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out


# ------------------------------------------------------------------ P4 time shape (plan §6.2)
def quarter_of(dates, flip):
    """Quarter index relative to ``flip``: 0 = [flip, flip + 3 months), −1 = the quarter before, …"""
    dt = pd.to_datetime(pd.Series(np.asarray(dates)))
    f = pd.Timestamp(flip)
    months = (dt.dt.year - f.year) * 12 + (dt.dt.month - f.month) - (dt.dt.day < f.day).astype(int)
    return np.floor_divide(months.to_numpy(), 3)


def quarterly_ms(d, flip, min_speakers=3):
    """d: rows with date, camp, naas_cd, s. m_s per quarter (plan §5.3): speaker means → camp means of speakers →
    (m_con − m_dem)/2. Quarters with < min_speakers in a camp are dropped."""
    t = d.assign(q=quarter_of(d.date, flip))
    sp = t.groupby(["q", "camp", "naas_cd"]).s.mean().reset_index()
    g = sp.groupby(["q", "camp"]).s.agg(["mean", "size"]).unstack("camp")
    g = g[(g["size"].get("con", 0) >= min_speakers) & (g["size"].get("dem", 0) >= min_speakers)]
    out = pd.DataFrame({"q": g.index.to_numpy(), "m_s": ((g["mean"]["con"] - g["mean"]["dem"]) / 2).to_numpy(),
                        "speakers_con": g["size"]["con"].to_numpy(), "speakers_dem": g["size"]["dem"].to_numpy()})
    return out.reset_index(drop=True)


def step_vs_delay(q, m, bic_margin=6.0):
    """Constant vs step at q = 0 vs delayed step at q = τ (1 ≤ τ ≤ last post quarter − 1, so ≥ 2 quarters after
    the step). Gaussian BIC = n ln(RSS/n) + k ln n."""
    q, m = np.asarray(q), np.asarray(m, float)
    n = len(m)

    def bic(rss, k):
        return float(n * np.log(max(rss, 1e-300) / n) + k * np.log(n))

    def step_rss(at):
        a = q >= at
        return float(((m[a] - m[a].mean()) ** 2).sum() + ((m[~a] - m[~a].mean()) ** 2).sum()), float(m[a].mean() - m[~a].mean())

    b_const = bic(float(((m - m.mean()) ** 2).sum()), 2)
    rss0, jump0 = step_rss(0)
    b_step = bic(rss0, 3)
    taus = [t for t in range(1, int(q.max())) if (q >= t).sum() >= 2]
    if not taus:
        return {"n": n, "bic_const": b_const, "bic_step": b_step, "jump_step": jump0, "tau": None, "verdict": "step"}
    fits = {t: step_rss(t) for t in taus}
    tau = min(fits, key=lambda t: fits[t][0])
    b_delay = bic(fits[tau][0], 4)
    d = b_step - b_delay
    verdict = "step" if d <= bic_margin else ("indistinguishable" if tau == taus[-1] else "delay")
    return {"n": n, "bic_const": b_const, "bic_step": b_step, "bic_delay": b_delay, "delta_bic": float(d),
            "tau": int(tau), "tau_max": int(taus[-1]), "jump_step": jump0, "jump_delay": fits[tau][1], "verdict": verdict}


# ------------------------------------------------------------------ P3 event symmetry (plan §6.3)
def speaker_ms(d):
    """m_s of rows d (s, camp, naas_cd): speaker means → camp means → (m_con − m_dem)/2."""
    sp = d.groupby(["camp", "naas_cd"]).s.mean()
    return float((sp.get("con", pd.Series(dtype=float)).mean() - sp.get("dem", pd.Series(dtype=float)).mean()) / 2)


def _boot_ms(d, rng, n_boot):
    """Speaker-block bootstrap of speaker_ms: speakers resampled with replacement within each camp."""
    sp = d.groupby(["camp", "naas_cd"]).s.mean()
    c, m = sp.get("con").to_numpy(), sp.get("dem").to_numpy()
    bc = c[rng.integers(0, len(c), (n_boot, len(c)))].mean(1)
    bm = m[rng.integers(0, len(m), (n_boot, len(m)))].mean(1)
    return (bc - bm) / 2


def event_delta(d, X, event, n_boot=P.P3_BOOT, seed=P.P2_SEED, windows=None, min_speakers=0):
    """d: one word's rows (date, camp, naas_cd), X their vectors. Camp axis learned on [axis_start, pre_start)
    (out of fold there, unused), event rows scored by the mean of the fold models. Δm_s = m_s(after) − m_s(before)
    with a speaker-block bootstrap. Returns (summary dict, bootstrap Δ array)."""
    a0, pre, post = windows or P.event_windows(event)
    sel = (d.date >= a0) & (d.date < post)
    t = d[sel].copy()
    t["post"] = (t.date >= pre).astype(int)                     # 'post' = the scored rows (event windows)
    s, info = camp_axis_labels(t, X[np.flatnonzero(sel.to_numpy())])
    t["s"] = s
    before = t[(t.date >= pre) & (t.date < event)]
    after = t[t.date >= event]
    for part in (before, after):
        n = part.groupby("camp").naas_cd.nunique()
        if min(n.get("con", 0), n.get("dem", 0)) < max(min_speakers, 1):
            raise ValueError(f"fewer than {max(min_speakers, 1)} speakers of a camp in an event window")
    rng = np.random.default_rng([seed, int(event.replace("-", ""))])
    boot = _boot_ms(after, rng, n_boot) - _boot_ms(before, rng, n_boot)
    out = {"axis": info, "m_s_before": speaker_ms(before), "m_s_after": speaker_ms(after),
           "n_before": int(len(before)), "n_after": int(len(after)),
           "speakers_before": before.groupby("camp").naas_cd.nunique().to_dict(),
           "speakers_after": after.groupby("camp").naas_cd.nunique().to_dict()}
    out["delta"] = out["m_s_after"] - out["m_s_before"]
    out["delta_ci90"] = [float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95))]
    return out, boot


def tost_sum(boot_a, boot_b, real, margin=P.P3_MARGIN):
    """Mirror test Δa + Δb = 0: TOST with ±margin on the bootstrap of the sum (independent events).
    Equivalent at α = 0.05 iff the 90% interval lies inside (−margin, margin)."""
    b = boot_a + boot_b
    lo, hi = float(np.quantile(b, 0.05)), float(np.quantile(b, 0.95))
    p = max(float(np.mean(b <= -margin)), float(np.mean(b >= margin)))
    return {"sum": real, "ci90": [lo, hi], "p_tost": p, "equivalent": bool(-margin < lo and hi < margin),
            "asymmetry": abs(real)}
