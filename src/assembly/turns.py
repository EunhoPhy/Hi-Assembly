"""Turn-order coupling inside meetings (docs/ANALYSIS_PLAN.md §8.3). Exploratory.

Within a meeting, does a speaker follow the usage of the occurrences *before* theirs more than they resemble the
occurrences *after* theirs? Influence (coupling) is asymmetric in time; topic drift inside the meeting is not.

    t = turn_features(d, "f")          # lag/lead means of the other speakers' scores, per camp, + own prior
    r = fit_turns(t, "f")              # within (meeting × camp) OLS, meeting-clustered SE, J and K indicators
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K_LAST = 5
FEATS = ["lag_same", "lag_other", "lead_same", "lead_other", "own_prior", "own_next"]


def _nearest(entries, spk, k):
    """Mean of the values of the last k entries (spk_, val) whose speaker is not ``spk`` (entries newest last)."""
    out = []
    for s_, v in reversed(entries):
        if s_ != spk:
            out.append(v)
            if len(out) == k:
                break
    return (float(np.mean(out)), 1.0) if out else (0.0, 0.0)


def turn_features(d, col, k=K_LAST):
    """d: one word's occurrences with conf, seq, k (occurrence index in the speech), naas_cd, camp, ``col``.
    Adds lag_/lead_ same/other (mean over the k nearest occurrences of other speakers of that camp before/after,
    0 if none) with has_* indicators, and own_prior / own_next (mean of the speaker's own earlier / later
    occurrences in the meeting; both, so that the design is symmetric in time)."""
    d = d.sort_values(["conf", "seq", "k"], kind="stable").reset_index(drop=True)
    n = len(d)
    F = {c: np.zeros(n) for c in FEATS}
    H = {c: np.zeros(n) for c in FEATS}
    conf, camp, spk, val = d.conf.to_numpy(), d.camp.to_numpy(), d.naas_cd.to_numpy(), d[col].to_numpy(float)
    starts = np.flatnonzero(np.r_[True, conf[1:] != conf[:-1]])
    ends = np.r_[starts[1:], n]
    for a, b in zip(starts, ends):
        before = {"con": [], "dem": []}
        own = {}
        for j in range(a, b):
            c, o = camp[j], ("dem" if camp[j] == "con" else "con")
            F["lag_same"][j], H["lag_same"][j] = _nearest(before[c], spk[j], k)
            F["lag_other"][j], H["lag_other"][j] = _nearest(before[o], spk[j], k)
            sm, cnt = own.get(spk[j], (0.0, 0))
            if cnt:
                F["own_prior"][j], H["own_prior"][j] = sm / cnt, 1.0
            own[spk[j]] = (sm + val[j], cnt + 1)
            before[c].append((spk[j], val[j]))
        after = {"con": [], "dem": []}
        own = {}
        for j in range(b - 1, a - 1, -1):
            c, o = camp[j], ("dem" if camp[j] == "con" else "con")
            sm, cnt = own.get(spk[j], (0.0, 0))
            if cnt:
                F["own_next"][j], H["own_next"][j] = sm / cnt, 1.0
            own[spk[j]] = (sm + val[j], cnt + 1)
            F["lead_same"][j], H["lead_same"][j] = _nearest(after[c], spk[j], k)
            F["lead_other"][j], H["lead_other"][j] = _nearest(after[o], spk[j], k)
            after[c].append((spk[j], val[j]))
    for c in FEATS:
        d[c] = F[c]
        d[f"has_{c}"] = H[c]
    return d


def fit_turns(t, col):
    """OLS of ``col`` on the features with (meeting × camp) fixed effects (within transformation), SE clustered by
    meeting. J indicator = b(lag_same) − b(lead_same); K indicator = b(lag_other) − b(lead_other)."""
    names = FEATS + [f"has_{c}" for c in FEATS]
    grp = t.conf.astype(str).str.cat(t.camp, sep="|")
    size = grp.map(grp.value_counts())
    t = t[size.to_numpy() > 1]
    grp = grp[size > 1]
    Y = t[col].to_numpy(float)
    X = t[names].to_numpy(float)
    gm = pd.DataFrame(np.c_[Y, X], index=grp.to_numpy()).groupby(level=0).transform("mean").to_numpy()
    y, Xd = Y - gm[:, 0], X - gm[:, 1:]
    keep = Xd.std(0) > 1e-12
    Xd, names_k = Xd[:, keep], [nm for nm, k_ in zip(names, keep) if k_]
    XtX_i = np.linalg.pinv(Xd.T @ Xd)
    b = XtX_i @ Xd.T @ y
    e = y - Xd @ b
    _, g = np.unique(t.conf.astype(str).to_numpy(), return_inverse=True)
    U = np.zeros((g.max() + 1, Xd.shape[1]))
    np.add.at(U, g, Xd * e[:, None])
    G = g.max() + 1
    V = XtX_i @ (U.T @ U) @ XtX_i * G / max(G - 1, 1)
    idx = {nm: i for i, nm in enumerate(names_k)}
    out = {"n": int(len(t)), "meetings": int(G), "coef": {nm: float(b[i]) for nm, i in idx.items()},
           "se": {nm: float(np.sqrt(V[i, i])) for nm, i in idx.items()}}
    for key, (lag, lead) in (("J", ("lag_same", "lead_same")), ("K", ("lag_other", "lead_other"))):
        if lag in idx and lead in idx:
            i, j = idx[lag], idx[lead]
            out[key] = float(b[i] - b[j])
            out[f"se_{key}"] = float(np.sqrt(max(V[i, i] + V[j, j] - 2 * V[i, j], 0)))
    return out
