"""P2 field-reversal machinery (src/assembly/fieldrev.py) on simulated occurrences with a known answer."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from assembly import fieldrev as FR  # noqa: E402
from assembly import plan as P  # noqa: E402


def simulate(reverse, n_spk=80, per=25, seed=0, H=32):
    """Speakers of both camps speak around F1. Sense +1 is used more by con before the flip; after it, by dem
    (reverse=True) or still by con (reverse=False). Embeddings: two sense centres + noise. Context ids carry the
    sense too (ids 1–20 for sense +1, 21–40 for sense −1) so the classifier has something to read."""
    rng = np.random.default_rng(seed)
    lo, mid, hi = "2016-05-10", "2017-05-10", "2018-05-10"
    days = pd.date_range(lo, hi, inclusive="left").strftime("%Y-%m-%d").to_numpy()
    rows = []
    for i in range(n_spk):
        camp = "con" if i % 2 else "dem"
        b = rng.normal(0, 0.5)
        for _ in range(per):
            date = days[rng.integers(len(days))]
            post = date >= mid
            sign = 1 if camp == "con" else -1
            if post and reverse:
                sign = -sign
            p = 1 / (1 + np.exp(-(1.2 * sign + b)))
            rows.append({"date": date, "camp": camp, "naas_cd": f"S{i}", "stratum": f"c{rng.integers(3)}",
                         "s": 1 if rng.random() < p else -1})
    d = pd.DataFrame(rows)
    centres = rng.normal(0, 1, (2, H))
    X = centres[(d.s.to_numpy() > 0).astype(int)] + rng.normal(0, 0.8, (len(d), H))
    ids = np.full(len(d) * 21, -1, dtype=np.int32)
    for j, s in enumerate(d.s):
        base = 1 if s > 0 else 21
        ids[j * 21:(j + 1) * 21] = rng.integers(base, base + 20, 21)
    d["pos"] = np.arange(len(d)) * 21 + 10
    return d, X, ids


def test_sense_labels_recover_planted_senses():
    d, X, _ = simulate(reverse=False)
    s, info = FR.sense_labels(X)
    agree = np.mean(s == d.s.to_numpy())
    assert max(agree, 1 - agree) > 0.95
    assert info["bic_best_q"] >= 2


def test_r_sign_follows_reversal():
    for reverse, sign in ((True, -1), (False, 1)):
        d, _, _ = simulate(reverse=reverse, seed=1)
        f = FR.fit_flip(FR.window_rows(d, "2017-05-10"))
        assert np.sign(f["r"]) == sign, f
        flipped = d.assign(s=-d.s)                         # the sense label's sign is arbitrary
        g = FR.fit_flip(FR.window_rows(flipped, "2017-05-10"))
        assert abs(g["r"] - f["r"]) < 1e-3


def test_permutation_p_detects_camp_split_and_not_noise():
    d, _, _ = simulate(reverse=False, seed=2)
    pre = FR.window_rows(d, "2017-05-10")
    assert FR.perm_camp_p(pre[pre.post == 0], n_perm=199)["p"] < 0.05
    rng = np.random.default_rng(3)
    null = pre[pre.post == 0].assign(s=rng.choice([-1, 1], (pre.post == 0).sum()))
    assert FR.perm_camp_p(null, n_perm=199)["p"] > 0.01


def test_classifier_drops_below_half_after_reversal():
    d, _, ids = simulate(reverse=True, seed=4)
    c = FR.crossflip_classifier(FR.window_rows(d, "2017-05-10"), ids)
    assert c["cv_pre"] > 0.55 and c["post"] < 0.5
    d, _, ids = simulate(reverse=False, seed=4)
    c = FR.crossflip_classifier(FR.window_rows(d, "2017-05-10"), ids)
    assert c["post"] > 0.55


def test_camp_prt_zero_for_identical_camps():
    d, X, _ = simulate(reverse=False, seed=5)
    X2 = np.zeros_like(X)
    X2[:] = X[0]
    assert abs(FR.camp_prt(d, X2, "2016-05-10", "2018-05-10")) < 1e-9


def test_strata_dummies_pool_rare_levels():
    M, levels = FR.strata_dummies(np.array(["a"] * 50 + ["b"] * 30 + ["c"] * 5 + ["d"] * 5))
    # c, d (5 each < 20) pool into "other", which is a level of its own; "a" (most frequent) is the reference
    assert levels == ["b", "other"] and M.shape == (90, 2) and M[:, 1].sum() == 10


def test_holm():
    adj = FR.holm([0.01, 0.04, np.nan, 0.03])
    assert np.allclose(adj[[0, 1, 3]], [0.03, 0.06, 0.06]) and np.isnan(adj[2])


def test_placebo_dates_follow_plan():
    assert len(P.placebo_dates()) == 38 and len(P.placebo_dates(P.F1_DATA_END)) == 25


# ------------------------------------------------------------------ camp axis (plan §6.1, change log '진영 축')
def test_camp_axis_sign_follows_reversal():
    for reverse, sign in ((True, -1), (False, 1)):
        d, X, _ = simulate(reverse=reverse, seed=6)
        fit, info, win = FR.flip_with_axis(FR.window_rows(d, "2017-05-10"), X)
        assert info["bacc_pre_oof"] > 0.6
        assert fit["beta_camp"] > 0                       # s = +1 means con-like: the sign is identified
        assert np.sign(fit["r"]) == sign, fit
        assert (info["bacc_post"] < 0.5) == reverse
        assert FR.perm_camp_p(win[win.post == 0], n_perm=199)["p"] < 0.05


def test_camp_axis_does_not_learn_speaker_identity():
    """Each speaker has its own embedding centre but camp carries no signal: grouped folds must keep the
    out-of-fold accuracy near 0.5 (row-level folds would read the speaker and score high)."""
    rng = np.random.default_rng(7)
    d, _, _ = simulate(reverse=False, seed=7)
    spk = d.naas_cd.str[1:].astype(int).to_numpy()
    X = rng.normal(0, 1.5, (spk.max() + 1, 32))[spk] + rng.normal(0, 0.5, (len(d), 32))
    win = FR.window_rows(d, "2017-05-10")
    s, info = FR.camp_axis_labels(win, X[win.index.to_numpy()])
    assert abs(info["bacc_pre_oof"] - 0.5) < 0.1, info
    pre = win.assign(s=s)
    assert FR.perm_camp_p(pre[pre.post == 0], n_perm=199)["p"] > 0.01


def test_camp_axis_rejects_one_camp_window():
    d, X, _ = simulate(reverse=False, seed=8)
    win = FR.window_rows(d[d.camp == "con"], "2017-05-10")
    try:
        FR.camp_axis_labels(win, X[win.index.to_numpy()])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# ------------------------------------------------------------------ P4 (plan §6.2)
def test_quarter_of():
    q = FR.quarter_of(["2017-05-09", "2017-05-10", "2017-08-09", "2017-08-10", "2017-02-10", "2017-02-09"], "2017-05-10")
    assert list(q) == [-1, 0, 0, 1, -1, -2]


def test_quarterly_ms_speaker_weighted():
    rows = [("2017-06-01", "con", "A", 1)] * 10 + [("2017-06-01", "con", "B", -1)] * 1 \
        + [("2017-06-01", "con", "C", 1)] + [("2017-06-01", "dem", x, -1) for x in "DEF"]
    d = pd.DataFrame(rows, columns=["date", "camp", "naas_cd", "s"])
    out = FR.quarterly_ms(d, "2017-05-10")
    assert np.isclose(out.m_s[0], ((1 - 1 + 1) / 3 - (-1)) / 2)   # 10 rows of A count once


def test_step_vs_delay_recovers_shape():
    rng = np.random.default_rng(0)
    q = np.arange(-4, 20)
    step = np.where(q >= 0, -0.3, 0.3) + rng.normal(0, 0.05, len(q))
    assert FR.step_vs_delay(q, step)["verdict"] == "step"
    delay = np.where(q >= 6, -0.3, 0.3) + rng.normal(0, 0.05, len(q))
    r = FR.step_vs_delay(q, delay)
    assert r["verdict"] == "delay" and r["tau"] == 6


# ------------------------------------------------------------------ P3 (plan §6.3)
def test_event_windows():
    a0, pre, post = P.event_windows("2019-08-09")
    assert (a0, pre, post) == ("2018-06-14", "2019-06-14", "2019-11-01")


def test_event_delta_and_tost():
    """Camp-split usage that grows after the event by +0.3 in m_s for event A and shrinks by the same for B."""
    rng = np.random.default_rng(9)

    def make(event, shift):
        a0, pre, post = P.event_windows(event)
        days = pd.date_range(a0, post, inclusive="left").strftime("%Y-%m-%d").to_numpy()
        rows, Xs = [], []
        centre = rng.normal(0, 1, 16)
        for i in range(120):
            camp = "con" if i % 2 else "dem"
            for _ in range(20):
                date = days[rng.integers(len(days))]
                p = 0.7 if camp == "con" else 0.3
                if date >= event:
                    p = np.clip(p + (shift if camp == "con" else -shift), 0.02, 0.98)
                s = 1 if rng.random() < p else -1
                rows.append({"date": date, "camp": camp, "naas_cd": f"S{i}"})
                Xs.append(s * centre + rng.normal(0, 0.7, 16))
        return pd.DataFrame(rows), np.array(Xs)

    da, Xa = make("2019-08-09", 0.15)
    db, Xb = make("2022-04-10", -0.15)
    ra, ba = FR.event_delta(da, Xa, "2019-08-09", n_boot=500)
    rb, bb = FR.event_delta(db, Xb, "2022-04-10", n_boot=500)
    assert ra["delta"] > 0.1 and rb["delta"] < -0.1
    t = FR.tost_sum(ba, bb, ra["delta"] + rb["delta"], margin=0.15)
    assert abs(t["sum"]) < 0.1 and t["ci90"][0] < t["sum"] < t["ci90"][1]
