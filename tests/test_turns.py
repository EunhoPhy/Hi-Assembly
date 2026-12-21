"""Turn-order coupling (src/assembly/turns.py): influence is time-asymmetric, topic drift is not."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from assembly import turns as T  # noqa: E402


def simulate(J=0.0, drift=0.0, n_meet=300, per=30, seed=0, kind="rw"):
    """Meetings of 10 speakers (5 per camp). f_j = 0.3η + J·(mean of the last 5 same-camp others) + w_camp(j) + ε,
    w_camp a camp-specific random walk over the turns (topic drift, sd ``drift`` per step)."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_meet):
        hist = {"con": [], "dem": []}
        rho = 0.9                                          # kind "ar": stationary AR(1), time-reversible
        w = ({c: rng.normal(0, drift / np.sqrt(1 - rho ** 2)) for c in ("con", "dem")} if kind == "ar"
             else {"con": 0.0, "dem": 0.0})
        for j in range(per):
            i = int(rng.integers(10))
            camp = "con" if i < 5 else "dem"
            for c in w:
                w[c] = (rho * w[c] if kind == "ar" else w[c]) + rng.normal(0, drift)
            others = [v for s_, v in hist[camp] if s_ != i][-5:]
            f = (0.3 if camp == "con" else -0.3) + J * (np.mean(others) if others else 0) + w[camp] + rng.normal(0, 1)
            hist[camp].append((i, f))
            rows.append({"conf": m, "seq": j, "k": 0, "naas_cd": f"S{m % 7}_{i}", "camp": camp, "f": f})
    return pd.DataFrame(rows)


def test_features_exclude_own_speaker_and_respect_order():
    d = pd.DataFrame({"conf": 1, "seq": [1, 2, 3, 4], "k": 0, "naas_cd": ["A", "B", "A", "C"],
                      "camp": ["con", "con", "con", "dem"], "f": [1.0, 2.0, 3.0, 4.0]})
    t = T.turn_features(d, "f")
    assert t.lag_same.tolist() == [0, 1.0, 2.0, 0] and t.has_lag_same.tolist() == [0, 1, 1, 0]
    assert t.lead_same.tolist() == [2.0, 3.0, 0, 0]               # A's later own use (seq 3) is excluded for seq 1
    assert t.own_prior.tolist() == [0, 0, 1.0, 0] and t.lag_other.tolist() == [0, 0, 0, 2.0]


def test_influence_is_detected():
    r = T.fit_turns(T.turn_features(simulate(J=0.4, seed=1), "f"), "f")
    assert r["J"] - 2 * r["se_J"] > 0, r


def test_reversible_topic_drift_is_not_coupling():
    r = T.fit_turns(T.turn_features(simulate(J=0.0, drift=0.15, seed=2, kind="ar"), "f"), "f")
    assert abs(r["J"]) < 2.5 * r["se_J"], r


def test_estimator_is_odd_under_time_reversal():
    """A random-walk drift (divergence growing over the meeting) is not time-reversible and does bias J
    (plan §8.3, change log): reversing every meeting flips J exactly, and reversing half removes the bias."""
    d = simulate(J=0.0, drift=0.3, seed=2)
    fwd = T.fit_turns(T.turn_features(d, "f"), "f")["J"]
    rev = T.fit_turns(T.turn_features(d.assign(seq=30 - d.seq), "f"), "f")["J"]
    assert fwd > 0 and np.isclose(fwd, -rev)
