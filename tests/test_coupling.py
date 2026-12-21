"""Camp-level coupling test (src/assembly/coupling.py) on simulated kinetic Ising data with known λ."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from assembly import coupling as C  # noqa: E402


def simulate(lam, seed=0, n_spk=40, per=8, years=range(2016, 2024), shock=0.0, habit=0.0):
    """Quarterly kinetic Ising: H = 0.15 η + λ η m_s(t−1) + c(t) (+ per-speaker habit u_i). s drawn with
    P(+1) = 1/(1 + e^{−2H})."""
    rng = np.random.default_rng(seed)
    u = rng.normal(0, habit, n_spk)
    rows, ms = [], 0.0
    for y in years:
        for qq in range(4):
            c = rng.normal(0, shock)
            con, dem = [], []
            for i in range(n_spk):
                eta = 1 if i % 2 else -1
                H = 0.15 * eta + lam * eta * ms + c + u[i]
                for _ in range(per):
                    s = 1 if rng.random() < 1 / (1 + np.exp(-2 * H)) else -1
                    rows.append({"date": f"{y}-{3 * qq + 1:02d}-15", "camp": "con" if eta > 0 else "dem",
                                 "naas_cd": f"S{i}", "stratum": "x", "s": s})
                    (con if eta > 0 else dem).append(s)
            ms = (np.mean(con) - np.mean(dem)) / 2
    return pd.DataFrame(rows)


def test_quarter_and_government():
    assert list(C.quarter_id(["2017-01-01", "2017-03-31", "2017-04-01"])) == [8068, 8068, 8069]
    assert list(C.government(["2017-05-09", "2017-05-10", "2022-05-09", "2022-05-10"])) == [1, -1, -1, 1]


def test_lag_leaves_speaker_out():
    d = pd.DataFrame({"date": ["2017-01-10"] * 8 + ["2017-04-10"],
                      "camp": ["con"] * 4 + ["dem"] * 4 + ["con"],
                      "naas_cd": ["A", "B", "C", "D", "E", "F", "G", "H", "A"],
                      "stratum": "x", "s": [1, 1, 1, -1, -1, -1, -1, 1, 1]})
    out = C.add_lag(d)
    # previous quarter without A: con mean (1 + 1 − 1)/3 = 1/3, dem mean (−1 −1 −1 + 1)/4 = −1/2
    assert len(out) == 1 and np.isclose(out.z[0], (1 / 3 + 1 / 2) / 2)


def test_recovers_coupling_and_rejects_none():
    on = C.fit_word(C.add_lag(simulate(0.9, seed=1)))
    off = C.fit_word(C.add_lag(simulate(0.0, seed=2)))
    assert on["coupling"] and on["lambda"] > 0.4, on
    assert not off["coupling"], off                     # interval coverage under λ = 0: test_null_coverage


def test_speaker_habits_are_not_coupling():
    off = C.fit_word(C.add_lag(simulate(0.0, seed=3, habit=0.5)))
    assert not off["coupling"], off


def test_null_coverage():
    """Under λ = 0 the 95% interval covers 0 in most of a handful of seeds (two-way clustered SE)."""
    cover = 0
    for seed in range(10, 20):
        r = C.fit_word(C.add_lag(simulate(0.0, seed=seed, shock=0.1)))
        cover += r["lambda_ci95"][0] < 0 < r["lambda_ci95"][1]
    assert cover >= 8


# ------------------------------------------------------------------ §8.2
def _ar1_series(phi, n=32, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    th, m = 0.1, []
    for _ in range(n):
        th = 0.05 + phi * th + rng.normal(0, 0.08)
        m.append(th + rng.normal(0, noise))
    q = np.arange(8065, 8065 + n)
    return pd.DataFrame({"q": q, "m": m, "v": noise ** 2, "g": C.quarter_g(q)})


def test_kalman_recovers_phi_under_noise():
    cover = pos = 0
    for seed in range(5):
        r = C.kalman_ar1(_ar1_series(0.7, n=120, noise=0.08, seed=seed))
        cover += r["phi_ci95"][0] < 0.7 < r["phi_ci95"][1]
        pos += r["phi_ci95"][0] > 0
    assert cover >= 4 and pos >= 4
    r0 = C.kalman_ar1(_ar1_series(0.0, n=120, noise=0.08, seed=7))
    assert r0["phi_ci95"][0] < 0 < r0["phi_ci95"][1], r0


def test_quarterly_series_variance():
    d = simulate(0.0, seed=4)
    s = C.quarterly_series(d)
    assert len(s) == 32 and (s.v > 0).all() and s.m.abs().max() < 1


def test_pool_dl():
    mu, se, tau2 = C.pool_dl([0.1, 0.3, 0.2], [0.1, 0.1, 0.1])
    assert np.isclose(mu, 0.2) and tau2 == 0.0 and np.isclose(se, 0.1 / np.sqrt(3))
