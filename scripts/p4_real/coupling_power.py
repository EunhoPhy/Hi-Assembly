"""Power of the coupling tests at the real data's structure (docs/ANALYSIS_PLAN.md §8.2; exploratory).

    python scripts/p4_real/coupling_power.py [--workers 4]     # light: no vectors, only the occurrence table

The rows (speaker, camp, quarter, stratum) of three real words are kept; s is simulated from a kinetic Ising
H = 0.2η + 0.1ηg(t) + λη m_s(t−1) + c(t) + u_i and flipped with probability ε. Method A (logistic lagged
regression, §8.1) and method B (state-space AR(1) with known noise, §8.2) are scored on each draw.
→ results/real/coupling_power.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from assembly import coupling as C  # noqa: E402
from assembly import plan as P  # noqa: E402

WORDS = ("책임", "공정", "협치")
LAMBDAS = (0.0, 0.5, 1.0)
EPS = (0.0, 0.3)
REPS = 15


def simulate_s(d, lam, eps, rng, beta=0.2, alpha=0.1, sd_c=0.2, sd_u=0.5):
    q = C.quarter_id(d.date)
    eta = np.where(d.camp.to_numpy() == "con", 1, -1)
    g = C.government(d.date)
    spk, si = np.unique(d.naas_cd.to_numpy(), return_inverse=True)
    u = rng.normal(0, sd_u, len(spk))
    s = np.zeros(len(d), dtype=int)
    ms = 0.0
    for t in np.unique(q):
        j = np.flatnonzero(q == t)
        H = beta * eta[j] + alpha * eta[j] * g[j] + lam * eta[j] * ms + rng.normal(0, sd_c) + u[si[j]]
        s[j] = np.where(rng.random(len(j)) < 1 / (1 + np.exp(-2 * H)), 1, -1)
        t_ = pd.DataFrame({"camp": d.camp.to_numpy()[j], "spk": si[j], "s": s[j]})
        sp = t_.groupby(["camp", "spk"]).s.mean().groupby("camp").mean()
        if {"con", "dem"} <= set(sp.index):
            ms = (sp["con"] - sp["dem"]) / 2
    flip = rng.random(len(d)) < eps
    return np.where(flip, -s, s)


def _one(args):
    w, d, lam, eps, rep = args
    rng = np.random.default_rng([P.P2_SEED, int(lam * 10), int(eps * 10), rep, WORDS.index(w)])
    obs = d.assign(s=simulate_s(d, lam, eps, rng))
    out = {"word": w, "lambda": lam, "eps": eps, "rep": rep}
    try:
        a = C.fit_word(C.add_lag(obs))
        out.update({"A_detect": a["coupling"], "A_lambda": a["lambda"]})
    except Exception as e:
        out["A_error"] = repr(e)
    try:
        b = C.kalman_ar1(C.quarterly_series(obs))
        out.update({"B_detect": b["phi_ci95"][0] > 0, "B_phi": b["phi"], "B_ci": b["phi_ci95"]})
    except Exception as e:
        out["B_error"] = repr(e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    occ = pd.read_csv(ROOT / "data" / "lm" / "real" / "occ.csv.gz", dtype={"naas_cd": str},
                      usecols=["word", "date", "camp", "naas_cd", "stratum"])
    data = {w: occ[occ.word == w].reset_index(drop=True) for w in WORDS}
    jobs = [(w, data[w], lam, eps, r) for w, lam, eps, r in itertools.product(WORDS, LAMBDAS, EPS, range(REPS))]
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, jobs)):
            rows.append(r)
            if i % 20 == 0:
                print(f"  {i + 1}/{len(jobs)}; {time.time() - t0:.0f}s", flush=True)
    t = pd.DataFrame(rows)
    summ = (t.groupby(["word", "eps", "lambda"])
             .agg(n=("rep", "size"), A_detect=("A_detect", "mean"), A_lambda=("A_lambda", "mean"),
                  B_detect=("B_detect", "mean"), B_phi=("B_phi", "mean")).reset_index())
    out = {"plan": "docs/ANALYSIS_PLAN.md §8.2 (exploratory)", "words": list(WORDS),
           "rows_per_word": {w: len(data[w]) for w in WORDS}, "summary": summ.to_dict(orient="records"),
           "draws": rows, "seconds": round(time.time() - t0)}
    (ROOT / "results" / "real" / "coupling_power.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(summ.to_string(index=False), f"\n→ results/real/coupling_power.json; {out['seconds']}s")


if __name__ == "__main__":
    main()
