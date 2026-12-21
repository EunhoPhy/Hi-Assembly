"""State-space coupling estimate on the real words, ±1 and continuous scores, pooled (docs/ANALYSIS_PLAN.md §8.2;
exploratory).

    python scripts/p4_real/coupling_ss.py        # main environment; one word's vectors at a time

Per word: one camp axis over the whole period (out of fold by speaker, as §8.1); quarterly m (speaker means →
camp means) of s (±1, method B) and of the decision value (continuous, method C), each with its sampling variance;
AR(1) state space with known noise; φ and its profile 95% interval. DerSimonian–Laird pooling over concepts and
over controls. → results/real/coupling_ss.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "p4_real"))
from assembly import coupling as C  # noqa: E402

REAL = ROOT / "data" / "lm" / "real"
RES = ROOT / "results" / "real"


def main():
    from scipy.stats import norm
    from p2_analysis import classes
    t0 = time.time()
    cls, _ = classes()
    occ = pd.read_csv(REAL / "occ.csv.gz", dtype={"naas_cd": str})
    X = np.load(REAL / "emb_last.npy", mmap_mode="r")
    out = {"plan": "docs/ANALYSIS_PLAN.md §8.2 (exploratory)", "words": {}}
    for w, idx in occ.groupby("word", sort=False).indices.items():
        d = occ.iloc[idx].reset_index(drop=True)
        s, bacc, f = C.axis_oof_all(d, np.asarray(X[idx]), return_score=True)
        d = d.assign(s=s, f=f)
        r = {"class": cls[w], "axis_bacc_oof": bacc}
        for key, col in (("B_pm1", "s"), ("C_cont", "f")):
            try:
                r[key] = C.kalman_ar1(C.quarterly_series(d, col))
            except Exception as e:                                  # recorded, never silently dropped
                r[key] = {"error": repr(e)}
        out["words"][w] = r
        b, c = r["B_pm1"], r["C_cont"]
        print(f"  {w:<6} {cls[w]:<17} B φ={b.get('phi', np.nan):+.2f} {b.get('phi_ci95')}  "
              f"C φ={c.get('phi', np.nan):+.2f} {c.get('phi_ci95')}; {time.time() - t0:.0f}s", flush=True)
    pooled = {}
    for key in ("B_pm1", "C_cont"):
        for grp in ("concepts", "controls"):
            ws = [w for w, v in out["words"].items() if "phi" in v[key] and not v[key]["ci_at_bound"]
                  and (v["class"] == "control") == (grp == "controls")]
            est = [out["words"][w][key]["phi"] for w in ws]
            se = [(out["words"][w][key]["phi_ci95"][1] - out["words"][w][key]["phi_ci95"][0]) / 3.92 for w in ws]
            mu, sd, tau2 = C.pool_dl(est, se)
            pooled[f"{key}|{grp}"] = {"n": len(ws), "phi": mu, "se": sd, "ci95": [mu - 1.96 * sd, mu + 1.96 * sd],
                                      "tau2": tau2, "excluded_at_bound": sum(
                                          1 for v in out["words"].values() if "phi" in v[key] and v[key]["ci_at_bound"]
                                          and (v["class"] == "control") == (grp == "controls"))}
        a, b = pooled[f"{key}|concepts"], pooled[f"{key}|controls"]
        z = (a["phi"] - b["phi"]) / np.hypot(a["se"], b["se"])
        pooled[f"{key}|concepts_minus_controls"] = {"diff": a["phi"] - b["phi"], "z": float(z),
                                                    "p_two_sided": float(2 * norm.sf(abs(z)))}
    out["pooled"] = pooled
    out["seconds"] = round(time.time() - t0)
    (RES / "coupling_ss.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(pooled, ensure_ascii=False, indent=1), f"\n→ results/real/coupling_ss.json; {out['seconds']}s")


if __name__ == "__main__":
    main()
