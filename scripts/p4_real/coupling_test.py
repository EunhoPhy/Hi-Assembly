"""Camp-level coupling test (docs/ANALYSIS_PLAN.md §8.1; exploratory).

    python scripts/p4_real/coupling_test.py      # main environment; one word's vectors at a time

Per word: one camp axis over the whole period (out of fold by speaker), quarterly lagged staggered mean field with the
speaker left out, I0 (fields + quarter + strata) vs I_c (+ coupling), speaker × year block CV ELPD.
→ results/real/coupling.json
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
    from scipy.stats import fisher_exact
    from p2_analysis import classes
    t0 = time.time()
    cls, core = classes()
    occ = pd.read_csv(REAL / "occ.csv.gz", dtype={"naas_cd": str})
    X = np.load(REAL / "emb_last.npy", mmap_mode="r")
    out = {"plan": "docs/ANALYSIS_PLAN.md §8.1 (exploratory)", "words": {}}
    for w, idx in occ.groupby("word", sort=False).indices.items():
        d = occ.iloc[idx].reset_index(drop=True)
        try:
            s, bacc = C.axis_oof_all(d, np.asarray(X[idx]))
            r = C.fit_word(C.add_lag(d.assign(s=s)))
            r["axis_bacc_oof"] = bacc
        except Exception as e:                                     # recorded, never silently dropped
            r = {"error": repr(e)}
        r["class"] = cls[w]
        out["words"][w] = r
        print(f"  {w:<6} {cls[w]:<17} λ={r.get('lambda', float('nan')):+.2f} "
              f"[{r.get('lambda_ci95', [np.nan] * 2)[0]:+.2f}, {r.get('lambda_ci95', [np.nan] * 2)[1]:+.2f}] "
              f"ΔELPD={r.get('delta_elpd', float('nan')):+.1f}±{r.get('se_delta_elpd', float('nan')):.1f} "
              f"coupling={r.get('coupling')}; {time.time() - t0:.0f}s", flush=True)
    ok = {w: r for w, r in out["words"].items() if "coupling" in r}
    con_ = [w for w in ok if cls[w] != "control"]
    ctl = [w for w in ok if cls[w] == "control"]
    a, b = sum(ok[w]["coupling"] for w in con_), sum(ok[w]["coupling"] for w in ctl)
    out["summary"] = {
        "concepts": {"n": len(con_), "coupling": a, "words": [w for w in con_ if ok[w]["coupling"]],
                     "median_lambda": float(np.median([ok[w]["lambda"] for w in con_]))},
        "controls": {"n": len(ctl), "coupling": b, "words": [w for w in ctl if ok[w]["coupling"]],
                     "median_lambda": float(np.median([ok[w]["lambda"] for w in ctl]))},
        "p_fisher_one_sided": float(fisher_exact([[a, len(con_) - a], [b, len(ctl) - b]], "greater")[1]),
        "lambda_ci_above_1": [w for w in ok if ok[w]["lambda_ci95"][0] > 1],
        "lambda_ci_below_0": [w for w in ok if ok[w]["lambda_ci95"][1] < 0]}
    out["seconds"] = round(time.time() - t0)
    (RES / "coupling.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False, default=float), f"\n→ results/real/coupling.json; {out['seconds']}s")


if __name__ == "__main__":
    main()
