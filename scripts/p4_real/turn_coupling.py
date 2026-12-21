"""Turn-order coupling inside meetings (docs/ANALYSIS_PLAN.md §8.3; exploratory).

    python scripts/p4_real/turn_coupling.py       # after embed_real.py --set all; external terminal (예산 alone
                                                  # has 155k vectors)

Per word: one camp axis over all occurrences (out of fold by speaker), the continuous score f (standardised) and
s = ±1; within each meeting, lag/lead means of the other speakers' scores per camp; OLS with meeting × camp fixed
effects; J = b(lag_same) − b(lead_same), K = b(lag_other) − b(lead_other). DerSimonian–Laird pooling over concepts
and controls, and their difference. → results/real/turn_coupling.json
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
from assembly import turns as T  # noqa: E402

D = ROOT / "data" / "lm" / "real" / "all"
RES = ROOT / "results" / "real"


def main():
    from scipy.stats import norm
    from p2_analysis import classes
    t0 = time.time()
    cls, _ = classes()
    occ = pd.read_csv(D / "occ.csv.gz", dtype={"naas_cd": str, "conf": str})
    occ["seq"] = occ.seq.astype(int)
    X = np.load(D / "emb_last.npy", mmap_mode="r")
    out = {"plan": "docs/ANALYSIS_PLAN.md §8.3 (exploratory)", "words": {}}
    for w, idx in occ.groupby("word", sort=False).indices.items():
        d = occ.iloc[idx].reset_index(drop=True)
        r = {"class": cls[w], "n": int(len(d))}
        try:
            s, bacc, f = C.axis_oof_all(d, np.asarray(X[idx]), return_score=True)
            d = d.assign(s=s.astype(float), f=(f - f.mean()) / f.std())
            r["axis_bacc_oof"] = bacc
            for col in ("f", "s"):
                r[col] = T.fit_turns(T.turn_features(d, col), col)
        except Exception as e:                                      # recorded, never silently dropped
            r["error"] = repr(e)
        out["words"][w] = r
        ff = r.get("f", {})
        print(f"  {w:<6} {cls[w]:<17} n={len(d):>6} J={ff.get('J', np.nan):+.3f}±{ff.get('se_J', np.nan):.3f} "
              f"K={ff.get('K', np.nan):+.3f}±{ff.get('se_K', np.nan):.3f}; {time.time() - t0:.0f}s", flush=True)
    pooled = {}
    for col in ("f", "s"):
        for key in ("J", "K"):
            for grp in ("concepts", "controls"):
                ws = [w for w, v in out["words"].items() if col in v and key in v[col]
                      and (v["class"] == "control") == (grp == "controls")]
                mu, se, tau2 = C.pool_dl([out["words"][w][col][key] for w in ws],
                                         [out["words"][w][col][f"se_{key}"] for w in ws])
                pooled[f"{col}|{key}|{grp}"] = {"n": len(ws), "est": mu, "se": se,
                                                "ci95": [mu - 1.96 * se, mu + 1.96 * se], "tau2": tau2}
            a, b = pooled[f"{col}|{key}|concepts"], pooled[f"{col}|{key}|controls"]
            z = (a["est"] - b["est"]) / np.hypot(a["se"], b["se"])
            pooled[f"{col}|{key}|concepts_minus_controls"] = {"diff": a["est"] - b["est"], "z": float(z),
                                                              "p_two_sided": float(2 * norm.sf(abs(z)))}
    out["pooled"] = pooled
    out["seconds"] = round(time.time() - t0)
    (RES / "turn_coupling.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float),
                                            encoding="utf-8")
    print(json.dumps(pooled, ensure_ascii=False, indent=1), f"\n→ results/real/turn_coupling.json; {out['seconds']}s")


if __name__ == "__main__":
    main()
