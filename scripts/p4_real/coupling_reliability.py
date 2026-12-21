"""Post-hoc diagnostic for the coupling test (docs/ANALYSIS_PLAN.md §8.1, change log 2026-12-21): split-half
reliability of the quarterly m_s series per word. Speakers are split at random into halves (20 splits, seed 0),
m_s per quarter is computed in each half, r = mean correlation of the two series, reliability R = 2r / (1 + r)
(Spearman–Brown). λ̂ is attenuated roughly by R (errors in the lagged regressor), so λ̂ / R is a crude correction.

    python scripts/p4_real/coupling_reliability.py     # → results/real/coupling_reliability.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from assembly import coupling as C  # noqa: E402

REAL = ROOT / "data" / "lm" / "real"
RES = ROOT / "results" / "real"


def main():
    occ = pd.read_csv(REAL / "occ.csv.gz", dtype={"naas_cd": str})
    X = np.load(REAL / "emb_last.npy", mmap_mode="r")
    cp = json.loads((RES / "coupling.json").read_text(encoding="utf-8"))["words"]
    out = {"plan": "docs/ANALYSIS_PLAN.md §8.1, post-hoc diagnostic", "words": {}}
    for w, idx in occ.groupby("word", sort=False).indices.items():
        d = occ.iloc[idx].reset_index(drop=True)
        s, _ = C.axis_oof_all(d, np.asarray(X[idx]))
        d = d.assign(s=s, q=C.quarter_id(d.date))
        spk, rng, rs = d.naas_cd.unique(), np.random.default_rng(0), []
        for _ in range(20):
            half = set(rng.choice(spk, len(spk) // 2, replace=False))
            ser = []
            for part in (d[d.naas_cd.isin(half)], d[~d.naas_cd.isin(half)]):
                sp = part.groupby(["q", "camp", "naas_cd"]).s.mean().groupby(["q", "camp"]).mean().unstack()
                ser.append((sp["con"] - sp["dem"]) / 2)
            j = pd.concat(ser, axis=1).dropna()
            rs.append(np.corrcoef(j[0], j[1])[0, 1])
        r = float(np.mean(rs))
        R = 2 * r / (1 + r)
        hi = cp[w]["lambda_ci95"][1]
        out["words"][w] = {"class": cp[w]["class"], "split_half_r": r, "reliability": R,
                           "lambda_upper": hi, "lambda_upper_corrected": hi / R if R >= 0.3 else None}
    rel = {w: v for w, v in out["words"].items()}
    out["summary"] = {"median_reliability": float(np.median([v["reliability"] for v in rel.values()])),
                      "reliability_ge_0.5": [w for w, v in rel.items() if v["reliability"] >= 0.5],
                      "corrected_upper_below_1": [w for w, v in rel.items()
                                                  if v["lambda_upper_corrected"] is not None and v["lambda_upper_corrected"] < 1]}
    (RES / "coupling_reliability.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
