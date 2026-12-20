"""P4 time shape of the reversal (docs/ANALYSIS_PLAN.md §6 P4, §6.2; exploratory).

    python scripts/p4_real/p4_shape.py            # main environment; light (one word's rows at a time)

For every word and flip: the P2 camp axis (learned on the 12 months before the flip) scores the occurrences from
4 quarters before the flip to the next flip (F1) or the data end (F2); quarterly m_s; constant vs step vs delayed
step by BIC. Targets are the concepts with r < 0 at that flip in results/real/p2_F{1,2}.json; the rest is baseline.
→ results/real/p4_shape.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from assembly import fieldrev as FR  # noqa: E402
from assembly import plan as P  # noqa: E402

REAL = ROOT / "data" / "lm" / "real"
RES = ROOT / "results" / "real"
END = {"F1": P.FLIPS["F2"], "F2": P.DATA_RANGE[1]}


def main():
    occ = pd.read_csv(REAL / "occ.csv.gz", dtype={"naas_cd": str})
    X = np.load(REAL / "emb_last.npy", mmap_mode="r")
    p2 = {f: json.loads((RES / f"p2_{f}.json").read_text(encoding="utf-8")) for f in ("F1", "F2")}
    cls = p2["F2"]["classes"]
    out = {"plan": "docs/ANALYSIS_PLAN.md §6 P4, §6.2 (exploratory)", "words": {}}
    for w, d in occ.groupby("word", sort=False):
        out["words"][w] = {"class": cls[w]}
        for flip, date in P.FLIPS.items():
            lo = P.shift_months(date, -P.WINDOW_MONTHS)
            win = d[(d.date >= lo) & (d.date < END[flip])].copy()
            win["post"] = (win.date >= date).astype(int)
            r = p2[flip]["words"][w]["fit"].get("r", float("nan"))
            res = {"r_p2": r, "target": bool(cls[w] != "control" and r < 0)}
            try:
                s, info = FR.camp_axis_labels(win, np.asarray(X[win.index.to_numpy()]))
                q = FR.quarterly_ms(win.assign(s=s), date)
                res.update({"axis": info, "quarters": q.to_dict(orient="list"), **FR.step_vs_delay(q.q, q.m_s)})
            except Exception as e:                                  # recorded, never silently dropped
                res["error"] = repr(e)
            out["words"][w][flip] = res
            if res["target"]:
                print(f"  {flip} {w:<6} {cls[w]:<17} r={r:+.2f} → {res.get('verdict')} "
                      f"ΔBIC={res.get('delta_bic', float('nan')):+.1f} τ={res.get('tau')}", flush=True)
    summ = {}
    for flip in P.FLIPS:
        for grp, sel in (("target", lambda v: v["target"]), ("baseline_concepts_r_pos", lambda v: not v["target"]),
                         ("controls", None)):
            ws = [w for w, v in out["words"].items()
                  if "verdict" in v[flip] and (v["class"] == "control" if sel is None
                                               else v["class"] != "control" and sel(v[flip]))]
            summ[f"{flip}|{grp}"] = {"n": len(ws), **{k: sum(out["words"][w][flip]["verdict"] == k for w in ws)
                                                      for k in ("step", "delay", "indistinguishable")},
                                     "words": ws}
    out["summary"] = summ
    (RES / "p4_shape.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
