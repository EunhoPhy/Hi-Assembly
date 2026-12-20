"""P2 sensitivity analyses (docs/ANALYSIS_PLAN.md §2, §6; exploratory): the P2 fit at both real flips on a changed
sample, no placebo dates, no classifier.

    python scripts/p4_real/p2_sensitivity.py --s2 [--workers 4]   # drop members with a party switch in the window
    python scripts/p4_real/p2_sensitivity.py --s1 [--workers 4]   # wide camps (needs embed_real.py --wide first)

S2: a member is dropped from a flip's ±12-month window if data/member_party_events.csv has an individual party
change (kind 'member') for them dated inside that window (2016-12 … 2017-01 새누리당 split included).
S1: camps from `camp_wide` (con vs pro; third parties and independents out), on the occurrence sample drawn with
those camps (data/lm/real/wide/).
→ results/real/p2_sens_{S1,S2}.json, with the main-test table recomputed under the same rules (plan change log
'F2 직전'); a sensitivity, not a second F2 test.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "p4_real"))
from assembly import fieldrev as FR  # noqa: E402
from assembly import plan as P  # noqa: E402

RES = ROOT / "results" / "real"
_X = None


def _init(emb):
    global _X
    _X = np.load(emb, mmap_mode="r")


def _word(args):
    w, d, drop = args
    X = np.asarray(_X[d.xrow.to_numpy()])
    out = {"word": w}
    for flip, date in P.FLIPS.items():
        win = FR.window_rows(d, date)
        if drop is not None:
            win = win[~win.naas_cd.isin(drop[flip])]
        try:
            fit, axis, win = FR.flip_with_axis(win, X)
            out[flip] = {"fit": fit, "axis": axis, "perm_pre": FR.perm_camp_p(win[win.post == 0])}
        except Exception as e:                                    # recorded, never silently dropped
            out[flip] = {"error": repr(e), "fit": {}, "perm_pre": {}}
    return out


def switchers():
    """naas_cd of members with an individual party change inside each flip's window."""
    from assembly.parties import PartyResolver
    pr = PartyResolver()
    out = {}
    for flip, date in P.FLIPS.items():
        (lo, _), (_, hi) = P.windows(date)
        out[flip] = sorted({k[0] for k, evs in pr.events.items()
                            for e in evs if e["kind"] == "member" and lo <= e["date"] < hi})
    return out


def main_table(per, cls, core):
    """The main-test table of the F2 run, recomputed on the sensitivity sample."""
    from scipy.stats import binomtest
    concepts = [w for w in per if cls[w] != "control"]

    def ok(w, f):
        v = per[w][f]
        return (v["perm_pre"].get("p", 1) < P.ALPHA and v["perm_pre"].get("beta_obs", 0) > 0
                and np.isfinite(v["fit"].get("r", np.nan)))
    out = {}
    for tier, ws in (("analysis", concepts), ("core", [w for w in concepts if w in core])):
        el = [w for w in ws if ok(w, "F1") and ok(w, "F2")]
        ag = [w for w in el if np.sign(per[w]["F1"]["fit"]["r"]) == np.sign(per[w]["F2"]["fit"]["r"])]
        out[tier] = {"eligible": el, "agree": ag, "n": len(el), "k": len(ag), "can_reach_alpha": len(el) >= 5,
                     "p_binom_one_sided": float(binomtest(len(ag), len(el), 0.5, alternative="greater").pvalue)
                     if el else None}
    out["pre_perm_pass"] = {f: {g: sum(ok(w, f) for w in per if (cls[w] == "control") == (g == "control"))
                                for g in ("concept", "control")} for f in P.FLIPS}
    out["share_r_neg"] = {f: {c: float(np.mean([per[w][f]["fit"]["r"] < 0 for w in per if cls[w] == c
                                                and np.isfinite(per[w][f]["fit"].get("r", np.nan))]))
                              for c in sorted(set(cls.values()))} for f in P.FLIPS}
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--s1", action="store_true")
    g.add_argument("--s2", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    from p2_analysis import classes
    cls, core = classes()
    real = ROOT / "data" / "lm" / "real"
    if a.s1:
        name, base = "S1", real / "wide"
    else:
        name, base = "S2", real
    occ = pd.read_csv(base / "occ.csv.gz", dtype={"naas_cd": str})
    occ["xrow"] = np.arange(len(occ))
    res = {"sensitivity": name, "plan": "docs/ANALYSIS_PLAN.md §2, §6 (exploratory)"}
    drop = None
    if a.s2:
        drop = {f: set(v) for f, v in switchers().items()}
        res["dropped_members"] = {f: sorted(v) for f, v in drop.items()}
        res["dropped_occurrences"] = {f: int(FR.window_rows(occ, P.FLIPS[f]).naas_cd.isin(drop[f]).sum())
                                      for f in P.FLIPS}
        print(f"S2 drops {[len(v) for v in drop.values()]} members, {res['dropped_occurrences']} occurrences", flush=True)
    wlist = list(dict.fromkeys(occ.word))
    jobs = [(w, occ[occ.word == w].reset_index(drop=True), drop) for w in wlist]
    per = {}
    with Pool(a.workers, initializer=_init, initargs=(str(base / "emb_last.npy"),)) as pool:
        for r in pool.imap(_word, jobs):
            per[r.pop("word")] = r
    res["words"] = per
    res["main_table"] = main_table(per, cls, core)
    res["seconds"] = round(time.time() - t0)
    out = RES / f"p2_sens_{name}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res["main_table"], ensure_ascii=False, default=float), f"\n→ {out.relative_to(ROOT)}; {res['seconds']}s")


if __name__ == "__main__":
    main()
