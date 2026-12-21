"""P3 event symmetry (docs/ANALYSIS_PLAN.md §6 P3, §6.3; exploratory).

    python scripts/p4_real/p3_events.py          # main environment, after embed_real.py --set p3 (external)
    python scripts/p4_real/p3_events.py --variant volume   # post hoc (plan change log 2026-12-21): E3 pre window
                                                           # stretched to E2's pre-window token volume, ≥ 5 speakers

For '공정' (main) and the other identity-class analysis concepts: Δm_s = m_s(12 weeks after) − m_s(8 weeks before)
at E2 (2019-08-09, scandal on the dem-government side) and E3 (2022-04-10, con side), on the P2 camp axis learned
on the 12 months before each pre window. Mirror: Δ(E2) + Δ(E3) = 0, TOST ±0.1 on a speaker-block bootstrap; Holm
over the identity words. Usage per 10k tokens of each camp is reported beside it.
→ results/real/p3_events.json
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

D = ROOT / "data" / "lm" / "real" / "p3"
RES = ROOT / "results" / "real"
EVENTS = ("E2", "E3")


def volume_windows(meta):
    """Variant 'volume': E2 as planned; E3's pre window starts where the con+dem token volume counted back from E3
    reaches E2's pre-window volume; E3's axis window runs from the start of the embedded range to that start."""
    m = meta[meta.camp.isin(["con", "dem"])]
    _, pre2, _ = P.event_windows(P.EVENTS["E2"])
    v = int(m[(m.date >= pre2) & (m.date < P.EVENTS["E2"])].ntok.sum())
    back = m[m.date < P.EVENTS["E3"]].groupby("date").ntok.sum().sort_index(ascending=False).cumsum()
    pre3 = back[back >= v].index[0]
    a3, _, post3 = P.event_windows(P.EVENTS["E3"])
    return {"E2": P.event_windows(P.EVENTS["E2"]), "E3": (a3, pre3, post3)}, v


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["planned", "volume"], default="planned")
    a = ap.parse_args()
    occ = pd.read_csv(D / "occ.csv.gz", dtype={"naas_cd": str})
    X = np.load(D / "emb_last.npy", mmap_mode="r")
    meta = pd.read_csv(ROOT / "data" / "tokens" / "meta.csv.gz", usecols=["date", "camp", "ntok"])
    if a.variant == "volume":
        wins, vol = volume_windows(meta)
        min_spk = 5
    else:
        wins, vol, min_spk = {e: P.event_windows(P.EVENTS[e]) for e in EVENTS}, None, 0
    tokens = {}
    for e in EVENTS:
        _, pre, post = wins[e]
        for win, (lo, hi) in (("before", (pre, P.EVENTS[e])), ("after", (P.EVENTS[e], post))):
            m = meta[(meta.date >= lo) & (meta.date < hi)]
            tokens[(e, win)] = m.groupby("camp").ntok.sum().to_dict()
    del meta
    out = {"plan": "docs/ANALYSIS_PLAN.md §6 P3, §6.3 (exploratory)", "variant": a.variant, "windows": wins,
           "pre_volume_tokens": vol, "min_speakers": min_spk, "words": {}}
    for w, d in occ.groupby("word", sort=False):
        d = d.reset_index(drop=True)
        Xw = np.asarray(X[np.flatnonzero((occ.word == w).to_numpy())])
        r, boots = {}, {}
        for e in EVENTS:
            try:
                r[e], boots[e] = FR.event_delta(d, Xw, P.EVENTS[e], windows=wins[e], min_speakers=min_spk)
                _, pre, post = wins[e]
                r[e]["per_10k_tokens"] = {
                    win: {c: float(((d.date >= lo) & (d.date < hi) & (d.camp == c)).sum() / tokens[(e, win)][c] * 1e4)
                          for c in ("con", "dem")}
                    for win, (lo, hi) in (("before", (pre, P.EVENTS[e])), ("after", (P.EVENTS[e], post)))}
            except Exception as ex:                                 # recorded, never silently dropped
                r[e] = {"error": repr(ex)}
        if all(e in boots for e in EVENTS):
            r["mirror"] = FR.tost_sum(boots["E2"], boots["E3"], r["E2"]["delta"] + r["E3"]["delta"])
        out["words"][w] = r
        m = r.get("mirror", {})
        print(f"  {w:<6} Δ(E2)={r['E2'].get('delta', float('nan')):+.3f} Δ(E3)={r['E3'].get('delta', float('nan')):+.3f} "
              f"sum={m.get('sum', float('nan')):+.3f} 90%CI={m.get('ci90')} p_TOST={m.get('p_tost', float('nan')):.3f}",
              flush=True)
    ws = [w for w in out["words"] if "mirror" in out["words"][w]]
    adj = FR.holm([out["words"][w]["mirror"]["p_tost"] for w in ws])
    for w, p in zip(ws, adj):
        out["words"][w]["mirror"]["p_tost_holm"] = float(p)
    out["main"] = out["words"].get("공정", {}).get("mirror")
    name = "p3_events.json" if a.variant == "planned" else f"p3_events_{a.variant}.json"
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"→ results/real/{name}")


if __name__ == "__main__":
    main()
