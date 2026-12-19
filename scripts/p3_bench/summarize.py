"""Pool the test seeds (1–3) of the benchmark: AUCs with DeLong SEs and paired DeLong tests → results/bench/summary_test.json.

    python scripts/p3_bench/summarize.py [--seeds 1 2 3] [--source count]
    python scripts/p3_bench/summarize.py --source count lm_score_dapt lm_score_base   # L1 vs M2 (§4 rule)

Items of the test seeds are pooled (docs/LM_COMPARISON.md §4: "시험 시드를 합친 항목"); per-seed AUCs are reported
too (mean ± sd). Contrasts: positives vs C1, vs C2, vs C3 — over all items and in the main region (near donor,
p ≤ 0.2; C2/C3 also restricted to p ≤ 0.2), and per p level. Paired tests compare methods on the same items.
With several sources, each seed's result files are merged by item (the item lists must be identical) so that
count models and L1 / L1-base can be compared pairwise; the output is summary_test_{source1}+{source2}+....json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from core.stats import auc_se, delong_paired  # noqa: E402

RES = ROOT / "results" / "bench"
PAIRS = [("tr", "freq"), ("tr", "fightin"), ("procrustes", "freq"), ("procrustes", "fightin"), ("tr_ln", "freq"),
         ("tr_ln", "fightin"), ("tr", "procrustes"), ("tr", "tr_ln"), ("tr", "ppmi_raw"),
         # LM_COMPARISON §4: H-C1/H-C2 (L1 vs M2), H-C3 (L1 vs L1-base); variant last+PRT fixed on the dev seed
         ("l1_last_prt", "tr"), ("l1_last_prt", "l1base_last_prt"), ("l1base_last_prt", "tr"),
         ("l1_last_prt", "freq"), ("l1_last_prt", "fightin")]


def load_seed(sources, seed):
    """Merge one seed's result files of several sources; items must agree exactly."""
    runs = [json.loads((RES / f"{s}_seed{seed}.json").read_text(encoding="utf-8")) for s in sources]
    key = lambda it: (it["role"], it["word"], it.get("p"), it.get("donor"), it.get("donor_kind"))  # noqa: E731
    base = runs[0]
    for s, r in zip(sources[1:], runs[1:]):
        if [key(i) for i in r["items"]] != [key(i) for i in base["items"]]:
            raise SystemExit(f"items of {s}_seed{seed} differ from {sources[0]}_seed{seed}")
        dup = set(r["methods"]) & set(base["methods"])
        if dup:
            raise SystemExit(f"method names repeated across sources: {sorted(dup)}")
    return {"items": base["items"], "n_items": base["n_items"],
            "methods": {m: v for r in runs for m, v in r["methods"].items()}}


def masks(items, region, p_level=None):
    role = np.array([it["role"] for it in items])
    p = np.array([it.get("p", np.nan) for it in items], dtype=float)
    kind = np.array([it.get("donor_kind", "") for it in items])
    pos = role == "positive"
    ctl = [c for c in ("c1", "c2", "c3", "c4") if (role == c).any()]
    if region == "main":
        pos &= (kind == "near") & (p <= 0.2)
        neg = {c: (role == c) & ((p <= 0.2) if c != "c1" else True) for c in ctl}
    elif region == "p":
        pos &= p == p_level
        neg = {c: (role == c) & ((p == p_level) if c != "c1" else True) for c in ctl}
    else:
        neg = {c: role == c for c in ctl}
    return pos, neg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--source", nargs="+", default=["count"])
    a = ap.parse_args()
    runs = [load_seed(a.source, s) for s in a.seeds]
    methods = list(runs[0]["methods"])
    items = [it for r in runs for it in r["items"]]
    scores = {m: np.concatenate([np.asarray(r["methods"][m]["scores"]) for r in runs]) for m in methods}
    out = {"seeds": a.seeds, "n_items": {k: sum(r["n_items"][k] for r in runs) for k in runs[0]["n_items"]},
           "methods": {}, "paired": {}, "per_seed": {}}
    regions = [("all", None), ("main", None)] + [("p", lv) for lv in sorted({it["p"] for it in items if it["role"] == "positive"})]
    for m in methods:
        out["methods"][m] = {"label": runs[0]["methods"][m]["label"]}
        for reg, lv in regions:
            pos, neg = masks(items, reg, lv)
            key = reg if lv is None else f"p{lv}"
            out["methods"][m][key] = {}
            for c, nm in neg.items():
                y = np.r_[np.ones(pos.sum()), np.zeros(nm.sum())]
                auc, se = auc_se(y, np.r_[scores[m][pos], scores[m][nm]])
                out["methods"][m][key][c] = {"auc": round(auc, 4), "se": round(se, 4), "n_pos": int(pos.sum()), "n_neg": int(nm.sum())}
        out["per_seed"][m] = {reg: {c: [r["methods"][m]["auc"][reg].get(c) for r in runs] for c in masks(items, "all")[1]}
                              for reg in ("all", "main")}
    for m1, m2 in [pr for pr in PAIRS if pr[0] in scores and pr[1] in scores]:
        for reg in ("all", "main"):
            pos, neg = masks(items, reg)
            for c, nm in neg.items():
                y = np.r_[np.ones(pos.sum()), np.zeros(nm.sum())]
                r = delong_paired(y, np.r_[scores[m1][pos], scores[m1][nm]], np.r_[scores[m2][pos], scores[m2][nm]])
                out["paired"][f"{m1} vs {m2} | {reg} | {c}"] = {k: round(v, 4) for k, v in r.items()}
    f = RES / f"summary_test_{'+'.join(a.source)}.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("n items", out["n_items"])
    for m in methods:
        t = out["methods"][m]
        print(f"{m:<16} all " + " ".join(f"{c} {t['all'][c]['auc']:.3f}±{t['all'][c]['se']:.3f}" for c in t["all"])
              + " | main " + " ".join(f"{c} {t['main'][c]['auc']:.3f}" for c in t["main"]))
    for k, v in out["paired"].items():
        if "| c1" in k or k.startswith("l1"):
            print(f"  {k:<36} diff {v['diff']:+.3f} se {v['se']:.3f} p {v['p']:.4f}")
    print("→", f.relative_to(ROOT))


if __name__ == "__main__":
    main()
