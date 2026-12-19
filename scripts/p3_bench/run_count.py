"""Count models (B0–B4, M1–M3) on one injected benchmark corpus → results/bench/count_seed{S}.json.

    python scripts/p3_bench/run_count.py --seed 0

Group A (dem, 21대) comes from the token cache untouched; group B (con) from data/bench/seed{S}/ as built by
build_corpus.py. Settings are fixed from v0 (dim 100, window ±3, PPMI α .75, min count 20; docs/LM_COMPARISON.md §5).
Reported: per-item scores of every method and AUCs of positives against C1, C2 and C3 — over all items, per
p level (C2/C3 at the same p; C1 has no p) and per donor kind, and the main region "near donor, p ≤ 0.2".
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from assembly import tokcache  # noqa: E402
from core.synthetic import METHOD_LABEL, METHODS, Fitted  # noqa: E402

BENCH = ROOT / "data" / "bench"
RES = ROOT / "results" / "bench"
MAIN_REGION = {"donor_kind": "near", "p_max": 0.2}


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg]))


def tables(items, scores):
    """AUC tables for one method. items: list of dicts with role/p/donor_kind; scores aligned.
    Controls with a p level (C2, C3, C4) are compared at the same p; C1 has none. "c4_vs_c1" (and per p) is the
    editing check: C4 against C1, which should be near 0.5 if a method reads meaning rather than the editing."""
    s = np.asarray(scores, dtype=float)
    role = np.array([it["role"] for it in items])
    p = np.array([it.get("p", np.nan) for it in items], dtype=float)
    kind = np.array([it.get("donor_kind", "") for it in items])
    pos = role == "positive"
    ctl = [c for c in ("c1", "c2", "c3", "c4") if (role == c).any()]
    pmax = MAIN_REGION["p_max"]
    out = {"all": {c: auc(s[pos], s[role == c]) for c in ctl}}
    main = pos & (kind == MAIN_REGION["donor_kind"]) & (p <= pmax)
    out["main"] = {c: auc(s[main], s[(role == c) & ((p <= pmax) if c != "c1" else True)]) for c in ctl}
    out["main"]["n_pos"] = int(main.sum())
    out["by_p"] = {}
    for lv in sorted(set(p[pos])):
        sel = pos & (p == lv)
        out["by_p"][str(lv)] = {c: auc(s[sel], s[(role == c) & ((p == lv) if c != "c1" else True)]) for c in ctl}
        out["by_p"][str(lv)].update({"near_c1": auc(s[sel & (kind == "near")], s[role == "c1"]),
                                     "far_c1": auc(s[sel & (kind == "far")], s[role == "c1"])})
    if "c4" in ctl:
        c4 = role == "c4"
        out["c4_vs_c1"] = {"all": auc(s[c4], s[role == "c1"]),
                           **{str(lv): auc(s[c4 & (p == lv)], s[role == "c1"]) for lv in sorted(set(p[c4]))}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    t0 = time.time()
    d = BENCH / f"seed{a.seed}"
    roles = json.loads((d / "roles.json").read_text(encoding="utf-8"))
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    meta, ids, offsets, itos = tokcache.load()
    extra = [ln for ln in (d / "extra_vocab.txt").read_text(encoding="utf-8").splitlines() if ln]
    itos = itos + extra
    cell = meta[meta.dae == roles["cell"]["dae"]]
    rows_a = cell.index[cell.camp == roles["cell"]["A"]].to_numpy()
    arr_a = tokcache.doc_ids(ids, offsets, rows_a)
    arr_b = np.load(d / "B_ids.npy")
    del ids
    cnt = np.bincount(arr_a[arr_a >= 0], minlength=len(itos)) + np.bincount(arr_b[arr_b >= 0], minlength=len(itos))
    keep = np.flatnonzero(cnt >= 20)
    keep = keep[np.argsort(-cnt[keep], kind="stable")]
    lut = np.full(len(itos) + 1, -1, dtype=np.int32)
    lut[keep] = np.arange(len(keep), dtype=np.int32)
    stoi = {itos[j]: i for i, j in enumerate(keep)}
    A, B = roles["cell"]["A"], roles["cell"]["B"]
    groups = {A: [{"ids": lut[arr_a]}], B: [{"ids": lut[arr_b]}]}
    print(f"seed {a.seed}: V={len(stoi):,}, tokens A {int((arr_a >= 0).sum()):,} B {int((arr_b >= 0).sum()):,}", flush=True)
    del arr_a, arr_b
    f = Fitted(groups, stoi, dim=100, window=3, seed=0, methods=("tr", "ps"))
    print(f"fitted in {time.time() - t0:.0f}s", flush=True)

    skipped = {x["word"] for x in rep["items"] if x["kind"] == "positive" and x["skipped"]}
    skip_c4 = {x["word"] for x in rep["items"] if x["kind"] == "resample" and x["skipped"]}
    items = ([{"role": "positive", **x} for x in roles["positive"] if x["word"] not in skipped]
             + [{"role": "c1", **x} for x in roles["c1"]] + [{"role": "c2", **x} for x in roles["c2"]]
             + [{"role": "c3", **x} for x in roles["c3"]]
             + [{"role": "c4", **x} for x in roles.get("c4", []) if x["word"] not in skip_c4])
    idx = np.array([stoi[it["word"]] for it in items])
    rng = np.random.default_rng([a.seed, 2])
    res = {"seed": a.seed, "dev": a.seed == 0, "V": len(stoi), "n_items": {r: sum(it["role"] == r for it in items)
                                                                       for r in ("positive", "c1", "c2", "c3", "c4")},
           "skipped_pairs": sorted(skipped), "main_region": MAIN_REGION, "methods": {}, "items": items}
    for m in METHODS:
        s = np.nan_to_num(f.scores(m, A, B, rng=rng))[idx]
        res["methods"][m] = {"label": METHOD_LABEL[m], "auc": tables(items, s), "scores": [round(float(x), 6) for x in s]}
        t = res["methods"][m]["auc"]
        print(f"  {m:<10} all c1 {t['all']['c1']:.3f} c2 {t['all']['c2']:.3f} c3 {t['all']['c3']:.3f} | "
              f"main c1 {t['main']['c1']:.3f} c2 {t['main']['c2']:.3f} c3 {t['main']['c3']:.3f} c4 {t['main']['c4']:.3f}"
              f" | C4 vs C1 {t['c4_vs_c1']['all']:.3f}", flush=True)
    res["seconds"] = round(time.time() - t0)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"count_seed{a.seed}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ results/bench/count_seed{a.seed}.json, {res['seconds']}s")


if __name__ == "__main__":
    main()
