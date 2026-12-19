"""P2 field reversal on the real concepts (docs/ANALYSIS_PLAN.md §6 P2, §6.1), with the M2 rank agreement.

Main environment (ml_1.0), external terminal (loads the embeddings, the token-cache ids and fits a TR):

    python scripts/p4_real/p2_analysis.py --phase F1 [--workers 8]          # exploratory, data before 2021-05-10
    python scripts/p4_real/p2_analysis.py --phase F2 --once [--workers 8]   # the F2 test: run ONCE (tag F2-test)

Needs scripts/p4_real/embed_real.py first. The sense basis (q = 2 Gaussian mixture per word, no camp or time
labels) is fitted on all occurrences once and cached in data/lm/real/senses.csv.gz; both phases use the same one.

F1 → results/real/p2_F1.json: per word r_F1, mixed-model coefficients, pre-flip camp permutation p, cross-flip
     classifier, S3 (impeachment period dropped), placebo flips 2018-05 … 2020-05, M2 vs L1 rank agreement.
F2 → results/real/p2_F2.json: the same at F2, placebo flips (all 38), and the tests: main (sign agreement F1 vs
     F2, one-sided exact binomial), auxiliary (class vs sign of r_F2, Fisher), classifier (Fisher), Holm.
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
from assembly import fieldrev as FR  # noqa: E402
from assembly import plan as P  # noqa: E402

REAL = ROOT / "data" / "lm" / "real"
RES = ROOT / "results" / "real"
STATUS_LIKE = {"status"}
IDENTITY_LIKE = {"identity", "identity_security"}

_ids = None


def _init():
    global _ids
    _ids = np.load(ROOT / "data" / "tokens" / "ids.npy", mmap_mode="r")


def classes():
    g = json.loads((ROOT / "results" / "concept_gate.json").read_text(encoding="utf-8"))
    cls = {w: c for c, ws in g["selected_by_class"].items() for w in ws}
    cls.update({w: "control" for w in g["named_controls_pass"] + g["random_controls"]})
    return cls, set(g["core"])


# ------------------------------------------------------------------ sense basis (cached)
def _senses(args):
    w, idx, X = args
    s, info = FR.sense_labels(X)
    return w, idx, s, info


def senses(occ, workers):
    f, fi = REAL / "senses.csv.gz", REAL / "senses_info.json"
    if f.exists():
        s = pd.read_csv(f)
        assert len(s) == len(occ) and (s.word.to_numpy() == occ.word.to_numpy()).all()
        return s.s.to_numpy(), json.loads(fi.read_text(encoding="utf-8"))
    X = np.load(REAL / "emb_last.npy", mmap_mode="r")
    jobs = ((w, idx, np.asarray(X[idx])) for w, idx in occ.groupby("word", sort=False).indices.items())
    s = np.zeros(len(occ), dtype=int)
    info = {}
    with Pool(workers) as pool:
        for w, idx, sw, inf in pool.imap(_senses, jobs):
            s[idx] = sw
            info[w] = inf
            print(f"  sense basis {w}: share(+1) {inf['share_plus']:.2f}, BIC best q {inf['bic_best_q']}", flush=True)
    pd.DataFrame({"word": occ.word, "s": s}).to_csv(f, index=False)
    fi.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return s, info


# ------------------------------------------------------------------ per word
def _word(args):
    w, d, flip, placebos = args
    out = {"word": w}
    win = FR.window_rows(d, P.FLIPS[flip])
    try:
        out["fit"] = FR.fit_flip(win)
    except Exception as e:                                      # recorded, never silently dropped
        out["fit"] = {"error": repr(e)}
    out["perm_pre"] = FR.perm_camp_p(win[win.post == 0])
    try:
        out["classifier"] = FR.crossflip_classifier(win, _ids)
    except Exception as e:
        out["classifier"] = {"error": repr(e)}
    if flip == "F1":                                            # S3: impeachment-to-flip period dropped
        s3 = win[~((win.date >= P.IMPEACHMENT[0]) & (win.date < P.FLIPS["F1"]))]
        try:
            out["fit_S3"] = FR.fit_flip(s3)
        except Exception as e:
            out["fit_S3"] = {"error": repr(e)}
    out["placebo_r"] = {}
    for date in placebos:
        try:
            out["placebo_r"][date] = FR.fit_flip(FR.window_rows(d, date))["r"]
        except Exception:
            out["placebo_r"][date] = None
    return out


# ------------------------------------------------------------------ M2 vs L1 rank agreement
def rank_agreement(occ, flip, wlist, concepts, until=None):
    """TR (M2) on the four cells camp × (pre, post) of one flip; L1 PRT on the same cells; Spearman ρ."""
    from scipy.stats import spearmanr
    from assembly import tokcache
    from core.synthetic import Fitted
    meta, ids, offsets, itos = tokcache.load()
    (lo, mid), (_, hi) = P.windows(P.FLIPS[flip])
    if until is not None:
        assert hi <= until
    cells = {}
    for camp in ("con", "dem"):
        for win, (a, b) in (("pre", (lo, mid)), ("post", (mid, hi))):
            rows = meta.index[(meta.camp == camp) & (meta.date >= a) & (meta.date < b)].to_numpy()
            cells[f"{camp}|{win}"] = tokcache.doc_ids(ids, offsets, rows)
    del ids
    cnt = sum(np.bincount(v[v >= 0], minlength=len(itos)) for v in cells.values())
    keep = np.flatnonzero(cnt >= 20)
    keep = keep[np.argsort(-cnt[keep], kind="stable")]
    lut = np.full(len(itos) + 1, -1, dtype=np.int32)
    lut[keep] = np.arange(len(keep), dtype=np.int32)
    stoi = {itos[j]: i for i, j in enumerate(keep)}
    f = Fitted({k: [{"ids": lut[v]}] for k, v in cells.items()}, stoi, dim=100, window=3, seed=0, methods=("tr",))
    X = np.load(REAL / "emb_last.npy", mmap_mode="r")
    out = {"cells_tokens": {k: int((v >= 0).sum()) for k, v in cells.items()}, "words": {}}
    for w in wlist:
        d = occ[occ.word == w]
        Xw = np.asarray(X[d.index.to_numpy()])
        dl = d.reset_index(drop=True)
        r = {}
        for win, (a, b) in (("pre", (lo, mid)), ("post", (mid, hi))):
            v1, v2 = f.tr.vecs[f"con|{win}"][stoi[w]], f.tr.vecs[f"dem|{win}"][stoi[w]]
            r[f"m2_{win}"] = float(1 - v1 @ v2 / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-12))
            r[f"l1_{win}"] = FR.camp_prt(dl, Xw, a, b)
        out["words"][w] = r
    rho = {}
    for name, ws in (("all", wlist), ("concepts", [w for w in wlist if w in concepts])):
        t = pd.DataFrame({w: out["words"][w] for w in ws}).T
        for key in ("pre", "post"):
            r_, p_ = spearmanr(t[f"l1_{key}"], t[f"m2_{key}"])
            rho[f"{name}|{key}"] = {"rho": float(r_), "p": float(p_), "n": len(ws)}
        r_, p_ = spearmanr(t.l1_post - t.l1_pre, t.m2_post - t.m2_pre)
        rho[f"{name}|change"] = {"rho": float(r_), "p": float(p_), "n": len(ws)}
    out["spearman"] = rho
    return out


# ------------------------------------------------------------------ tests (F2 phase)
def tests(per_f1, per_f2, cls, core):
    from scipy.stats import binomtest, fisher_exact
    concepts = [w for w in per_f2 if cls[w] != "control"]
    out = {}
    for tier, ws in (("analysis", concepts), ("core", [w for w in concepts if w in core])):
        elig = [w for w in ws if per_f1[w]["perm_pre"]["p"] < P.ALPHA and per_f2[w]["perm_pre"]["p"] < P.ALPHA
                and np.isfinite(per_f1[w]["fit"].get("r", np.nan)) and np.isfinite(per_f2[w]["fit"].get("r", np.nan))]
        agree = [w for w in elig if np.sign(per_f1[w]["fit"]["r"]) == np.sign(per_f2[w]["fit"]["r"])]
        res = {"eligible": elig, "agree": agree, "k": len(agree), "n": len(elig)}
        if elig:
            b = binomtest(len(agree), len(elig), 0.5, alternative="greater")
            res.update({"share": len(agree) / len(elig), "p_binom_one_sided": float(b.pvalue)})
            # auxiliary: class vs sign of r_F2; hypothesis: status → r < 0, identity → r > 0
            neg = lambda w: per_f2[w]["fit"]["r"] < 0  # noqa: E731
            st = [w for w in elig if cls[w] in STATUS_LIKE]
            idn = [w for w in elig if cls[w] in IDENTITY_LIKE]
            tab = [[sum(map(neg, st)), len(st) - sum(map(neg, st))], [sum(map(neg, idn)), len(idn) - sum(map(neg, idn))]]
            res["class_vs_sign_F2"] = {"table [[status r<0, status r>0], [identity r<0, identity r>0]]": tab,
                                       "p_fisher_one_sided": float(fisher_exact(tab, "greater")[1]),
                                       "p_fisher_two_sided": float(fisher_exact(tab)[1])}
        out[tier] = res
    # P2-비교: classifier falls below 0.5 after the flip, status vs identity
    ok = [w for w in concepts if per_f2[w]["classifier"].get("eligible")]
    below = lambda w: per_f2[w]["classifier"]["post"] < 0.5  # noqa: E731
    st = [w for w in ok if cls[w] in STATUS_LIKE]
    idn = [w for w in ok if cls[w] in IDENTITY_LIKE]
    tab = [[sum(map(below, st)), len(st) - sum(map(below, st))], [sum(map(below, idn)), len(idn) - sum(map(below, idn))]]
    out["classifier"] = {"eligible": ok, "table [[status <0.5, status ≥0.5], [identity <0.5, identity ≥0.5]]": tab,
                         "p_fisher_one_sided": float(fisher_exact(tab, "greater")[1]) if ok else None}
    return out


def summary(per, cls, placebos):
    """Share of r < 0 per class at the real flip and on every placebo date."""
    out = {}
    groups = {"status": ["status"], "identity": ["identity", "identity_security"], "identity_nonsec": ["identity"],
              "identity_security": ["identity_security"], "control": ["control"]}
    for g, cs in groups.items():
        ws = [w for w in per if cls[w] in cs and np.isfinite(per[w]["fit"].get("r", np.nan))]
        real = float(np.mean([per[w]["fit"]["r"] < 0 for w in ws])) if ws else None
        plac = []
        for d in placebos:
            rs = [per[w]["placebo_r"].get(d) for w in ws]
            rs = [r for r in rs if r is not None and np.isfinite(r)]
            plac.append(float(np.mean(np.array(rs) < 0)) if rs else None)
        pv = [x for x in plac if x is not None]
        out[g] = {"n": len(ws), "share_r_neg_real": real, "share_r_neg_placebo": dict(zip(placebos, plac)),
                  "placebo_quantile_of_real": (float(np.mean(np.array(pv) >= real)) if pv and real is not None else None)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["F1", "F2"], required=True)
    ap.add_argument("--once", action="store_true", help="required for F2: the test is run once (plan §0)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    RES.mkdir(parents=True, exist_ok=True)
    out_f = RES / f"p2_{a.phase}.json"
    if a.phase == "F2":
        if not a.once:
            sys.exit("F2 is the one-time test (docs/ANALYSIS_PLAN.md §0): pass --once")
        if out_f.exists():
            sys.exit(f"{out_f} exists: F2 has been run already and is not rerun")
        if not (RES / "p2_F1.json").exists():
            sys.exit("run --phase F1 first")
    cls, core = classes()
    occ = pd.read_csv(REAL / "occ.csv.gz", dtype={"naas_cd": str})
    s, sinfo = senses(occ, a.workers)
    occ["s"] = s
    print(f"{len(occ):,} occurrences, sense basis ready; {time.time() - t0:.0f}s", flush=True)

    until = P.F1_DATA_END if a.phase == "F1" else None
    data = occ if until is None else occ[occ.date < until]
    placebos = P.placebo_dates(until)
    wlist = list(dict.fromkeys(occ.word))
    jobs = [(w, data[data.word == w].reset_index(drop=True), a.phase, placebos) for w in wlist]
    per = {}
    with Pool(a.workers, initializer=_init) as pool:
        for r in pool.imap(_word, jobs):
            per[r["word"]] = r
            f = r["fit"]
            print(f"  {r['word']:<6} {cls[r['word']]:<17} r={f.get('r', float('nan')):+.2f} "
                  f"β_camp={f.get('beta_camp', float('nan')):+.2f} perm p={r['perm_pre']['p']:.3f} "
                  f"clf cv {r['classifier'].get('cv_pre', float('nan')):.2f} → post {r['classifier'].get('post', float('nan')):.2f}"
                  f"; {time.time() - t0:.0f}s", flush=True)
    concepts = {w for w in wlist if cls[w] != "control"}
    # Holm within class for the per-word interaction test (exploratory, plan §6)
    for c in set(cls.values()):
        ws = [w for w in wlist if cls[w] == c]
        adj = FR.holm([per[w]["fit"].get("p_camp_x_post", np.nan) for w in ws])
        for w, p in zip(ws, adj):
            per[w]["fit"]["p_camp_x_post_holm_class"] = None if np.isnan(p) else float(p)
    res = {"phase": a.phase, "plan": "docs/ANALYSIS_PLAN.md §6 P2, §6.1", "data_before": until,
           "confirmatory": a.phase == "F2", "placebo_dates": placebos, "classes": cls, "core": sorted(core),
           "sense_basis": sinfo, "words": per, "r_sign_summary": summary(per, cls, placebos)}
    print("rank agreement M2 vs L1 …", flush=True)
    res["rank_agreement"] = rank_agreement(occ if until is None else occ[occ.date < until], a.phase, wlist, concepts, until)
    if a.phase == "F2":
        f1 = json.loads((RES / "p2_F1.json").read_text(encoding="utf-8"))
        res["tests"] = tests(f1["words"], per, cls, core)
    res["seconds"] = round(time.time() - t0)
    out_f.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"→ {out_f.relative_to(ROOT)}; {res['seconds']}s")


if __name__ == "__main__":
    main()
