"""End-to-end pipeline.

    python run_all.py                       # all stages on the bundled snippet corpus
    python run_all.py --stages eras,gold    # a subset
    python run_all.py --xml-dir path/to/xml # full NIKH XML release instead (data.go.kr 15053647)
    python run_all.py --quick               # small permutation / synthetic budget (~3 min)

Outputs: results/*.json|csv and figures/*.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parents[1] / "src"))   # repo-level src/ → core (shared engine)

from corpus import (ERA_NAMES, ERAS, Tokenizer, corpus_stats, era_of, frame_weights,  # noqa: E402
                    load_jsonl, load_official_xml, save_jsonl)
from core.embed import neighbours, tokenize_to_ids  # noqa: E402
from experiments import (METHODS, Fitted, change_point, group, permutation_null,  # noqa: E402
                         synthetic_trial, zscore)
from gold import CHANGED, SENSE_AXES, STABLE  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
CFG = dict(dim=100, window=3)
MIN_VOCAB, MIN_ERA = 20, 50
ADJ = list(zip(ERA_NAMES, ERA_NAMES[1:]))
PAIRS = ADJ + [("E1", "E6")]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def _clean(o):
    """JSON-safe: numpy scalars -> python, NaN/inf -> null."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def dump(obj, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, ensure_ascii=False, indent=1)


def load_corpus(args):
    if args.xml_dir:
        docs = load_official_xml(args.xml_dir)
    else:
        docs = load_jsonl(args.corpus)
    tok = Tokenizer.fit(docs)
    for d in docs:
        d.pop("places", None)  # only needed by Tokenizer.fit
    # int32 id arrays instead of per-document token lists (3.3 GB -> 0.2 GB on the XML)
    stoi, itos, _ = tokenize_to_ids(docs, tok, MIN_VOCAB)
    return docs, tok, stoi, itos


def nbrs(vecs, counts, i, itos, k=10, min_count=MIN_ERA):
    nb, s = neighbours(vecs, i, k, counts >= min_count)
    return [(itos[j], round(float(s[j]), 3)) for j in nb]


SURNAME_ALL = set("李金朴鄭趙尹崔柳姜洪申沈韓吳宋徐權閔黃安張任兪具元成許南丁盧睦蔡曺禹魚河孫邊卞")


def name_share(docs, stoi):
    """Fraction of a character's occurrences in a given-name slot (1-2 characters
    after a surname character).  High values = mostly a name character."""
    from corpus import segments
    tot, nm = np.zeros(len(stoi)), np.zeros(len(stoi))
    for d in docs:
        for s_ in segments(d["text"]):
            for i, ch in enumerate(s_):
                j = stoi.get(ch)
                if j is None:
                    continue
                tot[j] += 1
                if (i >= 1 and s_[i - 1] in SURNAME_ALL) or (i >= 2 and s_[i - 2] in SURNAME_ALL):
                    nm[j] += 1
    return nm / np.maximum(tot, 1)


# ------------------------------------------------------------------ stage: eras
def stage_eras(docs, stoi, itos, args):
    if args.weight:
        frame_weights(docs, lambda d: era_of(d["king_no"]))
    byp = group(docs, lambda d: era_of(d["king_no"]))
    byp = {e: byp[e] for e in ERA_NAMES}
    log("fit TR + Procrustes on 6 eras")
    f = Fitted(byp, stoi, **CFG)
    obs = {f"{a}>{b}": {m: f.scores(m, a, b) for m in METHODS if m != "random"} for a, b in PAIRS}
    log(f"permutation null x{args.n_perm}")
    null = permutation_null(docs, lambda d: era_of(d["king_no"]), stoi, PAIRS, n_perm=args.n_perm,
                            weighted=args.weight, **CFG)
    np.save(RES / "null_tr.npy", null)
    counts = np.stack([f.counts[e] for e in ERA_NAMES])
    z = {f"{a}>{b}": zscore(obs[f"{a}>{b}"]["tr"], null[j]) for j, (a, b) in enumerate(PAIRS)}
    np.savez(RES / "era_scores.npz", counts=counts, itos=np.array(itos, dtype=object),
             **{f"z_{k}": v for k, v in z.items()},
             **{f"{m}_{k}": v for k, d in obs.items() for m, v in d.items()})

    # discovery: largest noise-corrected movers per transition, excluding
    # characters that mostly occur inside person names
    pname = name_share(docs, stoi)
    np.save(RES / "name_share.npy", pname)
    disc = {}
    for j, (a, b) in enumerate(PAIRS):
        k = f"{a}>{b}"
        excess = obs[k]["tr"] - null[:, j].mean(0)
        ok = (f.counts[a] >= 60) & (f.counts[b] >= 60) & (pname < 0.25) & np.array([len(w) == 1 for w in itos])
        zz = np.where(ok, excess, -np.inf)
        top = np.argsort(-zz)[:25]
        disc[k] = [{"w": itos[i], "z": round(float(z[k][i]), 2), "dist": round(float(obs[k]["tr"][i]), 3),
                    "excess": round(float(excess[i]), 3), "name_share": round(float(pname[i]), 2),
                    "n_a": int(f.counts[a][i]), "n_b": int(f.counts[b][i]),
                    "nb_a": [w for w, _ in nbrs(f.tr.vecs[a], f.counts[a], i, itos, 8)],
                    "nb_b": [w for w, _ in nbrs(f.tr.vecs[b], f.counts[b], i, itos, 8)]} for i in top]
    dump(disc, "discovery.json")

    # neighbour tables for showcase words
    show = {}
    for w in list(CHANGED) + ["學", "法", "民", "國", "山", "水"]:
        if w not in stoi:
            continue
        i = stoi[w]
        show[w] = {e: {"n": int(f.counts[e][i]),
                       "tr": nbrs(f.tr.vecs[e], f.counts[e], i, itos, 12, 20) if f.counts[e][i] >= 20 else [],
                       "procrustes": nbrs(f.aligned[e], f.counts[e], i, itos, 12, 20) if f.counts[e][i] >= 20 else []}
                   for e in ERA_NAMES}
    dump(show, "neighbours.json")
    return f, z, obs


# ------------------------------------------------------------------ stage: gold
MIN_GOLD = 20


def stage_gold(stoi, itos):
    S = np.load(RES / "era_scores.npz", allow_pickle=True)
    null = np.load(RES / "null_tr.npy")
    counts = S["counts"]
    rows, scores, labels = [], {m: [] for m in METHODS + ["tr_excess", "tr_z"]}, []
    rng = np.random.default_rng(0)
    for w in list(CHANGED) + STABLE:
        if w not in stoi:
            continue
        i = stoi[w]
        ok = bool((counts[:, i] >= MIN_GOLD).all())
        zs = {f"{a}>{b}": float(S[f"z_{a}>{b}"][i]) for a, b in ADJ}
        ex = {f"{a}>{b}": float(S[f"tr_{a}>{b}"][i] - null[:, j, i].mean()) for j, (a, b) in enumerate(ADJ)}
        best = max(ex, key=ex.get)
        r = {"w": w, "changed": w in CHANGED, "ok": ok, "counts": counts[:, i].tolist(), "z": zs, "excess": ex,
             "argmax": best, "expected": CHANGED[w][0] if w in CHANGED else None,
             "hyp": CHANGED[w][2] if w in CHANGED else ""}
        rows.append(r)
        if not ok:
            continue
        labels.append(1 if w in CHANGED else 0)
        for m in METHODS:
            if m == "random":
                scores[m].append(rng.random())
            else:
                scores[m].append(max(float(S[f"{m}_{a}>{b}"][i]) for a, b in ADJ))
        scores["tr_z"].append(max(zs.values()))
        scores["tr_excess"].append(max(ex.values()))
    auc = {m: roc_auc_score(labels, v) for m, v in scores.items()}
    changed_ok = [r for r in rows if r["changed"] and r["ok"]]
    order = [f"{a}>{b}" for a, b in ADJ]
    timing = {"exact": sum(r["argmax"] == r["expected"] for r in changed_ok),
              "within1": sum(abs(order.index(r["argmax"]) - order.index(r["expected"])) <= 1 for r in changed_ok),
              "n": len(changed_ok)}
    dump({"auc": auc, "timing": timing, "rows": rows,
          "n_changed": sum(labels), "n_stable": len(labels) - sum(labels)}, "gold.json")
    log("gold AUC", {k: round(v, 3) for k, v in auc.items()}, "timing", timing)


# ------------------------------------------------------------- stage: synthetic
def stage_synth(docs, stoi, itos, args):
    if args.weight:
        frame_weights(docs, lambda d: "early" if d["king_no"] <= 15 else "late")
    early = [d for d in docs if d["king_no"] <= 15]
    late = [d for d in docs if d["king_no"] >= 16]
    from core.embed import encode
    ce = np.bincount((a := encode(early, stoi, 1))[a >= 0], minlength=len(stoi))
    cl = np.bincount((a := encode(late, stoi, 1))[a >= 0], minlength=len(stoi))
    # --synth-shard K/N runs every N-th trial (each trial is seeded by its own
    # (band, p, seed), so sharding changes nothing); "synthmerge" joins the shards.
    k_, n_ = map(int, args.synth_shard.split("/"))
    name = "synthetic.json" if n_ == 1 else f"synthetic.shard{k_}of{n_}.json"
    trials = [(band, p, s) for band in args.bands for p in args.ps for s in range(args.seeds)]
    out = []
    for band, p, s in trials[k_::n_]:
        t = time.time()
        r = synthetic_trial(early, late, stoi, itos, ce, cl, p, seed=s, band=band,
                            n_perm=args.synth_perm if s < args.z_seeds else 0,
                            weighted=args.weight, **CFG)
        r.update(p=p, seed=s, band=list(band))
        out.append(r)
        log(f"synth band={band} p={p} seed={s}", {k: round(v, 3) for k, v in r.items()
                                               if isinstance(v, float)}, f"{time.time()-t:.0f}s")
        dump(out, name)


def stage_synthmerge(args):
    """Join synthetic.shard*.json in the canonical (band, p, seed) order."""
    rows = []
    for f in sorted(RES.glob("synthetic.shard*.json")):
        rows += json.load(open(f, encoding="utf-8"))
    order = {(tuple(b), p, s): i for i, (b, p, s) in
             enumerate((b, p, s) for b in args.bands for p in args.ps for s in range(args.seeds))}
    rows.sort(key=lambda r: order[(tuple(r["band"]), r["p"], r["seed"])])
    if len(rows) != len(order):
        raise SystemExit(f"synthmerge: {len(rows)} trials, expected {len(order)}")
    dump(rows, "synthetic.json")
    log("synthmerge", len(rows), "trials")


# --------------------------------------------------------------- stage: scaling
def stage_scaling(docs, stoi, itos, args):
    """Learning curve: does detection improve with more text?  The full NIKH
    release (main editions) is ~13.5x the bundled corpus, so the slope tells us what to expect."""
    from core.embed import encode
    out = []
    for frac in args.fracs:
        for s in range(args.scale_seeds):
            rng = np.random.default_rng(1000 + s)
            sub = [docs[i] for i in rng.choice(len(docs), int(frac * len(docs)), replace=False)]
            if args.weight:
                frame_weights(sub, lambda d: "early" if d["king_no"] <= 15 else "late")
            early = [d for d in sub if d["king_no"] <= 15]
            late = [d for d in sub if d["king_no"] >= 16]
            ce = np.bincount((a := encode(early, stoi, 1))[a >= 0], minlength=len(stoi))
            cl = np.bincount((a := encode(late, stoi, 1))[a >= 0], minlength=len(stoi))
            for p in args.scale_ps:
                lo = max(10, int(100 * frac))
                r = synthetic_trial(early, late, stoi, itos, ce, cl, p, seed=s, band=(lo, 30 * lo), **CFG)
                r.update(frac=frac, p=p, seed=s, chars=int(sum(d["ntok"] for d in sub)))
                out.append(r)
                log(f"scaling frac={frac} p={p} seed={s}", {k: round(v, 3) for k, v in r.items()
                                                           if isinstance(v, float) and k in ("tr", "ppmi_raw", "freq")})
                dump(out, "scaling.json")


# ----------------------------------------------------------- stage: changepoint
BIN = 20


def stage_changepoint(docs, stoi, itos, args):
    dated = [d for d in docs if d.get("year")]
    if args.weight:
        frame_weights(dated, lambda d: (d["year"] - 1392) // BIN)
    byp = group(dated, lambda d: (d["year"] - 1392) // BIN)
    keys = sorted(byp)
    byp = {k: byp[k] for k in keys}
    log(f"fit TR on {len(keys)} bins of {BIN} years")
    f = Fitted(byp, stoi, methods=("tr",), **CFG)
    vecs = [f.tr.vecs[k] for k in keys]
    counts = [f.counts[k] for k in keys]
    years = [1392 + BIN * k + BIN / 2 for k in keys]
    res = {}
    words = [w for w in list(CHANGED) + STABLE if w in stoi]
    for w in words:
        i = stoi[w]
        valid = [t for t in range(len(keys)) if counts[t][i] >= 15]
        if len(valid) < 5:
            continue
        X = np.stack([vecs[t][i] for t in valid])
        n = np.array([counts[t][i] for t in valid], dtype=float)[:, None]
        cp, sc = change_point(X)
        # parametric bootstrap: jitter every bin vector with noise ~ 1/sqrt(count)
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(300):
            Xb = X + rng.normal(0, 1, X.shape) / np.sqrt(n) * 0.6
            Xb /= np.linalg.norm(Xb, axis=1, keepdims=True)
            boots.append(change_point(Xb)[0])
        split_year = lambda c: (years[valid[c - 1]] + years[valid[c]]) / 2
        yb = [split_year(c) for c in boots]
        res[w] = {"split_year": split_year(cp), "ci": [float(np.percentile(yb, 10)), float(np.percentile(yb, 90))],
                  "strength": float(sc[cp]), "event": CHANGED[w][1] if w in CHANGED else None,
                  "changed": w in CHANGED,
                  "traj_years": [years[t] for t in valid], "counts": [int(counts[t][i]) for t in valid],
                  "dist_to_first": [float(1 - X[0] @ X[j]) for j in range(len(valid))]}
    dump(res, "changepoints.json")
    # does split strength separate pre-registered changed vs stable words, beyond frequency?
    ws = list(res)
    y = [res[w]["changed"] for w in ws]
    st = np.array([res[w]["strength"] for w in ws])
    lf = np.log([np.mean(res[w]["counts"]) for w in ws])
    X = np.c_[np.ones(len(ws)), lf]
    resid = st - X @ np.linalg.lstsq(X, st, rcond=None)[0]
    ev = {"n_changed": int(sum(y)), "n_stable": int(len(y) - sum(y)),
          "auc_strength": roc_auc_score(y, st), "auc_neg_freq": roc_auc_score(y, -lf),
          "auc_strength_freq_resid": roc_auc_score(y, resid),
          "year_error": {w: abs(res[w]["split_year"] - res[w]["event"]) for w in ws if res[w]["changed"]}}
    dump(ev, "changepoint_eval.json")
    log("changepoint", {k: v for k, v in ev.items() if k != "year_error"})
    np.savez(RES / "bins.npz", years=np.array(years), counts=np.stack(counts),
             vecs=np.stack([v[[stoi[w] for w in words]] for v in vecs]), words=np.array(words, dtype=object))


# --------------------------------------------------------------- stage: senses
def sense_profiles(vecs, counts, periods, stoi, word, axes, min_count=20):
    out = {}
    for name, anchors in axes.items():
        cents = []
        for a in anchors:
            if a not in stoi:
                continue
            j = stoi[a]
            xs = [vecs[p][j] for p in periods if counts[p][j] >= min_count]
            if xs:
                cents.append(np.mean(xs, 0))
        g = np.mean(cents, 0)
        g /= np.linalg.norm(g)
        i = stoi[word]
        out[name] = [float(vecs[p][i] @ g) if counts[p][i] >= min_count else None for p in periods]
    return out


def stage_senses(docs, stoi, itos, args):
    key = lambda d: era_of(d["king_no"])
    if args.weight:
        frame_weights(docs, key)
    byp = group(docs, key)
    byp = {e: byp[e] for e in ERA_NAMES}
    words = [w for w in SENSE_AXES if w in stoi]

    def profiles(f):
        return {w: sense_profiles(f.tr.vecs, f.counts, ERA_NAMES, stoi, w, SENSE_AXES[w]) for w in words}

    f = Fitted(byp, stoi, methods=("tr",), **CFG)
    obs = profiles(f)
    counts = {w: [int(f.counts[e][stoi[w]]) for e in ERA_NAMES] for w in words}
    # subsampling (80% of documents per era, without replacement).  The ordinary
    # bootstrap duplicates documents, which inflates PPMI for their co-occurrences
    # and biases the profiles; subbagging does not.
    rng = np.random.default_rng(7)
    boots = []
    for b in range(args.n_boot):
        bb = {e: [ds[i] for i in rng.choice(len(ds), int(0.8 * len(ds)), replace=False)] for e, ds in byp.items()}
        boots.append(profiles(Fitted(bb, stoi, methods=("tr",), seed=100 + b, **CFG)))
        log(f"sense subsample {b+1}/{args.n_boot}")
    # permutation: shuffled era labels -> how big a jump appears by chance
    lab = np.array([key(d) for d in docs], dtype=object)
    perms = []
    for k in range(args.n_boot):
        perm = rng.permutation(lab)
        pp = group([dict(d, _pp=l) for d, l in zip(docs, perm) if l is not None], lambda d: d["_pp"])
        pp = {e: pp[e] for e in ERA_NAMES}
        if args.weight:
            frame_weights([d for ds in pp.values() for d in ds], lambda d: d["_pp"])
        perms.append(profiles(Fitted(pp, stoi, methods=("tr",), seed=500 + k, **CFG)))
        log(f"sense permutation {k+1}/{args.n_boot}")
    out = {}
    for w in words:
        out[w] = {"counts": counts[w], "axes": {}}
        for ax in SENSE_AXES[w]:
            bs = np.array([[np.nan if v is None else v for v in b[w][ax]] for b in boots], dtype=float)
            ps = np.array([[np.nan if v is None else v for v in b[w][ax]] for b in perms], dtype=float)
            out[w]["axes"][ax] = {"obs": obs[w][ax],
                                  "lo": np.nanpercentile(bs, 5, 0).tolist(), "hi": np.nanpercentile(bs, 95, 0).tolist(),
                                  "null_lo": np.nanpercentile(ps, 5, 0).tolist(),
                                  "null_hi": np.nanpercentile(ps, 95, 0).tolist()}
    dump(out, "senses.json")


# ------------------------------------------------------------- stage: viz prep
def stage_vizprep(docs, stoi, itos, args):
    from collections import Counter
    key = lambda d: era_of(d["king_no"])
    share = {e: Counter() for e in ERA_NAMES}
    for d in docs:
        if d.get("pattern") and key(d):
            share[key(d)][d["pattern"]] += len(d["text"])
    if any(share.values()):
        tot = Counter()
        for c in share.values():
            tot.update(c)
        ko = {"memorial": "상소(memorial)", "royal_lecture": "경연(royal lecture)", "slaves": "노비(slaves)",
              "death_penalty": "사형(death penalty)", "relief": "진휼(relief)"}
        top = [p for p, _ in tot.most_common(5)]
        cats = [ko.get(p, p) for p in top] + ["기타 9종"]
        out = {}
        for e, c in share.items():
            T = sum(c.values())
            out[e] = {ko.get(p, p): c[p] / T for p in top}
            out[e]["기타 9종"] = 1 - sum(out[e].values())
        dump({"cats": cats, "share": out}, "pattern_mix.json")
    if args.weight:
        frame_weights(docs, key)
    byp = group(docs, key)
    byp = {e: byp[e] for e in ERA_NAMES}
    f = Fitted(byp, stoi, methods=("tr",), **CFG)
    traj = {}
    for w in ["淸", "倭", "黨", "邪", "錢"]:
        if w not in stoi:
            continue
        i = stoi[w]
        eras = [e for e in ERA_NAMES if f.counts[e][i] >= 20]
        pts, labels, nbpts = [], [], []
        seen = set()
        for e in eras:
            pts.append(f.tr.vecs[e][i])
            nb, _ = neighbours(f.tr.vecs[e], i, 5, f.counts[e] >= MIN_ERA)
            for j in nb:
                if itos[j] in seen or itos[j] == "〈人〉":
                    continue
                seen.add(itos[j])
                nbpts.append((itos[j], f.tr.vecs[e][j]))
        X = np.stack(pts + [v for _, v in nbpts])
        Xc = X - X.mean(0)
        U, S_, Vt = np.linalg.svd(Xc, full_matrices=False)
        Y = Xc @ Vt[:2].T
        traj[w] = {"path": [{"era": e, "x": float(Y[k, 0]), "y": float(Y[k, 1])} for k, e in enumerate(eras)],
                   "neighbours": [{"w": nm, "x": float(Y[len(eras) + k, 0]), "y": float(Y[len(eras) + k, 1])}
                                  for k, (nm, _) in enumerate(nbpts)],
                   "dy": float(0.045 * (Y[:, 1].max() - Y[:, 1].min()))}
    dump(traj, "trajectory_2d.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "data" / "sillok_snippets.jsonl.gz"))
    ap.add_argument("--xml-dir", default=None)
    ap.add_argument("--stages", default="eras,gold,senses,synth,scaling,changepoint,vizprep,figures")
    ap.add_argument("--n-boot", type=int, default=30)
    ap.add_argument("--n-perm", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--z-seeds", type=int, default=2)
    ap.add_argument("--synth-perm", type=int, default=10)
    ap.add_argument("--synth-shard", default="0/1", help="K/N: run every N-th synthetic trial from K")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-weight", dest="weight", action="store_false",
                    help="disable sampling-frame (keyword-mix) importance weights")
    ap.add_argument("--tag", default="", help="suffix for the results folder")
    args = ap.parse_args()
    args.ps = [0.05, 0.1, 0.2, 0.35, 0.5]
    args.bands = [(100, 3000), (25, 100)]
    args.fracs, args.scale_ps, args.scale_seeds = [0.125, 0.25, 0.5, 1.0], [0.2, 0.35], 3
    if args.quick:
        args.n_perm, args.seeds, args.z_seeds, args.synth_perm, args.n_boot = 8, 1, 0, 0, 5
        args.ps, args.bands = [0.1, 0.35], [(100, 3000)]
        args.fracs, args.scale_ps, args.scale_seeds = [0.25, 1.0], [0.35], 1
    global RES, FIG
    if args.tag:
        RES, FIG = ROOT / f"results_{args.tag}", ROOT / f"figures_{args.tag}"
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    stages = args.stages.split(",")
    docs, tok, stoi, itos = load_corpus(args)
    st = corpus_stats(docs)
    st.update(vocab=len(itos), merges=len(tok.merges))
    dump(st, "corpus_stats.json")
    log("corpus", st)
    if "eras" in stages:
        stage_eras(docs, stoi, itos, args)
    if "gold" in stages:
        stage_gold(stoi, itos)
    if "synth" in stages:
        stage_synth(docs, stoi, itos, args)
    if "synthmerge" in stages:
        stage_synthmerge(args)
    if "scaling" in stages:
        stage_scaling(docs, stoi, itos, args)
    if "changepoint" in stages:
        stage_changepoint(docs, stoi, itos, args)
    if "senses" in stages:
        stage_senses(docs, stoi, itos, args)
    if "vizprep" in stages:
        stage_vizprep(docs, stoi, itos, args)
    if "figures" in stages:
        import figures
        figures.make_all(RES, FIG)


if __name__ == "__main__":
    main()
